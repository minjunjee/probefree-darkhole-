"""Quantitative evaluation: main table (M0..M6), planet SNR, latency and the scientific sweeps.

    python -m src.evaluate main  --seeds 0 1 2
    python -m src.evaluate sweeps --seeds 0 1 2
    python -m src.evaluate main  --seeds 0 1 2 --boil      # same test, boiling as measured on sky (common.MEASURED)
    python -m src.evaluate main  --seeds 0 1 2 --boil smooth   # ... same decay after 0.1 s, smooth at short time lags
    python -m src.evaluate latency
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch

from .baselines import Integrator, LinearPredictive, NoAO, PhaseOracle
from .common import MAIN, MEASURED, MEASURED_SMOOTH, ROOT, SEED_TEST, SPEC_ALPHA, WARM, run_handover, setup, tune_m1
from .loop import generate_episode, rollout, summarize
from .model import Controller2D, NeuralController, TwoStage, VARIANTS

AI = ["M3", "M4", "M5a", "M5b", "M6"]
BURN = 20
PLANET = (6.0, 0.0)
# Reference apertures for the planet SNR: same separation (5.8-6.1 lam/D), inside the right half-plane, non-overlapping,
# and all on the 0.5 lam/D pixel-corner lattice like the planet, so every aperture covers the same 12-pixel footprint
# (apertures at arbitrary sub-pixel positions cover different pixel counts and bias the SNR).
REFS = [(5.5, 2.5), (4.5, 4.0), (3.0, 5.0), (5.5, -2.5), (4.5, -4.0), (3.0, -5.0)]


_MODELS = {}


def load_model(o, R, variant, seed, tag=""):
    """Load a trained controller (cached: its fixed optical buffers depend only on telescope / DM / coronagraph)."""
    key = (variant, seed, tag)
    if key not in _MODELS:
        path = os.path.join(ROOT, "ckpt", f"{variant}{tag}_s{seed}.pt")
        if not os.path.exists(path):
            return None
        m = Controller2D(o, variant, R=R).to(o.device)
        m.load_state_dict(torch.load(path, map_location=o.device)["model"])
        if variant == "M5c":                     # second stage behind the frozen M3 of the same seed
            m = TwoStage(load_model(o, R, "M3", seed), m)
        _MODELS[key] = m.eval()
    return _MODELS[key]


def controllers(o, R, Pm, gain, leak, seeds, tag="", extra=True, ai=AI):
    cs = {"M0": lambda: NoAO(), "M1": lambda: Integrator(R, gain, leak), "M2": lambda: PhaseOracle(Pm, "now")}
    if extra:
        cs["ideal_pred"] = lambda: PhaseOracle(Pm, "pred")
        cs["LP"] = lambda: LinearPredictive(o, R, half=False)       # classical linear prediction, phase only
        cs["LPH"] = lambda: LinearPredictive(o, R, half=True)       # ... + half-plane offset (no neural network)
    for v in ai:
        for s in seeds:
            m = load_model(o, R, v, s, tag)
            if m is not None:
                cs[f"{v}{tag}/s{s}"] = (lambda mm=m: NeuralController(mm))
    return cs


@torch.no_grad()
def run_one(o, ep, R, gain, leak, name, make, **kw):
    ctrl = make()
    if name in ("M1", "LP", "LPH"):       # run from frame 0 (LP / LPH do the integrator hand-over themselves)
        return rollout(o, ep, ctrl, burn=WARM + BURN, **kw)
    if name == "M0":
        return rollout(o, ep, ctrl, t0=WARM, burn=BURN, **kw)
    return run_handover(o, ep, R, ctrl, burn=BURN, **kw)


def radial_curve(o, img, half=None, rmin=2, rmax=15):
    out = []
    for a in range(rmin, rmax):
        m = (o.R >= a) & (o.R < a + 1)
        if half == "right":
            m = m & (o.U >= o.cfg.dh_xmin)
        elif half == "left":
            m = m & (o.U <= -o.cfg.dh_xmin)
        out.append(img[:, m].mean().item())
    return out


@torch.no_grad()
def planet_snr(o, res, ep, contrast, n_frames, seed=0):
    """Aperture-photometry detection SNR of a planet at PLANET after n_frames of integration.

    Noise = spatial std of the 6 reference apertures REFS at the same separation inside the right half-plane
    (same long-exposure image, includes speckle + photon + read noise), small-sample corrected.
    """
    g = torch.Generator(device=o.device).manual_seed(seed)
    gain = (ep.n_phot * o.peak_frac * n_frames).reshape(-1, 1, 1)
    mean = (res["img"] + contrast * res["planet_img"]) * gain
    cnt = torch.poisson(mean.clamp_min(0), generator=g) + o.cfg.ron_fp * math.sqrt(n_frames) * torch.randn(
        mean.shape, device=o.device, generator=g)
    rad = 0.8
    ap = lambda ux, uy: (((o.U - ux) ** 2 + (o.V - uy) ** 2) <= rad ** 2).float()
    sig = (cnt * ap(*PLANET)).sum((-2, -1))
    refs = [(cnt * ap(ux, uy)).sum((-2, -1)) for ux, uy in REFS]
    refs = torch.stack(refs, 1)
    snr = (sig - refs.mean(1)) / (refs.std(1) * math.sqrt(1 + 1 / refs.shape[1]) + 1e-9)
    return snr


@torch.no_grad()
def false_alarm(o, res, ep, n_frames, seed=0, thr=5.0):
    """Empirical false-alarm rate of the "SNR > thr" test: no planet is injected and each of the 7 apertures
    (planet position + 6 references, all at the same separation) is tested in turn against the other six."""
    g = torch.Generator(device=o.device).manual_seed(seed)
    gain = (ep.n_phot * o.peak_frac * n_frames).reshape(-1, 1, 1)
    mean = res["img"] * gain
    cnt = torch.poisson(mean.clamp_min(0), generator=g) + o.cfg.ron_fp * math.sqrt(n_frames) * torch.randn(
        mean.shape, device=o.device, generator=g)
    ap = lambda ux, uy: (((o.U - ux) ** 2 + (o.V - uy) ** 2) <= 0.8 ** 2).float()
    v = torch.stack([(cnt * ap(ux, uy)).sum((-2, -1)) for ux, uy in [PLANET] + REFS], 1)        # (B,7)
    n = v.shape[1]
    hits = 0
    for i in range(n):
        ref = v[:, [j for j in range(n) if j != i]]
        snr = (v[:, i] - ref.mean(1)) / (ref.std(1) * math.sqrt(1 + 1 / ref.shape[1]) + 1e-9)
        hits += (snr > thr).float().sum().item()
    return hits / (n * v.shape[0])


@torch.no_grad()
def evaluate_set(o, R, Pm, gain, leak, ep, cs, planet=True, broadband=False, snr_contrasts=(1e-4, 3e-5, 1e-5)):
    out = {}
    for name, make in cs.items():
        res = run_one(o, ep, R, gain, leak, name, make, planet=PLANET if planet else None, broadband=broadband)
        s = summarize(o, res)
        s["radial_right"] = radial_curve(o, res["img"], "right")
        s["radial_left"] = radial_curve(o, res["img"], "left")
        if planet:
            nfr = res["C_right"].shape[1] - res["burn"]
            for c in snr_contrasts:
                snr = planet_snr(o, res, ep, c, nfr)
                s[f"snr_{c:.0e}"] = snr.mean().item()
                s[f"snr_{c:.0e}_median"] = snr.median().item()
                s[f"det5_{c:.0e}"] = (snr > 5).float().mean().item()
            s["false_alarm_snr5"] = false_alarm(o, res, ep, nfr)
        out[name] = s
        out[name]["_img"] = {"mean": res["img"].mean(0).cpu(), "ep0": res["img"][0].cpu()}
        if planet:                                   # off-axis (planet) image for unit flux ratio
            out[name]["_img"].update(planet_mean=res["planet_img"].mean(0).cpu(), planet_ep0=res["planet_img"][0].cpu())
    return out


def aggregate(table, seeds):
    """Mean / std over training seeds for the AI variants; scalars only."""
    agg = {}
    for name, s in table.items():
        base = name.split("/")[0]
        agg.setdefault(base, []).append({k: v for k, v in s.items() if isinstance(v, float)})
    out = {}
    for base, lst in agg.items():
        keys = lst[0].keys()
        out[base] = {k: sum(d[k] for d in lst) / len(lst) for k in keys}
        if len(lst) > 1:
            for k in ("C_right", "C_left", "C_full", "phase_rms_rad", "snr_3e-05", "snr_1e-04", "snr_1e-05"):
                if k in lst[0]:
                    m = out[base][k]
                    out[base][k + "_seedstd"] = (sum((d[k] - m) ** 2 for d in lst) / (len(lst) - 1)) ** 0.5
        out[base]["n_seeds"] = len(lst)
    return out


def md_table(agg, lat=None, order=("M0", "M1", "M2", "ideal_pred", "LP", "LPH", "M3", "M4", "M5a", "M5b", "M6", "M5c")):
    lam_nm = MAIN.lam0 * 1e9
    rows = ["| ID | Phase RMS (rad / nm) | Strehl | C_right | C_left | SNR(1e-4) | SNR(3e-5) | SNR(1e-5) | Inference (ms) |",
            "|:--|--:|--:|--:|--:|--:|--:|--:|--:|"]
    names = [n for n in order if n in agg] + [n for n in agg if n not in order]
    for n in names:
        a = agg[n]
        sd = f" ± {a['C_right_seedstd']:.1e}" if "C_right_seedstd" in a else ""
        l = f"{lat[n]:.3f}" if lat and n in lat else "–"
        rows.append(f"| {n} | {a['phase_rms_rad']:.3f} / {a['phase_rms_rad']*lam_nm/(2*math.pi):.0f} | {a['strehl']:.3f} | "
                    f"{a['C_right']:.2e}{sd} | {a['C_left']:.2e} | {a.get('snr_1e-04', float('nan')):.1f} | "
                    f"{a.get('snr_3e-05', float('nan')):.1f} | {a.get('snr_1e-05', float('nan')):.1f} | {l} |")
    return "\n".join(rows)


@torch.no_grad()
def latency(o, R, variant="M5b", seed=0, n=2000, compiled=False):
    """Batch-1 latency of one full control step (torch.cuda.Event), eager and as a static CUDA graph (both FP32)."""
    from .deploy import GraphedController, equivalence, time_step
    m = load_model(o, R, variant, seed) or Controller2D(o, variant, R=R).to(o.device).eval()
    if isinstance(m, TwoStage):                          # M5c: time the second stage alone (the first stage is M3)
        m = m.s2
    ns, nd, na, dev = o.cfg.n_sub, o.cfg.n_det, o.cfg.n_act, o.device
    obs = {"gx": torch.randn(1, ns, ns, device=dev) * 0.1, "gy": torch.randn(1, ns, ns, device=dev) * 0.1,
           "isub": torch.ones(1, ns, ns, device=dev), "Cn": torch.rand(1, nd, nd, device=dev) * 1e-5}
    c = torch.zeros(1, na, na, device=dev)
    box = {"st": m.init_state(1, c)}

    def eager():
        _, box["st"], _ = m.act(obs, c, c, box["st"])

    fast = GraphedController(m, ns, nd)
    full = {**obs, "c_app": c, "c_last": c}
    out = {"params": m.n_params(), "eager": time_step(eager, n), "cuda_graph": time_step(lambda: fast.step(full), n),
           "graph_vs_eager_max_abs_diff_rad": equivalence(m, ns, nd)}
    if compiled:                                         # optional: TorchInductor kernel fusion + CUDA graph
        try:
            fn = torch.compile(m.act, mode="reduce-overhead")
            cbox = {"st": m.init_state(1, c)}

            def comp():
                torch.compiler.cudagraph_mark_step_begin()
                _, st, _ = fn(obs, c, c, cbox["st"])
                cbox["st"] = {k: v.clone() for k, v in st.items()}

            out["compiled"] = time_step(comp, n)
        except Exception as ex:
            out["compiled"] = {"error": str(ex)[:300]}
    return out


def strip(d):
    return {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in d.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["main", "sweeps", "latency"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--out", default="")
    ap.add_argument("--sweep_b", type=int, default=24, help="episodes per sweep point")
    ap.add_argument("--only", default="", help="comma-separated sweep groups to run (default: all)")
    ap.add_argument("--boil", nargs="?", const="ar1", default="", choices=["ar1", "smooth"],
                    help="main mode: boiling as measured on sky instead of MAIN (ar1: decay with a kink at zero lag, "
                         "smooth: same correlation after 0.1 s but a smooth start)")
    args = ap.parse_args()
    dev = "cuda"
    boil = args.boil if args.mode == "main" else ""
    cfg = {"": MAIN, "ar1": MEASURED, "smooth": MEASURED_SMOOTH}[boil]
    o, R, Pm = setup(cfg, dev)
    m1_tag = {"": "main_wide", "ar1": "measured_boiling", "smooth": "measured_boiling_smooth"}[boil]
    gain, leak = tune_m1(cfg, o, R, tag=m1_tag)                    # M1 re-tuned per atmosphere
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)

    if args.mode == "latency":
        import subprocess
        try:        # record whether other processes share the GPU: shared-GPU timings are not valid step times
            q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits", "-i",
                                os.environ.get("CUDA_VISIBLE_DEVICES", "0")], capture_output=True, text=True).stdout.strip()
            nproc = len(subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader", "-i",
                                        os.environ.get("CUDA_VISIBLE_DEVICES", "0")], capture_output=True, text=True).stdout.split()) - 1
        except Exception:
            q, nproc = "unknown", "unknown"
        res = {"gpu": torch.cuda.get_device_name(0), "dtype": "float32 / complex64", "batch": 1,
               "timer": "torch.cuda.Event: ms_cuda_event = mean over 2000 consecutive control steps, ms_event_pXX = per-step percentiles",
               "gpu_utilisation_before_benchmark_percent": q, "other_processes_on_gpu": nproc}   # run this on an idle GPU
        for v in AI + (["M5c"] if os.path.exists(os.path.join(ROOT, "ckpt", "M5c_s0.pt")) else []):
            res[v] = latency(o, R, v, compiled=(v == "M5b"))
            print(v, json.dumps(res[v]), flush=True)
        json.dump(res, open(os.path.join(ROOT, "results", args.out or "latency.json"), "w"), indent=1)
        return

    if args.mode == "main":
        T = WARM + BURN + 200
        ep = generate_episode(cfg, o, args.episodes, T, seed=SEED_TEST)
        cs = controllers(o, R, Pm, gain, leak, args.seeds, ai=AI + ["M5c"])     # M5c (bonus) only if it was trained
        if boil:                # + the networks fine-tuned on this boiling, if any (those above are the MAIN-trained ones)
            cs.update(controllers(o, R, Pm, gain, leak, args.seeds, tag={"ar1": "_boil", "smooth": "_smooth"}[boil], extra=False))
        ep_p = generate_episode(cfg, o, args.episodes, T, seed=SEED_TEST, predict=True)
        tab = evaluate_set(o, R, Pm, gain, leak, ep_p, cs)
        imgs = {k: v.pop("_img") for k, v in tab.items()}
        agg = aggregate(tab, args.seeds)
        lat = None
        lp = os.path.join(ROOT, "results", "latency.json")
        if os.path.exists(lp):
            lat = {k: v["cuda_graph"].get("ms_event_p50", v["cuda_graph"]["ms_cuda_event"]) for k, v in json.load(open(lp)).items()
                   if isinstance(v, dict) and "cuda_graph" in v}
        md = md_table(agg, lat)
        print(md)
        name = args.out or f"main{ {'': '', 'ar1': '_boil', 'smooth': '_smooth'}[boil] }_seeds{''.join(map(str, args.seeds))}"
        json.dump({"per_run": strip(tab), "agg": agg, "markdown": md, "n_episodes": args.episodes,
                   "frames_scored": 200, "cfg": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.__dict__.items()}},
                  open(os.path.join(ROOT, "results", name + ".json"), "w"), indent=1)
        torch.save(imgs, os.path.join(ROOT, "results", name + "_images.pt"))
        return

    # ---------------- sweeps ----------------
    B, T = args.sweep_b, WARM + BURN + 120
    path = os.path.join(ROOT, "results", args.out or "sweeps.json")
    only = set(filter(None, args.only.split(",")))
    out = json.load(open(path)) if (only and os.path.exists(path)) else {}

    # per-controller results are cached in sweeps_runs.json, so the sweeps can be extended seed by seed
    runs_path = os.path.join(ROOT, "results", (args.out or "sweeps.json").replace(".json", "_runs.json"))
    runs = json.load(open(runs_path)) if os.path.exists(runs_path) else {}

    def run(tag, key, cfg_i=None, cs_tag="", ai=AI, **epkw):
        if only and tag not in only:
            return
        c = cfg if cfg_i is None else cfg_i
        oo, RR, PP = (o, R, Pm) if cfg_i is None else setup(c, dev)
        cs = controllers(oo, RR, PP, gain, leak, args.seeds, tag=cs_tag, ai=ai)
        have = runs.setdefault(tag, {}).setdefault(key, {})
        todo = {n: mk for n, mk in cs.items() if n not in have}
        if todo:
            bb = "lam_ratios" in epkw and len(epkw["lam_ratios"]) > 1
            nb = max(2, B // 2) if tag == "bandwidth" else B          # same (smaller) episode set for every bandwidth
            ep = generate_episode(c, oo, nb, T, seed=SEED_TEST + 1, predict=True, **epkw)
            tab = evaluate_set(oo, RR, PP, gain, leak, ep, todo, planet=not bb, broadband=bb)
            for n, v in tab.items():
                have[n] = {k: x for k, x in v.items() if isinstance(x, float)}
            json.dump(runs, open(runs_path, "w"), indent=1)
        a = out.setdefault(tag, {})[key] = aggregate({n: have[n] for n in cs if n in have}, args.seeds)
        print(tag, key, {n: f"{a[n]['C_right']:.2e}" for n in a}, flush=True)
        json.dump(out, open(path, "w"), indent=1)

    for h in [0.0, 5e3, 10e3, 12e3, 15e3]:
        run("altitude_km", f"{h/1e3:g}", h2=h)
    for bw in [0.0, 0.02, 0.05, 0.10, 0.20]:
        lrs = (1.0,) if bw == 0 else tuple(1.0 + bw * (k / 6.0 - 0.5) for k in range(7))
        run("bandwidth", f"{bw:.2f}", lam_ratios=lrs)
    for n in [1e8, 1e7, 1e6, 1e5, 1e4]:
        run("n_phot", f"{n:.0e}", n_phot=n)
    for nc in [0.0, 25.0]:
        run("ncpa_nm", f"{nc:g}", ncpa_nm=nc)
        run("ncpa_nm_finetuned", f"{nc:g}", cs_tag="_ncpa", ai=["M4", "M5a", "M5b"], ncpa_nm=nc)
    for v in [10.0, 20.0, 27.5, 35.0, 45.0]:
        run("jet_speed", f"{v:g}", wind_speeds=(None, v))
    for rot in [0.0, 90.0, 180.0]:
        run("wind_flip_deg", f"{rot:g}", wind_event=(WARM + BURN + 20, 1, math.radians(rot)))
    for a1, a2 in [(0.990, 0.999), (0.997, 0.9997), (0.999, 0.9999), (0.9997, 0.99997), (1.0, 1.0)]:
        run("boiling_alpha", f"{a1}/{a2}", cfg_i=cfg.with_(alpha1=a1, alpha2=a2))
    print("saved", path)


if __name__ == "__main__":
    main()
