"""Exp 0 - error budget [contribution (a)].

Switches each error source on/off in the simulator and measures the contrast floor in Omega_right,
then maps where Fresnel scintillation is the leading bottleneck. Output: results/exp0.json
"""
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.baselines import Integrator, NoAO, PhaseOracle, adam_dark_hole, build_projector, build_reconstructor, project
from src.loop import generate_episode, rollout, summarize
from src.optics import Optics, SimConfig

DEV = "cuda"
B, T, BURN = 16, 100, 40
OUT = {}


def cr(o, ep, ctrl, **kw):
    return summarize(o, rollout(o, ep, ctrl, burn=BURN, **kw))["C_right"]


def best_integrator(o, ep, R, gains=(0.3, 0.5, 0.7), leak=0.995, **kw):
    return min(cr(o, ep, Integrator(R, g, leak), **kw) for g in gains)


def radial_profile(o, img, edges):
    return [img[(o.R >= a) & (o.R < b)].mean().item() for a, b in zip(edges[:-1], edges[1:])]


@torch.no_grad()
def halfplane_bounds(o, Pm, ep, times=(50, 90), n_iter=300):
    """Static half-plane oracle on the true field (zero delay) and on the ideal 2-step prediction
    (approximate causal bound), both evaluated against the true field."""
    now, pred, left = [], [], []
    for t in times:
        E, phi = ep.E[:, t], ep.phi[:, t]
        for key, acc in (("now", now), ("pred", pred)):
            Ei, ph_i = (E, phi) if key == "now" else (ep.E_pred[:, t], ep.phi_pred[:, t])
            c = adam_dark_hole(o, Ei, project(Pm, ph_i), o.m_right, n_iter, 0.02)
            ph = o.dm_phase(c)
            f, r, l = o.dh_means(o.contrast(E * o.P * torch.polar(torch.ones_like(ph), -ph)))
            acc.append(r.mean().item())
            if key == "now":
                left.append(l.mean().item())
    m = lambda x: sum(x) / len(x)
    return m(now), m(pred), m(left)


def budget(cfg: SimConfig, tag: str, full: bool = True):
    t0 = time.time()
    o = Optics(cfg, DEV)
    R, Pm = build_reconstructor(o), build_projector(o)
    row = {"D": cfg.D, "lam_um": cfg.lam0 * 1e6, "alpha": [cfg.alpha1, cfg.alpha2], "h2_km": cfg.h2 / 1e3}
    ep_s = generate_episode(cfg, o, B, T, seed=101, predict=True)                # scintillation on
    ep_n = generate_episode(cfg, o, B, T, seed=101, predict=True, scint=False)   # scintillation off
    row["no_AO"] = cr(o, ep_s, NoAO(), noise=False)
    row["1_servo_lag_integrator(scint off)"] = best_integrator(o, ep_n, R, noise=False)
    row["2a_pure_delay(scint off)"] = cr(o, ep_n, PhaseOracle(Pm, "stale"), noise=False)
    row["2b_ideal_predictor(scint off)"] = cr(o, ep_n, PhaseOracle(Pm, "pred"), noise=False)
    row["fitting_foldback(phase oracle, scint off)"] = cr(o, ep_n, PhaseOracle(Pm, "now"), noise=False)
    Ea = ep_s.E[:, ::10].abs().to(torch.complex64) * o.P                            # phase error = 0
    row["3_scintillation_only(phase=0)"] = o.dh_means(o.contrast(Ea))[1].mean().item()
    row["M2_phase_oracle(scint on)"] = cr(o, ep_s, PhaseOracle(Pm, "now"), noise=False)
    row["M1_integrator(scint on)"] = best_integrator(o, ep_s, R, noise=False)
    row["ideal_predictor_phase_only(scint on)"] = cr(o, ep_s, PhaseOracle(Pm, "pred"), noise=False)
    hn, hp, hl = halfplane_bounds(o, Pm, ep_s)
    row["halfplane_oracle_zero_delay"], row["halfplane_causal_bound(ideal pred)"] = hn, hp
    row["halfplane_oracle_C_left"] = hl
    if full:
        # WFS aliasing: static atmosphere, integrator, with / without spatial filter
        ep0 = generate_episode(cfg.with_(alpha1=1.0, alpha2=1.0), o, B, 70, seed=102, scint=False, wind_speeds=(0.0, 0.0))
        fit = cr(o, ep0, PhaseOracle(Pm, "now"), noise=False)
        row["aliasing(SF on)"] = max(best_integrator(o, ep0, R, noise=False) - fit, 0.0)
        o2 = Optics(cfg.with_(wfs_spatial_filter=False), DEV)
        row["aliasing(SF off)"] = max(best_integrator(o2, ep0, build_reconstructor(o2), noise=False) - fit, 0.0)
        # 4. photon noise only (WFS noise propagation on a static atmosphere)
        ph = {}
        for npht in [1e4, 1e5, 1e6, 1e7, 1e8]:
            ep0.n_phot[:] = npht
            ph[f"{npht:.0e}"] = max(best_integrator(o, ep0, R, gains=(0.1, 0.3, 0.5), noise=True) - fit - row["aliasing(SF on)"], 0.0)
        row["4_photon_noise_wfs"] = ph
        row["4_fp_photons_per_pixel_at_C=1e-5"] = {f"{n:.0e}": n * o.peak_frac * 1e-5 for n in [1e4, 1e5, 1e6, 1e7, 1e8]}
        # 5. chromaticity: monochromatic half-plane solution evaluated over a finite band
        chrom = {}
        for bw in [0.0, 0.02, 0.05, 0.10, 0.20]:
            lrs = (1.0,) if bw == 0 else tuple(1.0 + bw * (k / 6.0 - 0.5) for k in range(7))
            epb = generate_episode(cfg, o, 8, 3, seed=103, lam_ratios=lrs if len(lrs) > 1 else (1.0,))
            E, phi = epb.E[:, 2], epb.phi[:, 2]
            c_po = project(Pm, phi)
            c_hp = adam_dark_hole(o, E, c_po, o.m_right, 300, 0.02)
            res = {}
            for nm, c in (("phase_oracle", c_po), ("halfplane_oracle", c_hp)):
                ph_dm = o.dm_phase(c)
                C, Ipk = 0.0, 0.0
                for k, lr in enumerate(lrs):
                    Ek = (epb.E_multi[k][:, 2] if epb.E_multi is not None else E) * o.P * torch.polar(torch.ones_like(ph_dm), -ph_dm / lr)
                    Ed = o.coronagraph(Ek, lam_ratio=lr)
                    C = C + Ed.real ** 2 + Ed.imag ** 2
                    Ipk += (o._mft_norm(lr) ** 2 * (o.L * o.P).sum().item()) ** 2
                res[nm] = o.dh_means(C / Ipk)[1].mean().item()
            chrom[f"{bw:.2f}"] = res
        row["5_chromatic"] = chrom
    row["sec"] = time.time() - t0
    OUT.setdefault("budget", {})[tag] = row
    print(tag, json.dumps({k: (float(f"{v:.3g}") if isinstance(v, float) else v) for k, v in row.items()}), flush=True)


def scint_map():
    """Scintillation-only floor (phase error = 0) vs h2, D, lambda, separation: simulation + analytic."""
    edges = list(range(2, 16))
    res = {"edges": edges, "sim": {}, "analytic": {}}
    for D in [4.0, 8.0, 30.0]:
        for lam in [0.65e-6, 0.85e-6, 1.65e-6]:
            npup = 128 if D < 20 else 512
            cfg = SimConfig(D=D, lam0=lam, n_pupil=npup, n_grid=2 * npup, n_screen=4 * npup, n_act=32, n_sub=32)
            o = Optics(cfg, DEV)
            for h in [0.0, 5e3, 10e3, 12e3, 15e3]:
                nb = 24 if npup == 128 else 4
                prof = torch.zeros(len(edges) - 1)
                reps = 2 if npup == 128 else 6
                for rep in range(reps):
                    ep = generate_episode(cfg, o, nb, 1, seed=200 + rep, h2=h)
                    img = o.contrast(ep.E[:, 0].abs().to(torch.complex64) * o.P).mean(0)
                    prof += torch.tensor(radial_profile(o, img, edges)) / reps
                key = f"D{D:g}_lam{lam*1e6:.2f}_h{h/1e3:g}"
                res["sim"][key] = prof.tolist()
                # analytic weak-scintillation model:  C(n) = Phi_high(f) sin^2(pi lam h f^2) / A_lyot, f = n / D
                r0 = cfg.r0()
                an = []
                for a, b in zip(edges[:-1], edges[1:]):
                    n = 0.5 * (a + b)
                    f = n / D
                    psd = 0.023 * r0 ** (-5 / 3) * cfg.frac_high * (f * f + 1 / cfg.L0 ** 2) ** (-11 / 6)
                    an.append(psd * math.sin(math.pi * lam * h * f * f) ** 2 / (math.pi * (0.9 * D / 2) ** 2))
                res["analytic"][key] = an
            print("scint map", D, lam, flush=True)
            del o
            torch.cuda.empty_cache()
    OUT["scint_map"] = res


if __name__ == "__main__":
    torch.manual_seed(0)
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "budget"):
        for D, lam in [(8.0, 0.85e-6), (8.0, 1.65e-6), (4.0, 0.85e-6), (4.0, 1.65e-6)]:
            budget(SimConfig(D=D, lam0=lam), f"D{D:g}_{lam*1e6:.2f}um_spec_alpha")
        # boiling axis: AR(1) coefficient per 1-ms frame <-> coherence time tau_c = -dt / ln(alpha)
        for D, lam in [(4.0, 1.65e-6), (8.0, 1.65e-6), (8.0, 0.85e-6)]:
            for a1, a2 in [(0.997, 0.9997), (0.999, 0.9999), (0.9997, 0.99997), (1.0, 1.0)]:
                budget(SimConfig(D=D, lam0=lam, alpha1=a1, alpha2=a2), f"D{D:g}_{lam*1e6:.2f}um_alpha_{a1}_{a2}", full=False)
    if which in ("all", "map"):
        scint_map()
    os.makedirs("results", exist_ok=True)
    path = "results/exp0.json"
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update(OUT)
    json.dump(old, open(path, "w"), indent=1)
    print("saved", path)
