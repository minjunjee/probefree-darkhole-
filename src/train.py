"""Closed-loop BPTT training of the ConvGRU controllers (float32 / complex64 only).

    python -m src.train --variant M5b --seed 0 --steps 2400
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch

from .baselines import Integrator
from .common import HANDOVER, MAIN, MEASURED, MEASURED_SMOOTH, ROOT, SEED_VAL, WARM, run_handover, setup
from .loop import generate_episode, measure, rollout, summarize
from .model import Controller2D, NeuralController, TwoStage, VARIANTS
from .optics import Atmosphere


def sample_conditions(cfg, B, gen, dev, ncpa_max=0.0, fixed=False):
    """Per-episode domain randomisation: jet-stream altitude, star brightness, NCPA."""
    if fixed:
        return torch.full((B,), cfg.h2, device=dev), torch.full((B,), cfg.n_phot, device=dev), torch.zeros(B, device=dev)
    u = lambda: torch.rand(B, device=dev, generator=gen)
    h2 = torch.where(u() < 0.5, torch.full((B,), cfg.h2, device=dev), 15000.0 * u())
    nph = torch.where(u() < 0.4, torch.full((B,), cfg.n_phot, device=dev), 10.0 ** (5.0 + 3.0 * u()))
    ncpa = torch.where(u() < 0.5, torch.zeros(B, device=dev), ncpa_max * u())
    return h2, nph, ncpa


@torch.no_grad()
def unseen_field(o, model, ep, t, with_ncpa=True):
    """Truth for the auxiliary estimation loss: focal field of what the WFS cannot see."""
    amp = ep.E[:, t].abs()
    U = o.coronagraph((o.P * (amp - 1.0)).to(torch.complex64))
    if with_ncpa and ep.ncpa is not None:
        U = U + o.coronagraph(o.P * (1j * ep.ncpa))
    return U.flatten(1)[:, model.align.idx] / math.sqrt(o.I_peak)


def chunk_loss(o, model, ep, t0, T, buf, st, gen, kind, burn, lam_reg=1e-3, lam_aux=0.5, kappa=2.0):
    """Differentiable closed-loop roll-out of T frames; returns loss, carried state and aux error.

    Dark-hole loss = log10(mean contrast in the mask) - kappa * log10(Strehl of the science beam).
    The Strehl term makes it a planet-SNR surrogate (photon-limited SNR^2 ~ S^2 / C): without it the
    controller can lower the raw contrast by leaving low-order aberrations uncorrected, which the charge-4
    vortex does not see but which throws star *and* planet light away together ("Strehl dumping").
    """
    mask = {"right": o.m_right, "full": o.m_full}.get(kind)
    w = o.P / o.P.sum()
    est = model.flags["fp"] or model.flags["inten"]
    terms, reg, aux = [], 0.0, 0.0
    U_now = unseen_field(o, model, ep, t0, model.flags["fp"]) if est else None
    for i in range(T):
        t = t0 + i
        c_app = buf[0]
        m = measure(o, ep.E[:, t], c_app, ep.n_phot, ep.ncpa, gen=gen)
        if i >= burn:
            if kind == "phase":
                d = ep.phi[:, t] - m["phi_dm"]
                coh = (torch.cos(d) * w).sum((-2, -1)) ** 2 + (torch.sin(d) * w).sum((-2, -1)) ** 2
                terms.append(1.0 - coh)
            else:
                c = (m["C"] * mask).sum((-2, -1)) / mask.sum()
                terms.append(torch.log10(c + 1e-9) - kappa * torch.log10(o.strehl(m["E_sci"]).clamp_min(0.05)))
        c_new, st, ax = model.act(m, c_app, buf[-1], st)
        reg = reg + (ax["dc"] ** 2).mean()
        if est:
            den = (U_now.abs() ** 2).mean(1) + 1e-7
            aux = aux + (((model.align.field(ax["s_post"]) - U_now).abs() ** 2).mean(1) / den).mean()
            if t + 1 < ep.T:
                U_now = unseen_field(o, model, ep, t + 1, model.flags["fp"])
                den = (U_now.abs() ** 2).mean(1) + 1e-7
                aux = aux + (((model.align.field(ax["s_next"]) - U_now).abs() ** 2).mean(1) / den).mean()
        buf = buf[1:] + [c_new]
    aux = aux / (2 * T) if est else torch.zeros((), device=o.device)
    loss = torch.stack(terms).mean() + lam_reg * reg / T + lam_aux * aux
    return loss, buf, st, float(aux.detach())


def detach_state(buf, st):
    det = lambda v: v.detach() if torch.is_tensor(v) else ({k: det(x) for k, x in v.items()} if isinstance(v, dict) else v)
    return [b.detach() for b in buf], det(st)


@torch.no_grad()
def validate(o, model, ep_val, R, gain, leak):
    model.eval()
    res = run_handover(o, ep_val, R, NeuralController(model))
    model.train()
    return summarize(o, res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="M5b", choices=list(VARIANTS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=2400, help="optimizer steps (chunks)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ncpa", type=float, default=0.0, help="max NCPA rms [nm] for domain randomisation")
    ap.add_argument("--init", default="", help="checkpoint to fine-tune from")
    ap.add_argument("--tag", default="")
    ap.add_argument("--chunks", type=int, default=3)
    ap.add_argument("--val_every", type=int, default=150)
    ap.add_argument("--kappa", type=float, default=2.0, help="weight of the Strehl (planet throughput) term")
    ap.add_argument("--boil", nargs="?", const="ar1", default="", choices=["ar1", "smooth"],
                    help="train on the measured boiling law instead of MAIN (ar1: common.MEASURED, smooth: common.MEASURED_SMOOTH)")
    args = ap.parse_args()

    dev = "cuda"
    torch.manual_seed(args.seed)
    cfg = {"": MAIN, "ar1": MEASURED, "smooth": MEASURED_SMOOTH}[args.boil]
    o, R, Pm = setup(cfg, dev)
    gain, leak = HANDOVER
    net = model = Controller2D(o, args.variant, R=R).to(dev)
    if args.init:
        net.load_state_dict(torch.load(args.init, map_location=dev)["model"])
    two = args.variant == "M5c"
    if two:                     # bonus: focal-plane-only second stage behind a frozen first stage (M3 of the same seed)
        s1 = Controller2D(o, "M3", R=R).to(dev)
        s1.load_state_dict(torch.load(os.path.join(ROOT, "ckpt", f"M3_s{args.seed}.pt"), map_location=dev)["model"])
        model = TwoStage(s1, net)
    name = f"{args.variant}{args.tag}_s{args.seed}"
    os.makedirs(os.path.join(ROOT, "ckpt"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    logf = open(os.path.join(ROOT, "logs", f"train_{name}.jsonl"), "w")
    print(f"[{name}] params={net.n_params()/1e6:.3f}M  M1 gain={gain} leak={leak}", flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=args.lr * 0.02)
    kind = VARIANTS[args.variant]["loss"]
    gen = torch.Generator(device=dev).manual_seed(1000 + args.seed)
    ep_val = generate_episode(cfg, o, 16, WARM + 120, seed=SEED_VAL)
    if args.ncpa > 0:
        ep_val.ncpa = o.make_ncpa(16, torch.where(torch.arange(16, device=dev) % 2 == 0, 0.0, 25.0),
                                  gen=torch.Generator(device=dev).manual_seed(5))
    key = {"phase": "phase_rms_rad", "full": "C_full", "right": "C_right"}[kind]
    score = (lambda v: v[key]) if kind == "phase" else (lambda v: v[key] / v["strehl"] ** args.kappa)
    best, step, ib, t_start = float("inf"), 0, 0, time.time()
    while step < args.steps:
        T = 16 if step < 0.25 * args.steps else 32
        B = args.batch
        h2, nph, ncpa = sample_conditions(cfg, B, gen, dev, args.ncpa)
        with torch.no_grad():
            ep = generate_episode(cfg, o, B, WARM + args.chunks * T, seed=100000 * (args.seed + 1) + ib,
                                  h2=h2, n_phot=nph, ncpa_nm=ncpa)
            wres = rollout(o, ep, Integrator(R, gain, leak), t0=0, T=WARM, seed=ib)
        buf = wres["buf"]
        if two:
            buf = [TwoStage._two(b) for b in buf]
        st = model.init_state(B, buf[-1])
        for k in range(args.chunks):
            loss, buf, st, aux = chunk_loss(o, model, ep, WARM + k * T, T, buf, st, gen, kind, burn=8 if k == 0 else 0,
                                             kappa=args.kappa)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            if torch.isfinite(loss) and torch.isfinite(gn):
                opt.step()
            sched.step()
            buf, st = detach_state(buf, st)
            step += 1
            rec = {"step": step, "loss": loss.item(), "aux": aux, "gnorm": float(gn), "T": T, "sec": time.time() - t_start}
            if step % args.val_every == 0 or step == args.steps:
                v = validate(o, model, ep_val, R, gain, leak)
                rec.update({"val_" + kk: vv for kk, vv in v.items() if not kk.endswith("_std")})
                if score(v) < best:
                    best = score(v)
                    torch.save({"model": net.state_dict(), "variant": args.variant, "step": step, "val": v,
                                "cfg": cfg.__dict__, "gain": gain, "leak": leak, "kappa": args.kappa},
                               os.path.join(ROOT, "ckpt", f"{name}.pt"))
                print(f"[{name}] step {step} loss {loss.item():.4f} aux {aux:.3f} | val C_right {v['C_right']:.3e} C_left {v['C_left']:.3e} "
                      f"C_full {v['C_full']:.3e} rms {v['phase_rms_rad']:.3f} S {v['strehl']:.3f} | {time.time()-t_start:.0f}s", flush=True)
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            if step >= args.steps:
                break
        ib += 1
    print(f"[{name}] done best {key}={best:.4e} in {time.time()-t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
