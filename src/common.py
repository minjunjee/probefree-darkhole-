"""Shared experiment configuration and helpers."""
from __future__ import annotations

import json
import os

import torch

from .baselines import Integrator, build_projector, build_reconstructor
from .loop import generate_episode, rollout, summarize
from .optics import Optics, SimConfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Main regime fixed by Exp 0 (see results/exp0.json and REPORT.md):
#   D = 4 m, lam0 = 1.65 um (H band): the phase-only oracle floor is ~93 % Fresnel scintillation;
#   boiling coherence 1 s (ground) / 10 s (jet stream)  <->  AR(1) alpha = 0.999 / 0.9999 per 1-ms frame.
#   (With the original alpha = 0.990 / 0.999 no causal controller can reach the zero-delay phase oracle.)
MAIN = SimConfig(D=4.0, lam0=1.65e-6, alpha1=0.999, alpha2=0.9999, r0_500=0.15, n_phot=1.0e7)
SPEC_ALPHA = dict(alpha1=0.990, alpha2=0.999)
# Boiling as measured on sky (added after the literature check, reports/checkpoint4.md section 8): Guesalaga et al. 2014
# fitted  decay rate = 0.365 /s + 0.157 /m * wind speed  to 74 tracked layers (Gemini South). With the wind ranges of this
# simulator that is a coherence time of ~0.5-0.9 s for the ground layer (MAIN: 1 s) but only ~0.17-0.29 s for the
# jet-stream layer (MAIN: 10 s), i.e. MAIN is realistic near the ground and far too "frozen" in the jet stream.
BOIL_MEASURED = (0.365, 0.157)
MEASURED = MAIN.with_(boil_rate=BOIL_MEASURED)
# The measurement fixes the decay at time lags >= 0.1 s, not within the 2-ms loop delay. MEASURED extends it to short lags
# with a kink (AR(1): about 1 % of the pattern is new and unpredictable after 2 frames); MEASURED_SMOOTH has the same
# correlation after 0.1 s but a smooth start (critically damped AR(2): almost nothing is new after 2 frames).
MEASURED_SMOOTH = MEASURED.with_(boil_order=2)

WARM = 20                      # integrator warm-up frames before a learned controller takes over
HANDOVER = (0.8, 0.99)         # gain / leak of that warm-up integrator (fixed: identical in training and test)
SEED_VAL, SEED_TEST = 9000, 777000


def setup(cfg: SimConfig = MAIN, device="cuda"):
    o = Optics(cfg, device)
    return o, build_reconstructor(o), build_projector(o)


@torch.no_grad()
def tune_m1(cfg: SimConfig, o: Optics, R, cache: str | None = "results/m1_tuning.json", tag: str = "main_wide"):
    """Grid-search integrator gain / leak on validation episodes (never on test seeds)."""
    path = os.path.join(ROOT, cache) if cache else None
    if path and os.path.exists(path):
        d = json.load(open(path))
        if tag in d:
            return d[tag]["gain"], d[tag]["leak"]
    ep = generate_episode(cfg, o, 16, 120, seed=SEED_VAL + 1)
    best, table = None, {}
    for leak in (0.97, 0.98, 0.99, 0.995, 0.999):
        for g in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95):
            c = summarize(o, rollout(o, ep, Integrator(R, g, leak), burn=40))["C_full"]
            table[f"g{g}_l{leak}"] = c
            if best is None or c < best[0]:
                best = (c, g, leak)
    if path:
        d = json.load(open(path)) if os.path.exists(path) else {}
        d[tag] = {"gain": best[1], "leak": best[2], "C_full": best[0], "table": table}
        os.makedirs(os.path.dirname(path), exist_ok=True)
        json.dump(d, open(path, "w"), indent=1)
    return best[1], best[2]


@torch.no_grad()
def run_handover(o: Optics, ep, R, ctrl, warm: int = WARM, burn: int = 20, **kw):
    """Integrator warm-up for `warm` frames, then hand the loop to `ctrl` (metrics after `burn`)."""
    gain, leak = HANDOVER
    w = rollout(o, ep, Integrator(R, gain, leak), t0=0, T=warm, seed=kw.get("seed", 1234) + 1)
    if ctrl.zero_delay:
        return rollout(o, ep, ctrl, t0=warm, burn=burn, **kw)
    return rollout(o, ep, ctrl, t0=warm, buf=w["buf"], burn=burn, **kw)
