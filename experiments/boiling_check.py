"""How fast does a turbulence layer "boil" in this simulator, compared with what was measured on sky?

    python experiments/boiling_check.py            -> results/boiling_check.json

Guesalaga et al. 2014 (arXiv:1402.6934) tracked single wind-driven layers in the slope cross-correlation
maps of the Gemini South MCAO system (8 m, 16 x 16 Shack-Hartmann, 0.5 m subapertures, tip-tilt removed) and measured how
fast the correlation peak (mean of a 3 x 3 window, normalised to lag 0) decays with the time lag. Their fit to 74 layers:
    decay rate = 0.365 /s + 0.157 /m * wind speed          (correlation ~ 1 - rate * lag)
This script repeats that measurement on the simulator's own layers (same aperture and subaperture size) for
  - the measured law itself (SimConfig.boil_rate, used by common.MEASURED),
  - the same law with a smooth start (common.MEASURED_SMOOTH, see below),
  - the MAIN setting of this project (alpha = 0.999 / 0.9999 per 1-ms frame),
  - the original design value (alpha = 0.990 / 0.999).
A purely frozen layer is run as the reference, so that the finite aperture and the 3 x 3 window divide out.

What the measurement does not fix: the paper obtains the decay rate "more reliably beyond t = 0.1 s" and extends it to
the 2-frame delay with a straight line. A controller only cares about how much of the pattern is new, and therefore
unpredictable, after the loop delay of 2 ms. Two models with the same correlation after 0.1 s differ there by a
factor of several hundred:
  - AR(1) (MEASURED): correlation exp(-rate * lag), a kink at zero lag, the paper's own straight-line model;
  - critically damped AR(2) (MEASURED_SMOOTH): correlation (1 + lag/t0) exp(-lag/t0), flat at zero lag, as expected
    when a layer decorrelates because parts of it move at slightly different speeds.

Second part: the floor that the 2-frame delay sets under each boiling (the 50 test episodes and the same 200 scored
frames as `src.evaluate main`; oracle inputs without measurement noise, so nothing is tuned on them):
the exact conditional-mean prediction of the phase, alone and with the predicted amplitude sent through the fixed
half-plane matrix A_R. No controller with this delay can do better than the first number with phase correction alone.
"""
from __future__ import annotations

import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.baselines import project  # noqa: E402
from src.common import BOIL_MEASURED, MAIN, MEASURED, MEASURED_SMOOTH, ROOT, SEED_TEST, SPEC_ALPHA, WARM, setup  # noqa: E402
from src.loop import generate_episode, measure  # noqa: E402
from src.model import FocalAlign  # noqa: E402
from src.optics import Atmosphere  # noqa: E402

DEV = "cuda"
NPX, SUB = 256, 16                       # 8 m crop of the 16 m screen -> 16 x 16 subapertures of 0.5 m
NS = NPX // SUB
LAGS = [0, 2, 5, 10, 20, 50, 100, 150, 200, 250, 300, 400]        # ms (= frames)
DIRECTION = 0.3                          # wind direction [rad]
# single layers shown in the paper (Figs 13, 10, 15): wind speed [m/s] -> fitted decay slope [1/s]
PAPER_EXAMPLES = {"ground layer, 8.8 m/s": (0, 8.8, 1.33), "layer at 3-5 km, 10.0 m/s": (0, 10.0, 1.66),
                  "jet stream at 12 km, 21.3 m/s": (1, 21.3, 3.26)}

LITERATURE = [
    {"source": "Guesalaga et al. 2014 (arXiv:1402.6934), Gemini South GeMS",
     "measured": "decay of the slope cross-correlation peak of single tracked layers (74 layers, 0-24 m/s)",
     "value": "rate = 0.365 /s + 0.157 /m * wind speed; 0.32 /s (dome), 1.33 /s (8.8 m/s), 1.66 /s (10 m/s), 3.26 /s (21.3 m/s); "
              "all layers below 5 /s",
     "short_lags": "the decay rate is 'more reliably obtained beyond t = 0.1 s'; the value at the 2-frame delay (97.5-99.5 % "
                   "after about 5 ms) is the straight-line fit extended to short lags, not a separate measurement",
     "read": "full text"},
    {"source": "Widmann, Pott & Velasco 2017 (P-REx, arXiv:1712.07716), LBT FLAO, one wavefront sensor",
     "measured": "decay of the correlation peak of the whole atmosphere (boiling and layers moving in different directions together)",
     "value": "peak at 90 % of its initial value after about 16 ms (mean of all data sets), i.e. about 6 /s; "
              "quotes 25 ms (about 4 /s) for Schoeck & Spillar 2000",
     "read": "full text"},
    {"source": "Schoeck & Spillar 2000, JOSA A 17, 1650; Saint-Jacques & Baldwin 2000, Proc. SPIE 4006, 951",
     "measured": "whole-atmosphere frozen-flow validity",
     "value": "frozen flow explains 80 % of the evolution for about 20 ms; coherence peak down to 30 % after 100 ms",
     "read": "not read directly: as quoted by Widmann et al. 2017"},
    {"source": "Poyneer & Veran 2008, Proc. SPIE 7015 (Gemini North Altair, 1 kHz)",
     "measured": "share of the controllable phase power that sits in identifiable frozen-flow layers",
     "value": "median 30 % (most observations 20-60 %); layers detected 94 % of the time; layers modelled as AR(1) with "
              "|alpha| = 0.99 per 1-ms frame (an assumed value, not a fit)",
     "short_lags": "the example fit also needs a broad component with alpha = 0.8 ('seen in Altair data on some occasions', "
                   "23.5 % of the power in that fit): part of the phase can change within a few ms",
     "read": "full text"},
]

yy, xx = torch.meshgrid(torch.arange(float(NS)), torch.arange(float(NS)), indexing="ij")
VALID = (((xx - (NS - 1) / 2) ** 2 + (yy - (NS - 1) / 2) ** 2) <= (NS / 2) ** 2).float()


def slopes(phi):
    """(B, NPX, NPX) phase -> (B, 2, NS, NS) mean gradient per subaperture, global tip-tilt removed (as in the paper)."""
    valid = VALID.to(phi.device)
    gx = torch.nn.functional.pad(phi[:, :, 1:] - phi[:, :, :-1], (0, 1))
    gy = torch.nn.functional.pad(phi[:, 1:, :] - phi[:, :-1, :], (0, 0, 0, 1))
    pool = lambda g: torch.nn.functional.avg_pool2d(g[:, None], SUB)[:, 0]
    s = torch.stack([pool(gx), pool(gy)], 1)
    s = s - (s * valid).sum((-2, -1), keepdim=True) / valid.sum()
    return s * valid


def xcorr(a, b):
    """Cross-correlation map of two slope frames, normalised by the number of overlapping valid subapertures."""
    n = 2 * NS
    valid = VALID.to(a.device)
    c = torch.fft.irfft2(torch.fft.rfft2(a, s=(n, n)).conj() * torch.fft.rfft2(b, s=(n, n)), s=(n, n)).sum(1).mean(0)
    v = torch.fft.rfft2(valid, s=(n, n))
    ov = torch.fft.irfft2(v.conj() * v, s=(n, n))
    return torch.fft.fftshift(c / ov.clamp_min(20.0))


@torch.no_grad()
def peak_curve(layer, speed, cfg, B=48, T=640, seed=5):
    """Mean of the 3 x 3 window around the wind-shifted correlation peak, for every lag, normalised to lag 0."""
    ws = (speed, 0.0) if layer == 0 else (0.0, speed)
    atm = Atmosphere(cfg, B, seed, DEV, wind_speeds=ws, wind_dirs=(DIRECTION, DIRECTION))
    S = []
    for _ in range(T):
        S.append(slopes(torch.fft.ifft2(atm.state[layer]).real[:, :NPX, :NPX]))
        atm.advance()
    out = {}
    for lag in LAGS:
        c = sum(xcorr(S[t0], S[t0 + lag]) for t0 in range(0, T - lag, 8))
        ix = NS + round(speed * math.cos(DIRECTION) * lag * 1e-3 / 0.5)
        iy = NS + round(speed * math.sin(DIRECTION) * lag * 1e-3 / 0.5)
        out[lag] = float(c[iy - 1:iy + 2, ix - 1:ix + 2].mean())
    return {lag: v / out[0] for lag, v in out.items()}


@torch.no_grad()
def delay_floor(cfg, B=50, T=WARM + 20 + 200):
    """Right-half contrast with oracle knowledge: zero delay vs exact 2-frame prediction, phase only vs + half-plane."""
    o, _, Pm = setup(cfg, DEV)
    ep = generate_episode(cfg, o, B, T, seed=SEED_TEST, predict=True)
    illum = o.sub_illum.clamp_min(0.25)
    AR = FocalAlign(o, rel_reg=0.05).AR

    def half(E, gain):                    # true subaperture amplitude map -> DM command cancelling it on the right
        I = torch.nn.functional.avg_pool2d(((E.real ** 2 + E.imag ** 2) * o.P ** 2)[:, None], o.sub)[:, 0]
        a = 0.5 * (I / illum - 1.0) * o.sub_valid
        return gain * (a.flatten(1) @ AR.T).reshape(a.shape)

    def score(cmd):
        acc = [torch.stack(o.dh_means(measure(o, ep.E[:, t], cmd(t), None, noise=False)["C"])) for t in range(WARM + 20, T)]
        a = torch.stack(acc).mean((0, 2))
        return {"C_right": float(a[1]), "C_left": float(a[2])}

    return {"zero_delay_phase_only": score(lambda t: project(Pm, ep.phi[:, t])),
            "exact_prediction_phase_only": score(lambda t: project(Pm, ep.phi_pred[:, t])),
            "zero_delay_phase_plus_half_plane": score(lambda t: project(Pm, ep.phi[:, t]) + half(ep.E[:, t], 1.0)),
            "exact_prediction_phase_plus_half_plane": score(lambda t: project(Pm, ep.phi_pred[:, t]) + half(ep.E_pred[:, t], 1.1))}


def new_after_delay(cfg, speed, layer, nsteps=2):
    """Fraction of a layer's variance that is new (cannot be predicted from the past) after `nsteps` frames."""
    if cfg.boil_rate is None:
        return 1.0 - (cfg.alpha1, cfg.alpha2)[layer] ** (2 * nsteps)
    lnR = -cfg.dt * (cfg.boil_rate[0] + cfg.boil_rate[1] * speed)          # log correlation after one frame, AR(1)
    if cfg.boil_order == 1:
        return 1.0 - math.exp(2 * nsteps * lnR)
    n = cfg.boil_match / cfg.dt
    x = math.sqrt(-2.0 * n * lnR)
    for _ in range(50):                                                    # ln(1 + x) - x = n lnR
        x -= (math.log1p(x) - x - n * lnR) * (1.0 + x) / (-x)
    rho = math.exp(-x / n)
    assert nsteps == 2
    return (1.0 - rho ** 2) ** 3 / (1.0 + rho ** 2) * (1.0 + 4.0 * rho ** 2)


def new_weighted(cfg, m=201):
    """The same fraction for the whole atmosphere: mean over the wind ranges of the episodes, layers weighted by their share
    of the turbulence. Both layers have the same spatial spectrum, so this is the share of the phase power at every spatial
    scale that no controller with a 2-frame delay can remove."""
    mean = lambda layer, v: sum(new_after_delay(cfg, v[0] + (v[1] - v[0]) * i / (m - 1), layer) for i in range(m)) / m
    return (1.0 - cfg.frac_high) * mean(0, cfg.v1) + cfg.frac_high * mean(1, cfg.v2)


def main():
    r0, r1 = BOIL_MEASURED
    SMOOTH = "measured law, smooth start (common.MEASURED_SMOOTH)"
    settings = {"measured law (common.MEASURED)": MEASURED, SMOOTH: MEASURED_SMOOTH, "MAIN of this project": MAIN,
                "original design value": MAIN.with_(**SPEC_ALPHA)}
    frozen_cfg = MAIN.with_(alpha1=1.0, alpha2=1.0)
    rate = lambda a: -math.log(a) / MAIN.dt
    res = {"what": __doc__.strip().split("\n")[0], "literature": LITERATURE,
           "measured_law": {"rate_per_s": f"{r0} + {r1} * wind speed [m/s]", "source": LITERATURE[0]["source"]},
           "decay_rate_per_s_of_each_setting": {
               "measured law": {"ground layer, 5-10 m/s": [r0 + r1 * 5, r0 + r1 * 10], "jet stream, 20-35 m/s": [r0 + r1 * 20, r0 + r1 * 35]},
               "MAIN of this project": {"ground layer": rate(MAIN.alpha1), "jet stream": rate(MAIN.alpha2)},
               "original design value": {"ground layer": rate(SPEC_ALPHA["alpha1"]), "jet stream": rate(SPEC_ALPHA["alpha2"])}},
           "short_lag_models": {
               "measured law (common.MEASURED)": "AR(1): correlation exp(-rate * lag), kink at zero lag (the paper's straight line)",
               SMOOTH: "critically damped AR(2): correlation (1 + lag/t0) exp(-lag/t0), flat at zero lag; t0 set so that the "
                       "correlation after 0.1 s is the same as for the AR(1)",
               "note": "the papers read fix the decay for lags of 0.1 s and longer; which shape holds within the 2-ms delay "
                       "was not measured in any of them"},
           "new_and_unpredictable_fraction_after_2_frames": {
               tag: {f"{name}": new_after_delay(cfg, speed, layer) for name, (layer, speed, _) in PAPER_EXAMPLES.items()}
               for tag, cfg in settings.items()},
           "new_and_unpredictable_fraction_after_2_frames_whole_atmosphere": {tag: new_weighted(cfg) for tag, cfg in settings.items()},
           "simulator_measurement": {}}
    for name, (layer, speed, paper_rate) in PAPER_EXAMPLES.items():
        frozen = peak_curve(layer, speed, frozen_cfg)
        row = {"paper": {"fitted_decay_per_s_of_this_layer": paper_rate, "law_per_s": r0 + r1 * speed,
                         "peak_at_100ms_this_layer": 1 - paper_rate * 0.1, "peak_at_100ms_law": 1 - (r0 + r1 * speed) * 0.1}}
        for tag, cfg in settings.items():
            cur = peak_curve(layer, speed, cfg)
            ratio = {lag: cur[lag] / frozen[lag] for lag in LAGS if frozen[lag] > 0.05}
            row[tag] = {"peak_vs_frozen_at_lag_ms": {str(k): round(v, 4) for k, v in ratio.items()},
                        "rate_per_s_from_100ms": -math.log(ratio[100]) / 0.1}
            print(f"{name:32s} {tag:52s} 2 ms {ratio[2]:.4f}  10 ms {ratio[10]:.4f}  100 ms {ratio[100]:.3f}  "
                  f"-> {row[tag]['rate_per_s_from_100ms']:.2f} /s   (paper: {paper_rate} /s, law {r0 + r1 * speed:.2f} /s)", flush=True)
        res["simulator_measurement"][name] = row
    res["delay_floor_test_episodes"] = {"measured law (common.MEASURED)": delay_floor(MEASURED), SMOOTH: delay_floor(MEASURED_SMOOTH),
                                        "MAIN of this project": delay_floor(MAIN)}
    for tag, r in res["delay_floor_test_episodes"].items():
        print(tag, {k: f"{v['C_right']:.3e}" for k, v in r.items()}, flush=True)
    path = os.path.join(ROOT, "results", "boiling_check.json")
    json.dump(res, open(path, "w"), indent=1)
    print("saved", path)


if __name__ == "__main__":
    main()
