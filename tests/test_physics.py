"""Step-0 physics gate: UT-1 .. UT-4 (+ numerical sanity checks).

Run:  CUDA_VISIBLE_DEVICES=1 python -m pytest tests/test_physics.py -q -s
or :  CUDA_VISIBLE_DEVICES=1 python tests/test_physics.py      (writes results/ut_results.json)
"""
import json
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.baselines import Integrator, PhaseOracle, adam_dark_hole, build_projector, build_reconstructor, project
from src.loop import generate_episode, rollout, summarize
from src.optics import CDTYPE, Optics, SimConfig, fresnel_alias_ok

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CONFIGS = {
    "D8_0.85um": SimConfig(D=8.0, lam0=0.85e-6),
    "D8_1.65um": SimConfig(D=8.0, lam0=1.65e-6),
    "D4_1.65um": SimConfig(D=4.0, lam0=1.65e-6),
}
LOG = {}
_cache = {}


@pytest.fixture(scope="session", autouse=True)
def _dump_log():
    yield
    os.makedirs("results", exist_ok=True)
    with open("results/ut_results.json", "w") as f:
        json.dump(LOG, f, indent=2)


def get(name):
    if name not in _cache:
        cfg = CONFIGS[name]
        o = Optics(cfg, DEV)
        _cache[name] = (cfg, o, build_projector(o))
    return _cache[name]


@pytest.mark.parametrize("name", list(CONFIGS))
def test_ut1_coronagraph_null(name):
    """UT-1: plane wave -> mean contrast in Omega_full < 1e-7 (target 1e-8)."""
    cfg, o, _ = get(name)
    flat = o.P.to(CDTYPE)[None]
    assert flat.dtype == torch.complex64
    c_cal = o.dh_means(o.contrast(flat))[0].item()
    c_raw = o.dh_means(o.contrast(flat, calibrate=False))[0].item()
    c_raw_hr = o.dh_means(o.contrast(flat, calibrate=False, n_grid=2048))[0].item()
    # off-axis throughput and 4th-order tilt rejection (physical fidelity of the calibrated vortex)
    thr = (o.contrast(flat * o.tilt(6.0)).sum() / o.direct_psf(flat * o.tilt(6.0)).sum()).item()
    l1 = o.contrast(flat * o.tilt(0.1), n_grid=2048).sum().item()
    l2 = o.contrast(flat * o.tilt(0.2), n_grid=2048).sum().item()
    order = math.log(l2 / l1) / math.log(2.0)
    LOG.setdefault("UT1", {})[name] = {"null_calibrated": c_cal, "null_raw_fft256": c_raw, "null_raw_fft2048": c_raw_hr,
                                       "planet_throughput_6ld": thr, "tilt_leak_power_law": order}
    assert c_cal < 1e-8
    assert thr > 0.8
    assert 3.5 < order < 4.5          # charge-4 vortex: leak ~ tilt^4


@pytest.mark.parametrize("name", list(CONFIGS))
def test_ut2_fresnel_scintillation(name):
    """UT-2: sigma_I/I in [0.10, 0.35] after 12 km, energy conserved < 1 %, no aliasing."""
    cfg, o, _ = get(name)
    ep = generate_episode(cfg, o, B=16, T=3, seed=11)
    I = ep.E[:, 0].abs() ** 2
    sig = (I[:, o.Pbin].std() / I[:, o.Pbin].mean()).item()
    atm = ep.meta["atm"]
    Efull = torch.fft.ifft2(torch.fft.fft2(torch.polar(torch.ones(8, 512, 512, device=DEV), torch.randn(8, 512, 512, device=DEV)))
                            * torch.polar(torch.ones_like(atm.f2), -math.pi * cfg.lam0 * cfg.h2 * atm.f2))
    e_err = abs((Efull.abs() ** 2).mean().item() - 1.0)
    pup_err = abs(I[:, o.Pbin].mean().item() - 1.0)
    ok, val = fresnel_alias_ok(cfg)
    # no scintillation when h2 = 0
    ep0 = generate_episode(cfg, o, B=4, T=1, seed=11, h2=0.0)
    sig0 = ((ep0.E[:, 0].abs() ** 2)[:, o.Pbin].std()).item()
    LOG.setdefault("UT2", {})[name] = {"sigma_I": sig, "energy_err_full_grid": e_err, "pupil_mean_I_err": pup_err,
                                       "alias_metric(<pi)": val, "sigma_I_h0": sig0}
    assert 0.10 <= sig <= 0.35
    assert e_err < 0.01 and pup_err < 0.01
    assert ok and sig0 < 1e-4


@pytest.mark.parametrize("name", list(CONFIGS))
def test_ut3_halfplane_oracle_beats_phase_oracle(name):
    """UT-3: static half-plane Adam oracle beats the phase-only oracle on Omega_right by >= 5x,
    at the cost of a brighter Omega_left and a larger pupil phase RMS."""
    cfg, o, Pm = get(name)
    ep = generate_episode(cfg, o, B=16, T=1, seed=21)
    E, phi = ep.E[:, 0], ep.phi[:, 0]
    c0 = project(Pm, phi)

    def stats(c):
        ph = o.dm_phase(c)
        f, r, l = o.dh_means(o.contrast(E * o.P * torch.polar(torch.ones_like(ph), -ph)))
        return r.mean().item(), l.mean().item(), o.phase_stats(phi - ph).mean().item()

    r0, l0, p0 = stats(c0)
    r1, l1, p1 = stats(adam_dark_hole(o, E, c0, o.m_right, 400, 0.02))
    # single DM cannot do the same over 360 deg: full-dark-hole Adam oracle
    cf = adam_dark_hole(o, E, c0, o.m_full, 400, 0.02)
    rf, lf, pf = stats(cf)
    LOG.setdefault("UT3", {})[name] = {"phase_oracle": {"C_right": r0, "C_left": l0, "rms_rad": p0},
                                       "halfplane_oracle": {"C_right": r1, "C_left": l1, "rms_rad": p1},
                                       "fullDH_oracle": {"C_right": rf, "C_left": lf, "rms_rad": pf},
                                       "gain_right": r0 / r1, "left_ratio": l1 / l0}
    assert r0 / r1 >= 5.0
    assert l1 > l0 and p1 > p0


def test_ut4_wind_driven_halo():
    """UT-4: with a 2-frame delay the integrator leaves a wind-driven halo that grows with wind
    speed and is elongated along the wind direction."""
    name = "D4_1.65um"
    cfg, o, Pm = get(name)
    cfg = cfg.with_(alpha1=1.0, alpha2=1.0)
    R = build_reconstructor(o)
    out = {}
    U, V, Rr = o.U, o.V, o.R
    ann = (Rr >= 3) & (Rr <= 12)
    along = ann & (U.abs() > 2.0 * V.abs())       # wind along x
    perp = ann & (V.abs() > 2.0 * U.abs())
    for v in [5.0, 15.0, 30.0, 45.0]:
        ep = generate_episode(cfg, o, B=8, T=100, seed=31, scint=False, wind_speeds=(v, v), wind_dirs=(0.0, 0.0))
        res = rollout(o, ep, Integrator(R, 0.5, 0.995), burn=40, noise=False)
        img = res["img"].mean(0)
        out[v] = {"C_full": summarize(o, res)["C_full"], "along": img[along].mean().item(), "perp": img[perp].mean().item()}
    LOG["UT4"] = {str(k): v for k, v in out.items()}
    cs = [out[v]["C_full"] for v in [5.0, 15.0, 30.0, 45.0]]
    assert all(b > a for a, b in zip(cs, cs[1:]))
    assert cs[-1] / cs[0] > 5.0
    assert out[45.0]["along"] / out[45.0]["perp"] > 3.0


def test_numerics_grid_convergence_and_units():
    """Extra: 256-grid vortex vs 1024-grid reference on aberrated fields; photometric units."""
    cfg, o, Pm = get("D4_1.65um")
    ep = generate_episode(cfg, o, B=8, T=1, seed=41)
    E, phi = ep.E[:, 0], ep.phi[:, 0]
    ph = o.dm_phase(project(Pm, phi))
    Er = E * o.P * torch.polar(torch.ones_like(ph), -ph)
    a = o.dh_means(o.contrast(Er))[0].mean().item()
    b = o.dh_means(o.contrast(Er, n_grid=1024))[0].mean().item()
    flat = o.P.to(CDTYPE)[None]
    enc = (o.direct_psf(flat).sum() * o.I_peak / (o.P2sum * (o.L ** 2).sum() / o.P2sum)).item()   # encircled energy in FoV
    LOG["numerics"] = {"C_full_fft256": a, "C_full_fft1024": b, "rel_diff": abs(a - b) / b, "encircled_energy_pm16ld": enc,
                       "peak_pixel_fraction": o.peak_frac}
    assert abs(a - b) / b < 0.03
    assert 0.9 < enc <= 1.001


if __name__ == "__main__":
    code = pytest.main([__file__, "-q", "-s"])
    print(open("results/ut_results.json").read())
    sys.exit(code)
