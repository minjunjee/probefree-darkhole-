"""Closed-loop engine shared by classical baselines, oracles and neural controllers.

Timeline (delay = 2 frames): the command computed from the measurements of frame t is applied
to the DM during frame t+2. Zero-delay oracles bypass the buffer.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from .optics import Atmosphere, Optics, SimConfig, CDTYPE, RDTYPE


@dataclass
class Episode:
    """Pre-generated truth for B independent episodes of T frames (identical for every controller)."""
    E: torch.Tensor                    # (B,T,n,n) complex pupil field at lam0 (no pupil mask)
    phi: torch.Tensor                  # (B,T,n,n) effective phase [rad]
    n_phot: torch.Tensor               # (B,) science photons / frame
    ncpa: torch.Tensor | None = None   # (B,n,n) rad
    E_pred: torch.Tensor | None = None     # (B,T,n,n) ideal 'delay'-step-ahead prediction of E
    phi_pred: torch.Tensor | None = None
    E_multi: list | None = None        # list over wavelengths of (B,T,n,n) (broadband evaluation)
    lam_ratios: tuple = (1.0,)
    meta: dict = field(default_factory=dict)

    @property
    def B(self):
        return self.E.shape[0]

    @property
    def T(self):
        return self.E.shape[1]


@torch.no_grad()
def generate_episode(cfg: SimConfig, optics: Optics, B: int, T: int, seed: int, *, scint: bool = True,
                     predict: bool = False, lam_ratios=(1.0,), h2=None, n_phot=None, ncpa_nm=None,
                     wind_dirs=None, wind_speeds=None, wind_event=None, atm: Atmosphere | None = None,
                     spinup: int = 0) -> Episode:
    """wind_event = (frame, layer, rotate_rad): sudden wind-direction change (OOD test)."""
    dev = optics.device
    if atm is None:
        atm = Atmosphere(cfg, B, seed, dev, h2=h2, wind_dirs=wind_dirs, wind_speeds=wind_speeds)
        for _ in range(spinup):
            atm.advance()
    n = cfg.n_pupil
    E = torch.empty(B, T, n, n, dtype=CDTYPE, device=dev)
    phi = torch.empty(B, T, n, n, dtype=RDTYPE, device=dev)
    multi = [torch.empty(B, T, n, n, dtype=CDTYPE, device=dev) for _ in lam_ratios] if len(lam_ratios) > 1 else None
    Ep = torch.empty_like(E) if predict else None
    pp = torch.empty_like(phi) if predict else None
    pred_q = []
    for t in range(T):
        if wind_event is not None and t == wind_event[0]:
            atm.set_wind(wind_event[1], rotate=wind_event[2])
        f = atm.fields(lam_ratios=lam_ratios if multi is not None else (1.0,), scint=scint)
        i0 = list(lam_ratios).index(1.0) if multi is not None else 0
        E[:, t], phi[:, t] = f["E"][i0], f["phi"]
        if multi is not None:
            for k in range(len(lam_ratios)):
                multi[k][:, t] = f["E"][k]
        if predict:
            # prediction for frame t+delay made from the exact state at frame t
            fp = atm.fields(state=atm.predicted_state(cfg.delay), scint=scint)
            pred_q.append((fp["E"][0], fp["phi"]))
            if t >= cfg.delay:
                Ep[:, t], pp[:, t] = pred_q[t - cfg.delay]
            else:
                Ep[:, t], pp[:, t] = f["E"][0], f["phi"]
        atm.advance()
    g = atm.gen
    if n_phot is None:
        n_phot = cfg.n_phot
    n_phot = torch.as_tensor(n_phot, dtype=RDTYPE, device=dev).reshape(-1).expand(B).clone()
    ncpa_nm = cfg.ncpa_nm if ncpa_nm is None else ncpa_nm
    ncpa = None
    if torch.as_tensor(ncpa_nm).abs().max() > 0:
        ncpa = optics.make_ncpa(B, ncpa_nm, gen=g)
    return Episode(E=E, phi=phi, n_phot=n_phot, ncpa=ncpa, E_pred=Ep, phi_pred=pp, E_multi=multi,
                   lam_ratios=tuple(lam_ratios), meta={"speed": atm.speed, "dir": atm.dir, "h2": atm.h2, "atm": atm})


def measure(optics: Optics, E_in: torch.Tensor, cmd: torch.Tensor, n_phot, ncpa=None, gen=None,
            noise: bool = True):
    """Apply the DM and produce every sensor output for one frame.

    E_in (B,n,n) complex without pupil mask; cmd (B,na,na), or (B,2,na,na) for the two-stage loop.
    Returns dict with residual field, WFS slopes/intensity, true contrast image C and noisy contrast
    image Cn; phi_dm is the total DM phase.
    """
    cfg = optics.cfg
    cmd2 = None
    if cmd.dim() == 4:          # two-stage loop (M5c): [:, 0] is seen by the WFS, [:, 1] only by the science path
        cmd, cmd2 = cmd[:, 0], cmd[:, 1]
    phi_dm = optics.dm_phase(cmd)
    E_res = E_in * optics.P * torch.polar(torch.ones_like(phi_dm), -phi_dm)
    n_wfs = None if (not noise or n_phot is None) else n_phot * cfg.wfs_phot_ratio
    gx, gy, isub = optics.wfs(E_res, n_wfs, gen=gen)
    E_sci = E_res
    if cmd2 is not None:
        phi2 = optics.dm_phase(cmd2)
        E_sci = E_sci * torch.polar(torch.ones_like(phi2), -phi2)
        phi_dm = phi_dm + phi2
    if ncpa is not None:
        E_sci = E_sci * torch.polar(torch.ones_like(ncpa), ncpa)
    C = optics.contrast(E_sci)
    Cn = optics.detect(C, n_phot if noise else None, gen=gen)
    return {"phi_dm": phi_dm, "E_res": E_res, "E_sci": E_sci, "gx": gx, "gy": gy, "isub": isub, "C": C, "Cn": Cn}


class Controller:
    zero_delay = False

    def reset(self, B: int, device, c0: torch.Tensor | None = None):
        pass

    def step(self, obs: dict) -> torch.Tensor:           # delayed controllers
        raise NotImplementedError

    def command_now(self, truth: dict) -> torch.Tensor:  # zero-delay oracles
        raise NotImplementedError


@torch.no_grad()
def rollout(optics: Optics, ep: Episode, ctrl: Controller, *, t0: int = 0, T: int | None = None,
            buf: list | None = None, burn: int = 0, noise: bool = True, seed: int = 1234,
            planet: tuple | None = None, keep_frames: bool = False, broadband: bool = False,
            reset: bool = True) -> dict:
    """Run a controller on a pre-generated episode and collect metrics.

    planet = (ux, uy): also accumulate the off-axis (planet) coronagraphic image, unit flux ratio.
    broadband: evaluate the science image as the incoherent mean over ep.E_multi wavelengths
               (the controller still senses / is driven at lam0 optics, but the camera is broadband).
    """
    cfg = optics.cfg
    B, dev = ep.B, optics.device
    T = ep.T - t0 if T is None else T
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    na = cfg.n_act
    if buf is None:
        buf = [torch.zeros(B, na, na, device=dev, dtype=RDTYPE) for _ in range(cfg.delay)]
    if reset:
        ctrl.reset(B, dev, c0=buf[-1])
    keys = ["C_full", "C_right", "C_left", "phase_rms", "strehl"]
    out = {k: torch.zeros(B, T, device=dev) for k in keys}
    img = torch.zeros(B, cfg.n_det, cfg.n_det, device=dev)
    pimg = torch.zeros_like(img) if planet is not None else None
    frames = [] if keep_frames else None
    pframes = []
    nacc = 0
    for i in range(T):
        t = t0 + i
        truth = {"E": ep.E[:, t], "phi": ep.phi[:, t], "t": t}
        if ep.E_pred is not None:
            truth["E_pred"], truth["phi_pred"] = ep.E_pred[:, t], ep.phi_pred[:, t]
            if t + cfg.delay < ep.T:      # prediction for frame t+delay, available at frame t
                truth["E_pred_next"] = ep.E_pred[:, t + cfg.delay]
                truth["phi_pred_next"] = ep.phi_pred[:, t + cfg.delay]
        c_app = ctrl.command_now(truth) if ctrl.zero_delay else buf[0]
        m = measure(optics, ep.E[:, t], c_app, ep.n_phot, ep.ncpa, gen=gen, noise=noise)
        C = m["C"]
        if broadband and ep.E_multi is not None:
            C = torch.zeros_like(C)
            Ipk = 0.0
            for k, lr in enumerate(ep.lam_ratios):
                Ek = ep.E_multi[k][:, t] * optics.P * torch.polar(torch.ones_like(m["phi_dm"]), -m["phi_dm"] / lr)
                if ep.ncpa is not None:
                    Ek = Ek * torch.polar(torch.ones_like(ep.ncpa), ep.ncpa / lr)
                Ed = optics.coronagraph(Ek, lam_ratio=lr)
                C = C + (Ed.real ** 2 + Ed.imag ** 2)
                Ipk = Ipk + (optics._mft_norm(lr) ** 2 * (optics.L * optics.P).sum().item()) ** 2
            C = C / Ipk
            m["C"] = C
            m["Cn"] = optics.detect(C, ep.n_phot if noise else None, gen=gen)
        f, r, l = optics.dh_means(C)
        out["C_full"][:, i], out["C_right"][:, i], out["C_left"][:, i] = f, r, l
        out["phase_rms"][:, i] = optics.phase_stats(ep.phi[:, t] - m["phi_dm"])
        out["strehl"][:, i] = optics.strehl(m["E_sci"])          # science beam = planet throughput
        if i >= burn:
            img += C
            nacc += 1
            if planet is not None:
                Ep = m["E_sci"] * optics.tilt(*planet)
                Cp = optics.contrast(Ep)
                pimg += Cp
                if keep_frames:
                    pframes.append(Cp[0].cpu())
        if keep_frames:
            frames.append(C[0].cpu())
        if not ctrl.zero_delay:
            obs = {"gx": m["gx"], "gy": m["gy"], "isub": m["isub"], "Cn": m["Cn"], "c_app": c_app,
                   "c_last": buf[-1], "t": t, "truth": truth, "n_phot": ep.n_phot}
            c_new = ctrl.step(obs)
            buf = buf[1:] + [c_new]
        else:
            buf = buf[1:] + [c_app]
    out["img"] = img / max(nacc, 1)
    if planet is not None:
        out["planet_img"] = pimg / max(nacc, 1)
    out["buf"] = buf
    out["burn"] = burn
    if keep_frames:
        out["frames"] = torch.stack(frames)
        if pframes:
            out["planet_frames"] = torch.stack(pframes)
    return out


def summarize(optics: Optics, res: dict) -> dict:
    """Scalar summary of a rollout (time-mean after burn-in, then mean / std over episodes)."""
    b = res["burn"]
    lam_nm = optics.cfg.lam0 * 1e9
    s = {}
    for k in ["C_full", "C_right", "C_left", "strehl", "phase_rms"]:
        v = res[k][:, b:].mean(dim=1)
        s[k] = v.mean().item()
        s[k + "_std"] = v.std().item() if v.numel() > 1 else 0.0
    # contrast normalised by the actual planet throughput (immune to "Strehl dumping")
    s["C_right_norm"] = (res["C_right"][:, b:] / res["strehl"][:, b:].clamp_min(1e-3)).mean().item()
    s["C_left_norm"] = (res["C_left"][:, b:] / res["strehl"][:, b:].clamp_min(1e-3)).mean().item()
    s["phase_rms_rad"] = s.pop("phase_rms")
    s["phase_rms_nm"] = s["phase_rms_rad"] * lam_nm / (2 * math.pi)
    return s
