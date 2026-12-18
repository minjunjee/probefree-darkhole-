"""Classical controllers and oracles (M0, M1, M2 and the Exp-0 / UT-3 reference bounds)."""
from __future__ import annotations

import math

import torch

from .loop import Controller
from .optics import Optics, RDTYPE


# --------------------------------------------------------------------------------------
# linear algebra helpers
# --------------------------------------------------------------------------------------
@torch.no_grad()
def build_reconstructor(optics: Optics, rel_cond: float = 0.03, poke: float = 0.05) -> torch.Tensor:
    """Least-squares slope -> DM-command reconstructor (2*ns^2 -> na^2), Tikhonov-regularised."""
    cfg, dev = optics.cfg, optics.device
    na = cfg.n_act
    eye = torch.eye(na * na, device=dev, dtype=RDTYPE).reshape(-1, na, na) * poke
    rows = []
    for chunk in eye.split(256):
        ph = optics.dm_phase(chunk)
        E = optics.P * torch.polar(torch.ones_like(ph), ph)
        gx, gy, _ = optics.wfs(E, None)
        rows.append(torch.cat([gx.flatten(1), gy.flatten(1)], dim=1) / poke)
    IM = torch.cat(rows, 0).T.double()                       # (2 ns^2, na^2)
    IM = IM * optics.act_mask.flatten().double()[None, :]
    U, S, Vh = torch.linalg.svd(IM, full_matrices=False)
    lam = rel_cond * S.max()
    Sinv = S / (S ** 2 + lam ** 2)
    R = (Vh.T * Sinv[None, :]) @ U.T
    R = R * optics.act_mask.flatten().double()[:, None]
    return R.to(RDTYPE)


@torch.no_grad()
def build_projector(optics: Optics, reg: float = 1e-4) -> torch.Tensor:
    """Pupil-weighted least-squares projector: phase map (n^2) -> DM commands (na^2)."""
    cfg, dev = optics.cfg, optics.device
    na, n = cfg.n_act, cfg.n_pupil
    eye = torch.eye(na * na, device=dev, dtype=RDTYPE).reshape(-1, na, na)
    G = torch.cat([optics.dm_phase(c).flatten(1) for c in eye.split(256)], 0).T.double()   # (n^2, na^2)
    w = optics.P.flatten().double()
    GtW = G.T * w[None, :]
    A = GtW @ G
    act = optics.act_mask.flatten().double()
    A = A + reg * torch.diag(A).max() * torch.eye(na * na, device=dev, dtype=torch.float64)
    A = A + torch.diag((1.0 - act) * 1e6 * torch.diag(A).max())
    Pm = torch.linalg.solve(A, GtW)
    return Pm.to(RDTYPE)


def recon(R: torch.Tensor, gx: torch.Tensor, gy: torch.Tensor) -> torch.Tensor:
    s = torch.cat([gx.flatten(1), gy.flatten(1)], dim=1)
    na = int(math.isqrt(R.shape[0]))
    return (s @ R.T).reshape(-1, na, na)


def project(Pm: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    na = int(math.isqrt(Pm.shape[0]))
    return (phi.flatten(1) @ Pm.T).reshape(-1, na, na)


# --------------------------------------------------------------------------------------
# controllers
# --------------------------------------------------------------------------------------
class NoAO(Controller):
    def reset(self, B, device, c0=None):
        self.c = torch.zeros_like(c0)

    def step(self, obs):
        return self.c


class Integrator(Controller):
    """M1: leaky integrator  c <- leak * c + gain * R s  (acts on residual slopes)."""

    def __init__(self, R: torch.Tensor, gain: float = 0.4, leak: float = 0.99):
        self.R, self.gain, self.leak = R, gain, leak

    def reset(self, B, device, c0=None):
        self.c = c0.clone()

    def step(self, obs):
        self.c = self.leak * self.c + self.gain * recon(self.R, obs["gx"], obs["gy"])
        return self.c


class PhaseOracle(Controller):
    """M2: zero-delay phase-only oracle, u_t = DM projection of the true phase.

    mode='now'   : true phase of the current frame (theoretical limit of phase-only control)
    mode='pred'  : ideal linear prediction made 'delay' frames earlier (causal phase-only limit)
    mode='stale' : true phase 'delay' frames ago (pure delay, no prediction)
    """
    zero_delay = True

    def __init__(self, Pm: torch.Tensor, mode: str = "now", delay: int = 2):
        self.Pm, self.mode, self.delay = Pm, mode, delay
        self.hist = []

    def reset(self, B, device, c0=None):
        self.hist = []

    def command_now(self, truth):
        if self.mode == "now":
            return project(self.Pm, truth["phi"])
        if self.mode == "pred":
            return project(self.Pm, truth["phi_pred"])
        self.hist.append(truth["phi"])
        return project(self.Pm, self.hist[max(0, len(self.hist) - 1 - self.delay)])


def adam_dark_hole(optics: Optics, E_in: torch.Tensor, c_init: torch.Tensor, mask: torch.Tensor,
                   n_iter: int = 300, lr: float = 0.02, ncpa=None, E_eval=None):
    """Direct Adam optimisation of the DM command minimising log10(mean contrast in `mask`).

    E_in (B,n,n) complex without pupil mask. Returns optimised command (B,na,na).
    """
    c = c_init.clone().requires_grad_(True)
    opt = torch.optim.Adam([c], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_iter, eta_min=lr * 0.05)
    msum = mask.sum()
    with torch.enable_grad():
        for _ in range(n_iter):
            opt.zero_grad(set_to_none=True)
            ph = optics.dm_phase(c)
            E = E_in * optics.P * torch.polar(torch.ones_like(ph), -ph)
            if ncpa is not None:
                E = E * torch.polar(torch.ones_like(ncpa), ncpa)
            C = optics.contrast(E)
            loss = torch.log10((C * mask).sum((-2, -1)) / msum + 1e-12).sum()
            loss.backward()
            opt.step()
            sched.step()
    return c.detach()


class HalfPlaneOracle(Controller):
    """Per-frame Adam dark-hole oracle (zero delay). mode='now' uses the true current field,
    mode='pred' the ideal 'delay'-step prediction (approximate causal bound of half-plane control).
    Warm-started from the previous frame's solution.
    """
    zero_delay = True

    def __init__(self, optics: Optics, Pm: torch.Tensor, mask: torch.Tensor, mode: str = "now",
                 n_iter_first: int = 300, n_iter: int = 60, lr: float = 0.02, ncpa=None):
        self.o, self.Pm, self.mask, self.mode = optics, Pm, mask, mode
        self.n1, self.n2, self.lr, self.ncpa = n_iter_first, n_iter, lr, ncpa
        self.delta = None

    def reset(self, B, device, c0=None):
        self.delta = None

    def command_now(self, truth):
        key = "" if self.mode == "now" else "_pred"
        E, phi = truth["E" + key], truth["phi" + key]
        base = project(self.Pm, phi)
        init = base if self.delta is None else base + self.delta
        c = adam_dark_hole(self.o, E, init, self.mask, self.n1 if self.delta is None else self.n2,
                           self.lr, ncpa=self.ncpa)
        self.delta = c - base
        return c
