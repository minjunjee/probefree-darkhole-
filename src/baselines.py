"""Classical controllers and oracles (M0, M1, M2 and the Exp-0 / UT-3 reference bounds)."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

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
    optics.RIM = (R @ IM).to(RDTYPE)          # command -> its WFS-visible part (used by pseudo-open-loop control)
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


# --------------------------------------------------------------------------------------
# classical linear predictive control (no neural network)
# --------------------------------------------------------------------------------------
def half_plane_matrix(optics: Optics) -> torch.Tensor:
    """A_R (na^2, na^2): amplitude map -> DM command cancelling its field on the right half-plane.
    The same fixed EFC-type matrix the neural controllers use (model.FocalAlign.AR)."""
    if not hasattr(optics, "_AR"):
        from .model import FocalAlign
        optics._AR = FocalAlign(optics).AR
    return optics._AR


class LinearPredictive(Controller):
    """LP / LPH: data-driven linear predictive controller, optionally with the half-plane offset.

    Sensors: the same Shack-Hartmann slopes (LP) and slopes + subaperture intensities (LPH) that M3 / M5a use.
      z_phi = R (s + IM c_applied)     pseudo-open-loop phase (command units)
      z_a   = (I_sub / illum - 1) / 2  scintillation amplitude map
    Both maps are predicted `delay` frames ahead by a spatially invariant FIR filter (k x k stencil over the
    last nt frames) whose weights are re-fitted every frame by regularised least squares on the episode's own
    past telemetry: z(t) is regressed on z(t-delay), z(t-delay-1), ...  (the idea of EOF-type predictive AO
    control, with shared weights across the aperture so that a few tens of frames are enough).
      command(t + delay) = z_phi_pred                           (LP, phase only)
                         = z_phi_pred + amp_gain * A_R z_a_pred (LPH, half-plane dark hole)
    cross=True lets the phase and amplitude maps predict each other; ridge may be a (phase, amplitude) pair.
    During the first `warm` frames it runs the same hand-over integrator as the neural controllers while it
    already collects telemetry.
    """
    S_PHI, S_AMP = 0.2, 0.05           # feature scales [rad], [relative amplitude]

    def __init__(self, optics: Optics, R: torch.Tensor, half: bool = False, *, k: int = 5, nt: int = 8,
                 ridge: float = 1e-2, forget: float = 1.0, cross: bool = False, warm: int = 20,
                 handover: tuple = (0.8, 0.99), c_max: float = 30.0, n_min: int = 4, amp_gain: float = 1.2,
                 inv_leak: float = 0.3):
        # defaults: tuned on validation episodes only (results/lp_tuning.json), never on the test seeds
        self.o, self.R, self.half = optics, R, half
        self.k, self.nt, self.ridge, self.forget, self.cross = k, nt, ridge, forget, cross
        self.warm, self.handover, self.c_max, self.n_min, self.amp_gain = warm, handover, c_max, n_min, amp_gain
        self.inv_leak = inv_leak               # per-step leak of the WFS-invisible part of the command (1 = drop it)
        self.C = 2 if half else 1
        self.d = optics.cfg.delay
        self.AR = half_plane_matrix(optics) if half else None
        self.valid = optics.sub_valid                                  # illuminated subapertures (na = n_sub grid)
        self.illum = optics.sub_illum.clamp_min(0.25)
        # where each map is defined: phase on the active actuators, amplitude on the illuminated subapertures
        self.masks = torch.stack([optics.act_mask] + ([self.valid] if half else []))[None]
        p = k // 2
        er = (F.avg_pool2d(self.valid[None, None], k, 1, p)[0, 0] > 1.0 - 1e-6).to(RDTYPE)
        self.m_fit = er.flatten()[None, None, :]                       # samples whose whole stencil is measured
        # feature bookkeeping: unfold order is (lag, channel, ky, kx); drop the (lag 0, centre) entry of every
        # channel (identically zero after subtracting the centre value) and append the raw amplitude centre
        k2, C = k * k, self.C
        keep = [i for i in range(nt * C * k2) if not (i // k2 < C and i % k2 == k2 // 2)]
        self.keep = torch.tensor(keep, dtype=torch.long, device=optics.device)
        chan = [(i // k2) % C for i in keep] + ([1] if half else [])
        self.chan = torch.tensor(chan, dtype=torch.long, device=optics.device)
        self.P = len(chan)

    # -- helpers -----------------------------------------------------------------------
    def _fill(self, z):
        """Smooth extension of the measured maps beyond the illuminated pupil (so edge stencils are complete)."""
        w = self.masks.clone()
        z = z * w
        for _ in range(self.k // 2 + 3):
            num, den = F.avg_pool2d(z, 3, 1, 1), F.avg_pool2d(w, 3, 1, 1)
            z = torch.where(w > 0, z, num / den.clamp_min(1e-6))
            w = torch.where(w > 0, w, (den > 0).to(RDTYPE))
        return z

    def _features(self, lags):
        """lags: list of nt filled maps (B,C,na,na), newest first -> (B,P,na^2)."""
        k = self.k
        B, C = lags[0].shape[:2]
        X = F.unfold(F.pad(torch.cat(lags, 1), (k // 2,) * 4, mode="replicate"), k)       # (B, nt*C*k2, na^2)
        cen = lags[0].flatten(2)                                                           # (B,C,na^2)
        X = (X.reshape(B, self.nt, C, k * k, -1) - cen[:, None, :, None, :]).reshape(B, self.nt * C * k * k, -1)
        X = X[:, self.keep]
        if self.half:
            X = torch.cat([X, cen[:, 1:2]], 1)
        return X

    def _solve(self):
        eye = torch.eye(self.P, device=self.A.device, dtype=torch.float64)
        W = torch.zeros(self.A.shape[0], self.P, self.C, device=self.A.device, dtype=torch.float64)
        groups = [(None, slice(None))] if (self.cross or self.C == 1) else [(0, slice(0, 1)), (1, slice(1, 2))]
        for c, sl in groups:
            idx = torch.arange(self.P, device=self.A.device) if c is None else (self.chan == c).nonzero()[:, 0]
            A = self.A[:, idx][:, :, idx]
            rg = self.ridge if isinstance(self.ridge, float) else self.ridge[c or 0]      # (phase, amplitude)
            lam = rg * A.diagonal(dim1=1, dim2=2).mean(1).clamp_min(1e-12)
            A = A + lam[:, None, None] * eye[: idx.numel(), : idx.numel()]
            W[:, idx, sl] = torch.linalg.solve(A, self.b[:, idx, sl])
        return W.to(RDTYPE)

    # -- controller --------------------------------------------------------------------
    def reset(self, B, device, c0=None):
        self.hist = []
        self.A = torch.zeros(B, self.P, self.P, device=device, dtype=torch.float64)
        self.b = torch.zeros(B, self.P, self.C, device=device, dtype=torch.float64)
        self.n = 0
        self.t = 0

    def step(self, obs):
        o, d, nt = self.o, self.d, self.nt
        r = recon(self.R, obs["gx"], obs["gy"])
        # pseudo-open-loop phase = R (s + IM c_applied): only the part of the applied command the WFS can see is
        # added back, otherwise invisible DM modes would be integrated without feedback
        seen = (obs["c_app"].flatten(1) @ o.RIM.T).reshape(r.shape)
        seen = seen + (1.0 - self.inv_leak) * (obs["c_app"] - seen)
        z = [(r + seen) / self.S_PHI]
        if self.half:
            z.append(0.5 * (obs["isub"] / self.illum - 1.0) / self.S_AMP)
        z = torch.stack(z, 1) * self.masks
        zf = self._fill(z)
        self.hist.insert(0, (z, zf))
        del self.hist[nt + d:]
        if len(self.hist) >= nt + d:                 # regress z(t) on the frames that were available at t - delay
            X = (self._features([h[1] for h in self.hist[d:d + nt]]) * self.m_fit).double()
            y = ((z - self.hist[d][0]).flatten(2) * self.m_fit).double()
            self.A = self.forget * self.A + X @ X.transpose(1, 2)
            self.b = self.forget * self.b + X @ y.transpose(1, 2)
            self.n += 1
        self.t += 1
        if self.t <= self.warm:                      # hand-over integrator (identical to common.HANDOVER)
            g, leak = self.handover
            return leak * obs["c_last"] + g * r
        pred = zf
        if self.n >= self.n_min:
            X = self._features([h[1] for h in self.hist[:nt]])
            pred = zf + (X.transpose(1, 2) @ self._solve()).transpose(1, 2).reshape(zf.shape)
        c = pred[:, 0] * self.S_PHI
        if self.half:
            a = (pred[:, 1] * self.S_AMP * self.valid).flatten(1)
            c = c + self.amp_gain * (a @ self.AR.T).reshape(c.shape)
        return torch.clamp(c * o.act_mask, -self.c_max, self.c_max)
