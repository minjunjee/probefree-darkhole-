"""Light spatio-temporal controller (ConvGRU, ~0.5 M parameters) with focal-plane <-> pupil alignment.

All variants share the same backbone; they differ only in which sensor channels are switched on
and in the training loss:
    M3  slopes                      -> pupil phase loss
    M4  slopes + focal plane        -> full (360 deg) dark-hole loss
    M5a slopes + pupil intensity    -> half-plane dark-hole loss
    M5b slopes + focal plane        -> half-plane dark-hole loss   (probe-free, main)
    M6  slopes only                 -> half-plane dark-hole loss
    M5c focal plane only            -> half-plane dark-hole loss   (bonus: second stage behind a frozen M3)

Focal-plane <-> pupil alignment (fixed linear layers computed from the optical model, as in EFC):
    G, Ga    Jacobians: DM command / subaperture amplitude (pupil x) -> complex focal field (k)
    M        regularised inverse on the dark-hole annulus: focal field -> (amplitude map, phase map)
    A_R      amplitude map -> DM command that cancels its field on the right half-plane

Probe-free complex-field estimation with *natural probes* (no DM probe is ever applied).  The
controller keeps an explicit estimate s = (a_hat, p_hat) of what the WFS cannot see (scintillation
amplitude, NCPA phase) and corrects it every frame from the innovation of the camera image:
    K   = G r                     focal field of the WFS-seen residual phase (known, changes every frame)
    E   = K + Ga a_hat + G p_hat  predicted focal field
    e   = C_meas - |E|^2          innovation (intensity only)
    s  += mu * Re M[ E e / (2|E|^2 + eps) ]
Frozen flow turns the focal-plane speckle rotation into a translation of a_hat in pupil coordinates;
the network estimates the jet-stream velocity u and a_hat is advected by a sub-pixel Fourier shift.
M5a uses the same machinery but its innovation comes from the measured subaperture intensity.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .loop import Controller
from .optics import CDTYPE, Optics

VARIANTS = {
    "M3": dict(fp=False, inten=False, loss="phase"),
    "M4": dict(fp=True, inten=False, loss="full"),
    "M5a": dict(fp=False, inten=True, loss="right"),
    "M5b": dict(fp=True, inten=False, loss="right"),
    "M6": dict(fp=False, inten=False, loss="right"),
    "M5c": dict(fp=True, inten=False, loss="right", wfs=False),
}
CH = ["gx", "gy", "r", "d_app", "d_pend", "c_last", "r_prev", "va", "vp", "a_hat", "p_hat", "sR", "logCR", "logCL"]
N_IN = len(CH)
S_G, S_R, S_C, S_A = 0.2, 0.2, 3.0, 0.05


class ResBlock(nn.Module):
    def __init__(self, ch: int, norm: bool = True):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.n1 = nn.GroupNorm(8, ch) if norm else nn.Identity()
        self.n2 = nn.GroupNorm(8, ch) if norm else nn.Identity()

    def forward(self, x):
        y = F.silu(self.n1(self.c1(x)))
        return F.silu(x + self.n2(self.c2(y)))


class ConvGRUCell(nn.Module):
    def __init__(self, cin: int, hid: int):
        super().__init__()
        self.gates = nn.Conv2d(cin + hid, 2 * hid, 3, padding=1)
        self.cand = nn.Conv2d(cin + hid, hid, 3, padding=1)
        self.hid = hid

    def forward(self, x, h):
        z, r = torch.sigmoid(self.gates(torch.cat([x, h], 1))).chunk(2, 1)
        n = torch.tanh(self.cand(torch.cat([x, r * h], 1)))
        return (1 - z) * h + z * n


class FocalAlign(nn.Module):
    """Fixed model-based linear layers tying focal-plane pixels (k) to pupil maps (x)."""

    def __init__(self, optics: Optics, rel_reg: float = 0.05):
        super().__init__()
        o, cfg = optics, optics.cfg
        na = self.na = cfg.n_act
        with torch.no_grad():
            eye = torch.eye(na * na, device=o.device).reshape(-1, na, na)
            nrm = math.sqrt(o.I_peak)
            G = torch.cat([o.coronagraph(o.P * (1j * o.dm_phase(c))).flatten(1) for c in eye.split(128)], 0)
            G = (G / nrm).T * o.act_mask.flatten()[None, :]                            # (npix, na^2)
            up = lambda a: a.repeat_interleave(o.sub, -1).repeat_interleave(o.sub, -2)
            Ga = torch.cat([o.coronagraph((o.P * up(c)).to(CDTYPE)).flatten(1) for c in eye.split(128)], 0)
            Ga = (Ga / nrm).T * o.sub_valid.flatten()[None, :]
            idx = o.m_full.flatten().nonzero()[:, 0]
            J = torch.cat([Ga[idx], G[idx]], 1)                                        # (n, 2 na^2): [amp | phase]
            A = torch.cat([J.real, J.imag], 0).double()
            U, S, Vh = torch.linalg.svd(A, full_matrices=False)
            Sinv = S / (S ** 2 + (rel_reg * S.max()) ** 2)
            Minv = (Vh.T * Sinv[None, :]) @ U.T
            n = idx.numel()
            M = torch.complex(Minv[:, :n], -Minv[:, n:]).to(CDTYPE)                    # Re(M E) = Minv [Re E; Im E]
            # amplitude map -> command cancelling its field on the right half-plane
            ir = o.m_right.flatten().nonzero()[:, 0]
            Gr = G[ir]
            Ar = torch.cat([Gr.real, Gr.imag], 0).double()
            U2, S2, Vh2 = torch.linalg.svd(Ar, full_matrices=False)
            S2i = S2 / (S2 ** 2 + (rel_reg * S2.max()) ** 2)
            Mr = (Vh2.T * S2i[None, :]) @ U2.T
            AR = Mr @ torch.cat([Ga[ir].real, Ga[ir].imag], 0).double()
        self.register_buffer("idx", idx)
        self.register_buffer("Gk", G[idx].contiguous())
        self.register_buffer("J", J.contiguous())
        self.register_buffer("M", M.contiguous())
        # real-valued stacked copies of J and M (same linear maps, two real mat-vecs instead of three complex ones)
        self.register_buffer("Jri", torch.cat([J.real, J.imag], 0).float().contiguous(), persistent=False)
        self.register_buffer("Mri", Minv.float().contiguous(), persistent=False)
        self.register_buffer("AR", AR.float().contiguous())
        self.register_buffer("right", o.m_right.flatten()[idx].float())
        self.register_buffer("left", o.m_left.flatten()[idx].float())
        self.register_buffer("illum", o.sub_illum.clamp_min(0.25))
        self.register_buffer("valid", o.sub_valid.clone())
        f = torch.fft.fftfreq(na, d=1.0, device=o.device)
        self.register_buffer("fx", f[None, None, :].clone())
        self.register_buffer("fy", f[None, :, None].clone())

    def field(self, s):                      # s (B,2,na,na) -> predicted unseen focal field (B,n)
        return s.flatten(1).to(CDTYPE) @ self.J.T

    def innovation(self, Cn, r, s, eps, halo=None):
        """Camera innovation back-projected to (amplitude, phase) maps; also log mean contrast R/L.

        halo: relative profile of the incoherent light the estimator cannot model (M5c: first-stage residual)."""
        C = Cn.flatten(1)[:, self.idx]
        n = self.idx.numel()
        # predicted field E = G r + Ga a_hat + G p_hat = J [a_hat ; p_hat + r]   (real / imaginary parts stacked)
        Eri = torch.cat([s[:, 0].flatten(1), (s[:, 1] + r).flatten(1)], 1) @ self.Jri.T
        I = Eri[:, :n] ** 2 + Eri[:, n:] ** 2
        cr = ((C * self.right).sum(1) / self.right.sum()).clamp_min(1e-9)
        # halo (M5c): relative profile times the measured mean of the dark half, which is where the incoherent light shows
        g = (C - I if halo is None else C - I - halo * cr[:, None]) / (2.0 * I + eps)
        v = ((Eri * torch.cat([g, g], 1)) @ self.Mri.T).reshape(-1, 2, self.na, self.na)      # Re(M dU)
        lr = torch.log10(cr) + 5.0
        ll = torch.log10(((C * self.left).sum(1) / self.left.sum()).clamp_min(1e-9)) + 5.0
        return v, lr, ll

    def amp_meas(self, isub):
        return 0.5 * (isub / self.illum - 1.0) * self.valid

    def shift(self, a, u):
        """Sub-pixel translation of a map (B,na,na) by u (B,2) [actuator pitches] (frozen flow)."""
        ph = -2.0 * math.pi * (self.fx * u[:, 0].reshape(-1, 1, 1) + self.fy * u[:, 1].reshape(-1, 1, 1))
        return torch.fft.ifft2(torch.fft.fft2(a) * torch.polar(torch.ones_like(ph), ph)).real

    def right_cmd(self, a, p):               # command that cancels (a, p) on the right half-plane
        return p + (a.flatten(1) @ self.AR.T).reshape(-1, self.na, self.na)


class Controller2D(nn.Module):
    def __init__(self, optics: Optics, variant: str = "M5b", hid: int = 64, c_max: float = 30.0,
                 R: torch.Tensor | None = None):
        super().__init__()
        self.variant, self.flags = variant, VARIANTS[variant]
        self.c_max, self.delay = c_max, optics.cfg.delay
        self.register_buffer("act_mask", optics.act_mask.clone())
        self.register_buffer("R", R.clone())
        self.align = FocalAlign(optics)
        # spatial encoder: C_in -> 32 -> 64 (3x3 conv + GroupNorm + SiLU, residual)
        self.enc = nn.Sequential(
            nn.Conv2d(N_IN, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.SiLU(), ResBlock(32),
            nn.Conv2d(32, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.SiLU(), ResBlock(64), ResBlock(64))
        self.gru = ConvGRUCell(64 + N_IN, hid)
        # control head: 64 -> 32 -> (dc, d a_hat, d p_hat); no normalisation so amplitudes are preserved
        self.head = nn.Sequential(nn.Conv2d(hid + N_IN, 32, 3, padding=1), nn.SiLU(), ResBlock(32, norm=False),
                                  nn.Conv2d(32, 3, 3, padding=1))
        self.lin = nn.Conv2d(N_IN, 1, 5, padding=2, bias=False)         # linear skip (classical-like)
        self.wind = nn.Conv2d(hid, 2, 1)                                # jet-stream velocity read-out
        self.mu = nn.Parameter(torch.tensor([0.5, 0.5]))                # innovation gains (amp, phase)
        self.log_eps = nn.Parameter(torch.tensor(math.log(4e-6)))
        self.hid = hid
        self.wfs = self.flags.get("wfs", True)
        with torch.no_grad():
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)
            nn.init.zeros_(self.wind.weight)
            nn.init.zeros_(self.wind.bias)
            nn.init.zeros_(self.lin.weight)
            if self.wfs:
                self.lin.weight[0, CH.index("r"), 2, 2] = 0.5           # start as an integrator, gain 0.5
            else:                                                       # M5c: start by following its own estimate
                self.lin.weight[0, CH.index("sR"), 2, 2] = 1.0
                self.lin.weight[0, CH.index("c_last"), 2, 2] = -S_C / S_R
        if not self.wfs:
            # M5c has no WFS: the only known reference field is that of its own command, so it starts from a small
            # learned non-zero estimate (otherwise intensity alone carries no sign information), and the first-stage
            # residual it cannot see enters the innovation as an incoherent halo scaled by the measured dark-half mean.
            na = optics.cfg.n_act
            self.s0 = nn.Parameter(torch.cat([0.03 * torch.randn(1, 1, na, na), torch.zeros(1, 1, na, na)], 1))
            self.log_halo = nn.Parameter(torch.zeros(self.align.idx.numel()))
            with torch.no_grad():
                self.mu.copy_(torch.tensor([0.02, 0.0]))   # without a known reference a large gain runs away; start small

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def init_state(self, B: int, c0: torch.Tensor):
        z = torch.zeros_like(c0)
        s = torch.zeros(B, 2, *c0.shape[1:], device=c0.device)
        if not self.wfs:
            s = s + self.s0 * self.act_mask
        return {"h": torch.zeros(B, self.hid, *c0.shape[1:], device=c0.device), "c_app_prev": c0.clone(),
                "r_prev": z, "s": s}

    def act(self, m: dict, c_app, c_last, st):
        """One control step. m: output of loop.measure(). Returns (command, state, aux dict)."""
        fl, al = self.flags, self.align
        na = self.act_mask.shape[0]
        if self.wfs:
            gx, gy = m["gx"], m["gy"]
            r = (torch.cat([gx.flatten(1), gy.flatten(1)], 1) @ self.R.T).reshape(-1, na, na)
            ref, halo = r, None
        else:                                                         # M5c: no pupil-WFS input at all
            gx = gy = r = torch.zeros_like(c_app)
            ref, halo = -c_app, torch.exp(self.log_halo)              # known field = that of its own applied command
        z = torch.zeros_like(r)
        s = st["s"]                                                   # prior for this frame
        u = torch.tanh((self.wind(st["h"]) * self.act_mask).sum((-2, -1)) / self.act_mask.sum())   # pitches / frame
        lr = ll = z[:, 0, 0]
        if fl["fp"]:
            v, lr, ll = al.innovation(m["Cn"], ref, s, torch.exp(self.log_eps), halo)
        elif fl["inten"]:
            v = torch.stack([al.amp_meas(m["isub"]) - s[:, 0], z], 1)
        else:
            v = torch.zeros_like(s)
        s_post = s + self.mu.reshape(1, 2, 1, 1) * v
        sR = al.right_cmd(al.shift(s_post[:, 0], u * self.delay), s_post[:, 1])    # target offset at t + delay
        one = torch.ones_like(r)
        x = torch.stack([gx / S_G, gy / S_G, r / S_R, (c_app - st["c_app_prev"]) / S_R,
                         (c_last - c_app) / S_R, c_last / S_C, st["r_prev"] / S_R, v[:, 0] / S_A, v[:, 1] / S_R,
                         s_post[:, 0] / S_A, s_post[:, 1] / S_R, sR / S_R,
                         lr.reshape(-1, 1, 1) * one, ll.reshape(-1, 1, 1) * one], 1).clamp(-20.0, 20.0)
        h = self.gru(torch.cat([self.enc(x), x], 1), st["h"])
        out = self.head(torch.cat([h, x], 1))
        dc = (out[:, 0] + self.lin(x)[:, 0]) * S_R * self.act_mask
        c_new = torch.clamp(c_last + dc, -self.c_max, self.c_max)
        if fl["fp"] or fl["inten"]:
            s_next = torch.stack([al.shift(s_post[:, 0] + out[:, 1] * S_A, u), s_post[:, 1] + out[:, 2] * S_R], 1)
        else:
            s_next = s
        return c_new, {"h": h, "c_app_prev": c_app, "r_prev": r, "s": s_next}, {"dc": dc, "s_post": s_post, "s_next": s_next, "u": u}


class TwoStage(nn.Module):
    """M5c: frozen WFS-driven first stage (M3) + focal-plane-only second stage.

    Commands are stacked (B, 2, na, na): [:, 0] first stage, [:, 1] second stage.  The WFS sees the beam before
    the second-stage correction (on a single DM: WFS reference slopes offset by the known second-stage command),
    so the first stage does not fight the half-plane offset.  Both stages have the same 2-frame delay.
    """

    def __init__(self, stage1: Controller2D, stage2: Controller2D):
        super().__init__()
        self.s1, self.s2 = stage1.eval().requires_grad_(False), stage2
        self.variant, self.flags, self.align = stage2.variant, stage2.flags, stage2.align

    def n_params(self) -> int:
        return self.s2.n_params()

    @staticmethod
    def _two(c):
        return c if c.dim() == 4 else torch.stack([c, torch.zeros_like(c)], 1)

    def init_state(self, B: int, c0: torch.Tensor):
        c0 = self._two(c0)
        return {"st1": self.s1.init_state(B, c0[:, 0]), "st2": self.s2.init_state(B, c0[:, 1])}

    def act(self, m: dict, c_app, c_last, st):
        c_app, c_last = self._two(c_app), self._two(c_last)
        with torch.no_grad():
            c1, st1, _ = self.s1.act(m, c_app[:, 0], c_last[:, 0], st["st1"])
        c2, st2, ax = self.s2.act(m, c_app[:, 1], c_last[:, 1], st["st2"])
        return torch.stack([c1, c2], 1), {"st1": st1, "st2": st2}, ax


class NeuralController(Controller):
    """Adapter so a trained Controller2D runs inside loop.rollout()."""

    def __init__(self, model: Controller2D):
        self.model = model
        self.st = None

    def reset(self, B, device, c0=None):
        self.st = self.model.init_state(B, c0)

    @torch.no_grad()
    def step(self, obs):
        c_new, self.st, _ = self.model.act(obs, obs["c_app"], obs["c_last"], self.st)
        return c_new
