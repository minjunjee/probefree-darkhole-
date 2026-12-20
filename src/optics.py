"""Differentiable optical simulator (pure PyTorch, float32 / complex64 only).

Chain:  2-layer atmosphere (ground phase + high-altitude Fresnel scintillation)
        -> single DM (32x32 Gaussian influence functions)
        -> [pupil SH-WFS]  and  [NCPA -> charge-4 vortex -> Lyot stop -> science camera]

Conventions
-----------
* Pupil grid: n_pupil x n_pupil samples across the diameter D, centred *between* pixels.
* All phases are stored in radians at the reference wavelength lam0 (OPD = phase * lam0 / 2pi).
* DM sign: E_after = E_in * exp(-i * phi_dm), so phi_dm = phi_atm flattens the wavefront.
* Focal-plane coordinates are in units of lam0/D; detector sampling = pix_per_ld pixels per lam0/D.
* Never use half precision anywhere in this file (dark-hole nulls need float32 / complex64).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F

RDTYPE = torch.float32
CDTYPE = torch.complex64


@dataclass
class SimConfig:
    # telescope / grids
    D: float = 8.0                # aperture diameter [m]
    lam0: float = 0.85e-6         # reference wavelength [m]
    n_pupil: int = 128
    n_grid: int = 256             # padded FFT grid of the vortex stage (2 px per lam/D)
    n_det: int = 64               # science detector pixels per side
    pix_per_ld: float = 2.0       # detector pixels per lam0/D  -> field of view +-16 lam/D
    # deformable mirror / WFS
    n_act: int = 32
    coupling: float = 0.15
    n_sub: int = 32
    wfs_spatial_filter: bool = True   # anti-aliasing field stop of width n_sub * lam/D (SFWFS)
    # coronagraph
    charge: int = 4
    lyot_frac: float = 0.90
    # loop
    dt: float = 1.0e-3
    delay: int = 2
    # atmosphere
    r0_500: float = 0.15          # Fried parameter at 500 nm [m]
    L0: float = 25.0
    frac_high: float = 0.35       # fraction of Cn2 in the jet-stream layer
    h2: float = 12000.0           # jet-stream altitude [m]
    v1: tuple = (5.0, 10.0)       # ground wind speed range [m/s]
    v2: tuple = (20.0, 35.0)      # jet-stream wind speed range [m/s]
    alpha1: float = 0.990         # AR(1) boiling coefficient per frame, ground layer
    alpha2: float = 0.999         # AR(1) boiling coefficient per frame, jet-stream layer
    # Measured boiling law (overrides alpha1 / alpha2 when set): the correlation of a layer with its own shifted past
    # decays at  r = boil_rate[0] + boil_rate[1] * |v|  per second  ->  alpha = exp(-r dt) for each episode's wind speed.
    # Guesalaga et al. 2014 (arXiv:1402.6934; Gemini South GeMS, 74 layers): r = 0.365 /s + 0.157 /m * |v|.
    boil_rate: tuple | None = None
    # Shape of the decay at short time lags. 1: AR(1), correlation exp(-r t), which starts with a kink (a fixed fraction of
    # the pattern is replaced by fresh, unpredictable turbulence every frame). 2: critically damped AR(2), correlation
    # (1 + t/t0) exp(-t/t0) with t0 chosen so that the correlation after boil_match seconds equals that of the AR(1):
    # same decay where it was measured (>= 0.1 s), but a smooth, quadratic start, so almost nothing is new within 2 ms.
    boil_order: int = 1
    boil_match: float = 0.1
    n_screen: int = 512
    # photons / detector noise
    n_phot: float = 1.0e7         # star photons per frame entering the science channel
    wfs_phot_ratio: float = 1.0   # WFS photons per frame = ratio * n_phot
    ron_fp: float = 0.3           # science camera read noise [e- rms / pixel / frame]
    ron_wfs: float = 0.3          # WFS read noise [e- rms / pixel / frame]
    photon_noise: bool = True
    # non-common-path aberration (science path only), nm RMS
    ncpa_nm: float = 0.0
    # dark-hole geometry [lam/D]
    dh_rin: float = 3.0
    dh_rout: float = 12.0
    dh_xmin: float = 2.0

    def with_(self, **kw) -> "SimConfig":
        return replace(self, **kw)

    @property
    def dx(self) -> float:
        return self.D / self.n_pupil

    def r0(self, lam: float | None = None) -> float:
        lam = self.lam0 if lam is None else lam
        return self.r0_500 * (lam / 0.5e-6) ** 1.2


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
class CenteredFFT:
    """Unitary 2-D DFT with both planes centred between pixels (no fftshift needed).

    F[m] = sum_j E[j] exp(-2 pi i (j-c)(m-c)/n),  c = n/2 - 1/2
    """

    def __init__(self, n: int, device):
        c = n / 2 - 0.5
        j = torch.arange(n, dtype=torch.float64, device=device)
        ramp = torch.exp(2j * math.pi * c * j / n)
        pre = ramp[:, None] * ramp[None, :]
        const = torch.exp(torch.tensor(-4j * math.pi * (c * c / n % 1.0), dtype=torch.complex128, device=device))
        self.pre = pre.to(CDTYPE)
        self.post = (pre * const).to(CDTYPE)
        self.pre_c = self.pre.conj().resolve_conj()
        self.post_c = self.post.conj().resolve_conj()

    def fwd(self, x: torch.Tensor) -> torch.Tensor:
        return torch.fft.fft2(x * self.pre, norm="ortho") * self.post

    def inv(self, X: torch.Tensor) -> torch.Tensor:
        return torch.fft.ifft2(X * self.post_c, norm="ortho") * self.pre_c


def soft_disk(n: int, radius_pix: float, device, ss: int = 8) -> torch.Tensor:
    """Anti-aliased (area-weighted) disk of given radius [pixels], centred between pixels."""
    m = n * ss
    c = (torch.arange(m, dtype=torch.float64, device=device) + 0.5) / ss - n / 2
    r2 = c[:, None] ** 2 + c[None, :] ** 2
    hi = (r2 <= radius_pix ** 2).to(torch.float64)
    return hi.reshape(n, ss, n, ss).mean(dim=(1, 3)).to(RDTYPE)


class Optics:
    """Telescope + DM + SH-WFS + vortex coronagraph + detector, all differentiable."""

    def __init__(self, cfg: SimConfig, device="cuda"):
        self.cfg = cfg
        self.device = torch.device(device)
        dev = self.device
        n = cfg.n_pupil

        # ---- pupil & Lyot stop ----
        self.P = soft_disk(n, n / 2, dev)                       # entrance pupil amplitude
        self.Pbin = self.P > 0.5
        self.P2sum = (self.P ** 2).sum()
        self.L = soft_disk(n, cfg.lyot_frac * n / 2, dev)       # Lyot stop
        xs = (torch.arange(n, dtype=torch.float64, device=dev) - (n - 1) / 2) / n   # units of D
        self.xD = xs.to(RDTYPE)
        self.X, self.Y = torch.meshgrid(self.xD, self.xD, indexing="xy")   # X varies along columns

        # ---- vortex focal-plane mask on the padded grid (area-averaged) ----
        N = cfg.n_grid
        self.cft = CenteredFFT(N, dev)
        ss = 8
        c = (torch.arange(N * ss, dtype=torch.float64, device=dev) + 0.5) / ss - N / 2
        th = torch.atan2(c[:, None], c[None, :])
        vm = torch.exp(1j * cfg.charge * th).reshape(N, ss, N, ss).mean(dim=(1, 3))
        self.vortex = vm.to(CDTYPE)
        self.pad = (N - n) // 2

        # ---- science detector MFT (Lyot plane -> focal plane, arbitrary wavelength) ----
        nd = cfg.n_det
        u = (torch.arange(nd, dtype=torch.float64, device=dev) - (nd - 1) / 2) / cfg.pix_per_ld   # lam0/D
        self.u = u.to(RDTYPE)
        self._u64, self._x64 = u, xs
        self.A0 = self._mft_matrix(1.0)
        self.U, self.V = torch.meshgrid(self.u, self.u, indexing="xy")      # U = x (columns)
        self.R = torch.sqrt(self.U ** 2 + self.V ** 2)
        # unocculted (vortex off, Lyot on) on-axis peak intensity and photon scaling
        self.amp_peak0 = self._mft_norm(1.0) ** 2 * (self.L * self.P).sum()
        self.I_peak = (self.amp_peak0 ** 2).item()
        self.peak_frac = self.I_peak / self.P2sum.item()   # photons in peak pixel / total photons

        # ---- dark-hole masks ----
        ann = (self.R >= cfg.dh_rin) & (self.R <= cfg.dh_rout)
        self.m_full = ann
        self.m_right = ann & (self.U >= cfg.dh_xmin)
        self.m_left = ann & (self.U <= -cfg.dh_xmin)

        # ---- DM influence functions (transposed conv kernel) ----
        self.pitch = n // cfg.n_act
        K = 6 * self.pitch
        k = torch.arange(K, dtype=torch.float64, device=dev) - (K - 1) / 2
        g1 = torch.exp(math.log(cfg.coupling) * (k / self.pitch) ** 2)
        self.dm_kernel = (g1[:, None] * g1[None, :]).to(RDTYPE)[None, None]
        self.dm_pad = (K - self.pitch) // 2
        na = cfg.n_act
        a = (torch.arange(na, dtype=torch.float64, device=dev) - (na - 1) / 2) / na      # units of D
        ra = torch.sqrt(a[:, None] ** 2 + a[None, :] ** 2)
        self.act_mask = (ra <= 0.5 + 1.0 / na).to(RDTYPE)       # active actuators (1 pitch margin)

        # ---- SH-WFS geometry ----
        self.sub = n // cfg.n_sub
        illum = F.avg_pool2d(self.P[None, None] ** 2, self.sub)[0, 0]
        self.sub_illum = illum
        self.sub_valid = (illum >= 0.5).to(RDTYPE)
        self.n_valid = int(self.sub_valid.sum().item())
        # anti-aliasing spatial filter (square field stop, half-width n_sub/2 lam/D, soft edge)
        kf = (torch.arange(N, dtype=torch.float64, device=dev) - (N - 1) / 2) * (n / N)   # lam/D
        edge = torch.clamp((cfg.n_sub / 2 - kf.abs()) / 1.0 + 0.5, 0.0, 1.0)
        self.sf_mask = (edge[:, None] * edge[None, :]).to(RDTYPE)

    # ------------------------------------------------------------------
    def _mft_norm(self, lam_ratio: float) -> float:
        cfg = self.cfg
        return math.sqrt((1.0 / cfg.pix_per_ld) * (1.0 / cfg.n_pupil) / lam_ratio)

    def _mft_matrix(self, lam_ratio: float) -> torch.Tensor:
        """A[m, j] = exp(-2 pi i u_m x_j / lam_ratio) * norm, lam_ratio = lam / lam0."""
        ph = -2.0 * math.pi * self._u64[:, None] * self._x64[None, :] / lam_ratio
        A = torch.exp(1j * ph) * self._mft_norm(lam_ratio)
        return A.to(CDTYPE)

    # ------------------------------------------------------------------
    def dm_phase(self, cmd: torch.Tensor) -> torch.Tensor:
        """cmd (..., n_act, n_act) [rad @ lam0] -> DM phase (..., n_pupil, n_pupil)."""
        shp = cmd.shape[:-2]
        c = (cmd * self.act_mask).reshape(-1, 1, self.cfg.n_act, self.cfg.n_act)
        ph = F.conv_transpose2d(c, self.dm_kernel, stride=self.pitch, padding=self.dm_pad)
        return ph.reshape(*shp, self.cfg.n_pupil, self.cfg.n_pupil)

    # ------------------------------------------------------------------
    def lyot_field(self, E: torch.Tensor, n_grid: int | None = None, calibrate: bool = True) -> torch.Tensor:
        """Entrance-pupil field (incl. pupil amplitude) -> field just after the Lyot stop.

        calibrate=True removes the flat-pupil component before the numerical vortex. An ideal
        charge-4 vortex nulls that component exactly inside the geometric pupil, whereas the
        coarsely sampled FFT vortex leaks; this is the standard linear null calibration.
        """
        if calibrate:
            c = (E * self.P).sum(dim=(-2, -1), keepdim=True) / self.P2sum
            E = E - c * self.P
        if n_grid is None or n_grid == self.cfg.n_grid:
            cft, vortex, pad = self.cft, self.vortex, self.pad
        else:                                   # high-resolution reference (tests only)
            cft, vortex, pad = self._hires(n_grid)
        Ep = F.pad(E, (pad, pad, pad, pad))
        Lf = cft.inv(cft.fwd(Ep) * vortex)
        n = self.cfg.n_pupil
        return Lf[..., pad:pad + n, pad:pad + n] * self.L

    def _hires(self, N: int):
        if not hasattr(self, "_hr") or self._hr[0] != N:
            dev, ss = self.device, 4
            c = (torch.arange(N * ss, dtype=torch.float64, device=dev) + 0.5) / ss - N / 2
            th = torch.atan2(c[:, None], c[None, :])
            vm = torch.exp(1j * self.cfg.charge * th).reshape(N, ss, N, ss).mean(dim=(1, 3)).to(CDTYPE)
            self._hr = (N, CenteredFFT(N, dev), vm, (N - self.cfg.n_pupil) // 2)
        return self._hr[1], self._hr[2], self._hr[3]

    def to_detector(self, Lf: torch.Tensor, lam_ratio: float = 1.0) -> torch.Tensor:
        A = self.A0 if lam_ratio == 1.0 else self._mft_matrix(lam_ratio)
        return A @ Lf @ A.transpose(0, 1)

    def coronagraph(self, E: torch.Tensor, lam_ratio: float = 1.0, **kw) -> torch.Tensor:
        """Entrance-pupil field -> complex field on the science detector."""
        return self.to_detector(self.lyot_field(E, **kw), lam_ratio)

    def contrast(self, E: torch.Tensor, **kw) -> torch.Tensor:
        """Raw contrast image C = I_coro / I_peak (monochromatic, lam0)."""
        Ed = self.coronagraph(E, **kw)
        return (Ed.real ** 2 + Ed.imag ** 2) / self.I_peak

    def direct_psf(self, E: torch.Tensor, lam_ratio: float = 1.0) -> torch.Tensor:
        """Unocculted PSF (vortex removed, Lyot stop in), normalised like contrast()."""
        Ed = self.to_detector(E * self.L, lam_ratio)
        return (Ed.real ** 2 + Ed.imag ** 2) / self.I_peak

    def dh_means(self, C: torch.Tensor):
        """Mean contrast over (full, right, left) dark-hole masks; C (..., n_det, n_det)."""
        f = (C * self.m_full).sum((-2, -1)) / self.m_full.sum()
        r = (C * self.m_right).sum((-2, -1)) / self.m_right.sum()
        l = (C * self.m_left).sum((-2, -1)) / self.m_left.sum()
        return f, r, l

    # ------------------------------------------------------------------
    def tilt(self, ux: float, uy: float = 0.0) -> torch.Tensor:
        """Pupil phase factor of an off-axis point source at (ux, uy) [lam0/D]."""
        return torch.exp(1j * 2.0 * math.pi * (ux * self.X + uy * self.Y)).to(CDTYPE)

    # ------------------------------------------------------------------
    def wfs(self, E: torch.Tensor, n_wfs=None, gen: torch.Generator | None = None):
        """Shack-Hartmann model. E: residual pupil field (B, n, n) complex.

        Slopes use the complex inner product of neighbouring samples inside each subaperture
        (2pi-wrap safe). Returns gx, gy [rad of phase difference across one subaperture] and the
        (noisy) normalised subaperture intensity. n_wfs = photons per frame over the whole pupil
        (None -> noiseless).
        """
        s = self.sub
        if self.cfg.wfs_spatial_filter:
            pad = self.pad
            Ef = self.cft.inv(self.cft.fwd(F.pad(E, (pad, pad, pad, pad))) * self.sf_mask)
            E = Ef[..., pad:pad + self.cfg.n_pupil, pad:pad + self.cfg.n_pupil]
        px = E[..., :, 1:] * E[..., :, :-1].conj()            # x-neighbours
        py = E[..., 1:, :] * E[..., :-1, :].conj()            # y-neighbours
        B = E.shape[:-2]
        n, ns = self.cfg.n_pupil, self.cfg.n_sub
        px = F.pad(torch.view_as_real(px), (0, 0, 0, 1)).reshape(*B, ns, s, ns, s, 2)
        py = F.pad(torch.view_as_real(py), (0, 0, 0, 0, 0, 1)).reshape(*B, ns, s, ns, s, 2)
        # mean gradient over the full subaperture: inner pairs + half of each boundary-straddling
        # pair, so neighbouring subapertures share their edges (as in a real lenslet array)
        sx = px[..., :, :, :, : s - 1, :].sum(dim=(-4, -2))
        bx = px[..., :, :, :, s - 1, :].sum(dim=-3)             # (..., ns, ns, 2) pair between sub k, k+1
        sx = sx + 0.5 * bx + 0.5 * F.pad(bx, (0, 0, 1, 0))[..., :, :ns, :]
        sy = py[..., :, : s - 1, :, :, :].sum(dim=(-4, -2))
        by = py[..., :, s - 1, :, :, :].sum(dim=-2)
        sy = sy + 0.5 * by + 0.5 * F.pad(by, (0, 0, 0, 0, 1, 0))[..., :ns, :, :]
        gx = torch.atan2(sx[..., 1], sx[..., 0] + 1e-20) * s
        gy = torch.atan2(sy[..., 1], sy[..., 0] + 1e-20) * s
        inten = (E.real ** 2 + E.imag ** 2).reshape(*B, ns, s, ns, s).sum(dim=(-3, -1)) / (s * s)
        isub = inten                                            # mean intensity per subaperture
        if n_wfs is not None and self.cfg.photon_noise:
            n_wfs = torch.as_tensor(n_wfs, dtype=RDTYPE, device=E.device).reshape(-1, 1, 1)
            nph = n_wfs * isub * (s * s) / self.P2sum           # photons per subaperture per frame
            nph_c = nph.clamp_min(1e-3)
            ron = self.cfg.ron_wfs
            var = (math.pi ** 2 / 2.0) / nph_c + (math.pi ** 2 / 3.0) * (4.0 * ron / nph_c) ** 2
            sig = torch.sqrt(var).clamp_max(math.pi)
            gx = gx + sig * torch.randn(gx.shape, device=E.device, dtype=RDTYPE, generator=gen)
            gy = gy + sig * torch.randn(gy.shape, device=E.device, dtype=RDTYPE, generator=gen)
            noisy = torch.poisson(nph.detach().clamp_min(0.0), generator=gen)
            noisy = noisy + 2.0 * ron * torch.randn(nph.shape, device=E.device, dtype=RDTYPE, generator=gen)
            nph_noisy = nph + (noisy - nph).detach()            # straight-through estimator
            isub = nph_noisy * self.P2sum / (n_wfs * s * s)
        v = self.sub_valid
        return gx * v, gy * v, isub * v

    # ------------------------------------------------------------------
    def detect(self, C: torch.Tensor, n_phot=None, gen: torch.Generator | None = None) -> torch.Tensor:
        """Photon + read noise on a contrast image; returns the noisy contrast estimate."""
        if n_phot is None or not self.cfg.photon_noise:
            return C
        n_phot = torch.as_tensor(n_phot, dtype=RDTYPE, device=C.device).reshape(-1, 1, 1)
        gain = n_phot * self.peak_frac                           # photons per unit contrast per pixel
        mean = C * gain
        counts = torch.poisson(mean.detach().clamp_min(0.0), generator=gen)
        counts = counts + self.cfg.ron_fp * torch.randn(C.shape, device=C.device, dtype=RDTYPE, generator=gen)
        counts = mean + (counts - mean).detach()                 # straight-through estimator
        return counts / gain

    # ------------------------------------------------------------------
    def make_ncpa(self, B: int, rms_nm, gen: torch.Generator | None = None, slope: float = 2.5) -> torch.Tensor:
        """Static NCPA phase maps [rad @ lam0], PSD ~ f^-slope for f >= 1 cycle/pupil."""
        n, dev = self.cfg.n_pupil, self.device
        f = torch.fft.fftfreq(n, d=1.0 / n, device=dev)
        fr = torch.sqrt(f[:, None] ** 2 + f[None, :] ** 2)
        amp = torch.where(fr >= 1.0, fr.clamp_min(1.0) ** (-slope / 2.0), torch.zeros_like(fr))
        z = torch.randn(B, n, n, dtype=RDTYPE, device=dev, generator=gen) + 1j * torch.randn(
            B, n, n, dtype=RDTYPE, device=dev, generator=gen)
        ph = torch.fft.ifft2(z * amp).real
        w = self.P / self.P.sum()
        ph = ph - (ph * w).sum((-2, -1), keepdim=True)
        rms = torch.sqrt((ph ** 2 * w).sum((-2, -1), keepdim=True))
        rms_nm = torch.as_tensor(rms_nm, dtype=RDTYPE, device=dev).reshape(-1, 1, 1).expand(B, 1, 1)
        return ph / rms * (2.0 * math.pi * rms_nm * 1e-9 / self.cfg.lam0)

    # ------------------------------------------------------------------
    def phase_stats(self, phi_res: torch.Tensor):
        """Piston-removed pupil phase RMS [rad] of a residual phase map."""
        w = self.P / self.P.sum()
        m = (phi_res * w).sum((-2, -1), keepdim=True)
        return torch.sqrt((((phi_res - m) ** 2) * w).sum((-2, -1)))

    def strehl(self, E: torch.Tensor) -> torch.Tensor:
        """Coherent-energy Strehl of a pupil field (incl. pupil amplitude)."""
        num = (E * self.P).sum((-2, -1)).abs() ** 2
        den = self.P2sum * (E.real ** 2 + E.imag ** 2).sum((-2, -1))
        return num / den


# --------------------------------------------------------------------------------------
# two-layer atmosphere with frozen flow + AR(1) boiling and Fresnel scintillation
# --------------------------------------------------------------------------------------
class Atmosphere:
    """Batch of independent two-layer atmospheres.

    Each layer is a periodic n_screen^2 Von Karman screen kept in Fourier space:
        C_{t+1} = alpha * C_t * exp(-2 pi i f.v dt) + sqrt(1 - alpha^2) * fresh
    (sub-pixel frozen-flow translation + AR(1) boiling). The ground layer (h=0) adds pure phase;
    the jet-stream layer is Fresnel-propagated over h2, which produces scintillation.
    With cfg.boil_order = 2 the boiling is a critically damped AR(2) in the frame moving with the wind (two states per layer):
        C_{t+1} = 2 rho S C_t - rho^2 S^2 C_{t-1} + sigma * fresh,   S = exp(-2 pi i f.v dt)
    whose correlation (1 + t/t0) exp(-t/t0) is flat at zero lag: almost nothing is new within a few frames.
    """

    def __init__(self, cfg: SimConfig, B: int, seed: int, device="cuda", h2=None, wind_dirs=None,
                 wind_speeds=None):
        self.cfg, self.B = cfg, B
        dev = self.device = torch.device(device)
        self.gen = torch.Generator(device=dev)
        self.gen.manual_seed(int(seed))
        Ns, dx = cfg.n_screen, cfg.dx
        f = torch.fft.fftfreq(Ns, d=dx, device=dev).to(torch.float64)
        self.fx, self.fy = f[None, :].to(RDTYPE), f[:, None].to(RDTYPE)
        f2 = (f[None, :] ** 2 + f[:, None] ** 2)
        self.f2 = f2.to(RDTYPE)
        df = 1.0 / (Ns * dx)
        r0 = cfg.r0()
        psd = 0.023 * r0 ** (-5.0 / 3.0) * (f2 + 1.0 / cfg.L0 ** 2) ** (-11.0 / 6.0)
        psd[0, 0] = 0.0
        base = torch.sqrt(psd) * df * Ns * Ns                 # ifft2 divides by Ns^2
        self.amp = [(base * math.sqrt(1.0 - cfg.frac_high)).to(RDTYPE),
                    (base * math.sqrt(cfg.frac_high)).to(RDTYPE)]
        self.alpha = [cfg.alpha1, cfg.alpha2]
        # winds (per episode)
        u = lambda: torch.rand(B, device=dev, generator=self.gen)
        sp1 = cfg.v1[0] + (cfg.v1[1] - cfg.v1[0]) * u()
        sp2 = cfg.v2[0] + (cfg.v2[1] - cfg.v2[0]) * u()
        d1, d2 = 2 * math.pi * u(), 2 * math.pi * u()
        if wind_speeds is not None:
            sp1 = torch.full_like(sp1, wind_speeds[0]) if wind_speeds[0] is not None else sp1
            sp2 = torch.full_like(sp2, wind_speeds[1]) if wind_speeds[1] is not None else sp2
        if wind_dirs is not None:
            d1 = torch.full_like(d1, wind_dirs[0]) if wind_dirs[0] is not None else d1
            d2 = torch.full_like(d2, wind_dirs[1]) if wind_dirs[1] is not None else d2
        self.speed, self.dir = [sp1, sp2], [d1, d2]
        self._set_alpha()
        h2 = cfg.h2 if h2 is None else h2
        self.h2 = torch.as_tensor(h2, dtype=RDTYPE, device=dev).reshape(-1).expand(B).clone()
        self.state = [self._fresh(0), self._fresh(1)]
        self._set_ar2(init=True)
        self.o = (Ns - cfg.n_pupil) // 2
        self.t = 0

    # ---- internals ----
    def _fresh(self, k: int) -> torch.Tensor:
        Ns = self.cfg.n_screen
        z = torch.randn(self.B, Ns, Ns, 2, dtype=RDTYPE, device=self.device, generator=self.gen)
        return torch.view_as_complex(z) * self.amp[k]

    def _shift(self, k: int, nsteps: float = 1.0) -> torch.Tensor:
        vx = (self.speed[k] * torch.cos(self.dir[k])).reshape(-1, 1, 1)
        vy = (self.speed[k] * torch.sin(self.dir[k])).reshape(-1, 1, 1)
        ph = -2.0 * math.pi * (self.fx * vx + self.fy * vy) * (self.cfg.dt * nsteps)
        return torch.polar(torch.ones_like(ph), ph)

    def _set_alpha(self):
        """Per-episode AR(1) coefficients from the measured decay law (cfg.boil_rate), if one is given."""
        if self.cfg.boil_rate is None:
            return
        r0, r1 = self.cfg.boil_rate
        self.alpha = [torch.exp(-self.cfg.dt * (r0 + r1 * sp.double())).to(RDTYPE).reshape(-1, 1, 1) for sp in self.speed]

    def _set_ar2(self, init: bool = False):
        """Coefficients of the smooth (critically damped AR(2)) boiling; with init, also draw a stationary state pair."""
        if self.cfg.boil_order != 2:
            return
        n = self.cfg.boil_match / self.cfg.dt
        self.rho = []
        for a in self.alpha:
            a = a.double() if torch.is_tensor(a) else torch.full((self.B, 1, 1), float(a), dtype=torch.float64, device=self.device)
            lnR = n * torch.log(a)                       # log of the AR(1) correlation after boil_match seconds
            x = torch.sqrt(-2.0 * lnR)                   # solve ln(1 + x) - x = lnR by Newton (x = boil_match / t0)
            for _ in range(30):
                x = x - (torch.log1p(x) - x - lnR) * (1.0 + x) / (-x).clamp_max(-1e-12)
            self.rho.append(torch.exp(-x / n))
        if init:                                         # (previous, current) from the joint stationary distribution
            self.prev = self.state
            self.state = []
            for k in range(2):
                r1 = 2.0 * self.rho[k] / (1.0 + self.rho[k] ** 2)
                self.state.append(r1.to(RDTYPE) * self._shift(k) * self.prev[k] + torch.sqrt(1.0 - r1 ** 2).to(RDTYPE) * self._fresh(k))

    def _ar2_step(self, k: int, cur, prev, noise: bool = True):
        rho = self.rho[k]
        sh = self._shift(k)
        new = (2.0 * rho).to(RDTYPE) * sh * cur - (rho ** 2).to(RDTYPE) * (sh * sh) * prev
        if noise:
            new = new + torch.sqrt((1.0 - rho ** 2) ** 3 / (1.0 + rho ** 2)).to(RDTYPE) * self._fresh(k)
        return new

    def set_wind(self, k: int, speed=None, direction=None, rotate=None):
        if speed is not None:
            self.speed[k] = torch.full_like(self.speed[k], speed)
            self._set_alpha()
            self._set_ar2()
        if direction is not None:
            self.dir[k] = torch.full_like(self.dir[k], direction)
        if rotate is not None:
            self.dir[k] = self.dir[k] + rotate

    def advance(self):
        if self.cfg.boil_order == 2:
            new = [self._ar2_step(k, self.state[k], self.prev[k]) for k in range(2)]
            self.prev, self.state = self.state, new
            self.t += 1
            return
        for k in range(2):
            a = self.alpha[k]
            st = self.state[k] * self._shift(k) * a
            if torch.is_tensor(a):
                st = st + torch.sqrt(1.0 - a.double() ** 2).to(RDTYPE) * self._fresh(k)
            elif a < 1.0:
                st = st + math.sqrt(1.0 - a * a) * self._fresh(k)
            self.state[k] = st
        self.t += 1

    def predicted_state(self, nsteps: int):
        """Conditional mean of the Fourier states nsteps frames ahead (ideal linear predictor)."""
        if self.cfg.boil_order == 2:
            out = []
            for k in range(2):
                prev, cur = self.prev[k], self.state[k]
                for _ in range(nsteps):
                    prev, cur = cur, self._ar2_step(k, cur, prev, noise=False)
                out.append(cur)
            return out
        return [self.state[k] * self._shift(k, nsteps) * (self.alpha[k] ** nsteps) for k in range(2)]

    # ---- fields ----
    def _crop(self, x):
        o, n = self.o, self.cfg.n_pupil
        return x[..., o:o + n, o:o + n]

    def fields(self, state=None, lam_ratios=(1.0,), scint: bool = True):
        """Return dict with pupil-plane quantities for the given Fourier state (default: current).

        phi      : (B,n,n) total effective phase at lam0 [rad] (ground + propagated jet-stream phase)
        amp      : (B,n,n) scintillation amplitude |E| (mean ~ 1)
        E        : list over lam_ratios of complex pupil fields (without the pupil mask)
        """
        st = self.state if state is None else state
        cfg = self.cfg
        phi_g = torch.fft.ifft2(st[0]).real                     # (B,Ns,Ns)
        phi_h = torch.fft.ifft2(st[1]).real
        out = {"E": []}
        for lr in lam_ratios:
            lam = cfg.lam0 * lr
            Eh = torch.polar(torch.ones_like(phi_h), phi_h / lr)
            if scint:
                H_ph = -math.pi * lam * self.h2.reshape(-1, 1, 1) * self.f2
                Eh = torch.fft.ifft2(torch.fft.fft2(Eh) * torch.polar(torch.ones_like(H_ph), H_ph))
            E = self._crop(Eh) * torch.polar(torch.ones_like(self._crop(phi_g)), self._crop(phi_g) / lr)
            out["E"].append(E.to(CDTYPE))
            if lr == 1.0:
                d = self._crop(Eh) * torch.polar(torch.ones_like(self._crop(phi_h)), -self._crop(phi_h))
                out["amp"] = d.abs()
                out["phi"] = self._crop(phi_g) + self._crop(phi_h) + torch.angle(d)
                out["phi_ground"] = self._crop(phi_g)
        return out


def fresnel_alias_ok(cfg: SimConfig, lam: float | None = None, h: float | None = None) -> tuple[bool, float]:
    """Spec check: 2 pi lam h f_max df < pi  (phase step of the Fresnel kernel per frequency bin)."""
    lam = cfg.lam0 if lam is None else lam
    h = cfg.h2 if h is None else h
    fmax = 1.0 / (2.0 * cfg.dx)
    df = 1.0 / (cfg.n_screen * cfg.dx)
    val = 2.0 * math.pi * lam * h * fmax * df
    return val < math.pi, val
