"""Real-time (Batch = 1) deployment path of the learned controller.

The whole control step -- WFS reconstruction, innovation (natural-probe) field estimator, encoder, ConvGRU and
head -- is captured once as a static CUDA graph and simply replayed every frame.  Everything stays FP32 / complex64;
the graph only removes the per-operator Python / dispatcher overhead, the arithmetic is identical to
`Controller2D.act` (checked by `equivalence()`).
"""
from __future__ import annotations

import time

import torch

from .loop import Controller
from .model import Controller2D

OBS = ("gx", "gy", "isub", "Cn")


class GraphedController(Controller):
    def __init__(self, model: Controller2D, n_sub: int, n_det: int, warmup: int = 5):
        self.model = model.eval()
        dev = model.act_mask.device
        na = model.act_mask.shape[0]
        z = lambda *s: torch.zeros(1, *s, device=dev)
        self.inp = {"gx": z(n_sub, n_sub), "gy": z(n_sub, n_sub), "isub": torch.ones(1, n_sub, n_sub, device=dev),
                    "Cn": z(n_det, n_det), "c_app": z(na, na), "c_last": z(na, na)}
        self.st = model.init_state(1, z(na, na))
        self.st0 = {k: v.detach().clone() for k, v in self.st.items()}     # initial state (non-zero only for M5c)
        self.st = {k: v.detach().clone() for k, v in self.st.items()}
        with torch.no_grad():
            for _ in range(warmup):                                  # let cuDNN pick its algorithms
                model.act(self.inp, self.inp["c_app"], self.inp["c_last"], self.st)
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                c_new, st_new, _ = model.act(self.inp, self.inp["c_app"], self.inp["c_last"], self.st)
                for k in self.st:                                    # recurrent state lives in static buffers
                    self.st[k].copy_(st_new[k])
                self.out = c_new
        self.reset(1, dev)

    def reset(self, B, device, c0=None):
        assert B == 1, "the deployment graph is captured for Batch = 1"
        for k, v in self.st.items():
            v.copy_(self.st0[k])
        if c0 is not None:
            self.st["c_app_prev"].copy_(c0)

    @torch.no_grad()
    def step(self, obs):
        for k in OBS:
            self.inp[k].copy_(obs[k])
        self.inp["c_app"].copy_(obs["c_app"])
        self.inp["c_last"].copy_(obs["c_last"])
        self.graph.replay()
        return self.out.clone()


@torch.no_grad()
def equivalence(model: Controller2D, n_sub: int, n_det: int, n: int = 30, seed: int = 0) -> float:
    """Max |command difference| [rad] between the eager step and the graphed step over an n-frame random sequence."""
    dev = model.act_mask.device
    g = torch.Generator(device=dev).manual_seed(seed)
    na = model.act_mask.shape[0]
    fast = GraphedController(model, n_sub, n_det)
    c0 = torch.zeros(1, na, na, device=dev)
    st = model.init_state(1, c0)
    fast.reset(1, dev, c0)
    c_app = c_last_e = c_last_f = c0
    worst = 0.0
    for _ in range(n):
        obs = {"gx": 0.1 * torch.randn(1, n_sub, n_sub, device=dev, generator=g),
               "gy": 0.1 * torch.randn(1, n_sub, n_sub, device=dev, generator=g),
               "isub": 1 + 0.1 * torch.randn(1, n_sub, n_sub, device=dev, generator=g),
               "Cn": 1e-5 * torch.rand(1, n_det, n_det, device=dev, generator=g)}
        ce, st, _ = model.act(obs, c_app, c_last_e, st)
        cf = fast.step({**obs, "c_app": c_app, "c_last": c_last_e})
        worst = max(worst, (ce - cf).abs().max().item())
        c_app, c_last_e = c_last_e, ce
    return worst


@torch.no_grad()
def time_step(step_fn, n: int = 3000, warm: int = 300):
    """Per-call latency [ms]: mean with torch.cuda.Event (GPU timeline) and wall clock, per-step Event percentiles,
    and the wall-clock distribution when every call is synchronised."""
    for _ in range(warm):
        step_fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    e0.record()
    for _ in range(n):
        step_fn()
    e1.record()
    torch.cuda.synchronize()
    wall = (time.perf_counter() - t0) / n * 1e3
    ev = e0.elapsed_time(e1) / n
    # per-step distribution on the GPU timeline (one event per step, no synchronisation in between).  Benchmark on an
    # idle GPU: when other jobs share it, interrupted steps form a ~7 ms tail, and for a CPU-bound path (eager) the work
    # queued during those waits hides the CPU time, so even the median is then too optimistic.
    m = min(n, 2000)
    evs = [torch.cuda.Event(enable_timing=True) for _ in range(m + 1)]
    evs[0].record()
    for i in range(m):
        step_fn()
        evs[i + 1].record()
    torch.cuda.synchronize()
    d = sorted(evs[i].elapsed_time(evs[i + 1]) for i in range(m))
    per = []                                             # per-frame distribution (synchronised every call)
    for _ in range(min(n, 1000)):
        a = time.perf_counter()
        step_fn()
        torch.cuda.synchronize()
        per.append((time.perf_counter() - a) * 1e3)
    per.sort()
    return {"ms_cuda_event": ev, "ms_wall": wall, "ms_event_p10": d[m // 10], "ms_event_p50": d[m // 2], "ms_event_p90": d[int(m * 0.9)],
            "ms_event_p99": d[int(m * 0.99)], "ms_p50_sync": per[len(per) // 2], "ms_p99_sync": per[int(len(per) * 0.99)]}
