"""KSEF figures (300 DPI PNG + MP4/GIF).   python -m src.figures [1 2 3 4 5 6 7]"""
from __future__ import annotations

import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figs")
_font = os.path.expanduser("~/.local/share/fonts/NanumGothic-Regular.ttf")
if os.path.exists(_font):
    font_manager.fontManager.addfont(_font)
    plt.rcParams["font.family"] = ["NanumGothic", "DejaVu Sans"]
plt.rcParams["mathtext.fontset"] = "dejavusans"
plt.rcParams.update({"axes.unicode_minus": False, "font.size": 9, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#666666",
                     "xtick.color": "#666666", "ytick.color": "#666666", "text.color": "#191919", "axes.titlesize": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "grid.color": "#e7e7e7", "grid.linewidth": 0.6,
                     "legend.frameon": False, "savefig.dpi": 300, "figure.dpi": 110})
# fixed entity -> colour (validated categorical order), marker = secondary encoding
COL = {"M5b": "#257de0", "M2": "#f47230", "M5a": "#00b894", "M6": "#f2a600", "M4": "#ee7fac", "M3": "#008a17",
       "M1": "#6a4ce2", "M0": "#666666", "ideal_pred": "#9c9c9c", "LPH": "#191919"}     # LPH: non-AI reference, ink
MRK = {"M5b": "o", "M2": "s", "M5a": "^", "M6": "D", "M4": "v", "M3": "P", "M1": "X", "M0": "o", "ideal_pred": "x", "LPH": "*"}
LAB = {"M0": "M0 보정 없음", "M1": "M1 적분 제어기", "M2": "M2 위상 오라클(지연 0)", "M3": "M3 AI-위상", "M4": "M4 AI-전방향 DH",
       "M5a": "M5a AI-반평면(동공 밝기)", "M5b": "M5b AI-반평면(초점면·제안)", "M6": "M6 AI-반평면(기울기만)",
       "ideal_pred": "이상적 위상 예측기(인과)", "LPH": "LPH 선형 예측+반평면(AI 없음)"}
ORDER = ["M1", "M2", "M3", "M4", "M5a", "M5b", "M6"]
# descriptive names for the paper (no internal model codes)
PLAB = {"M0": "보정 없음", "M1": "적분 제어기", "M2": "위상 오라클", "M3": "신경망 위상 제어기", "M4": "신경망 전방향 제어기",
        "M5a": "동공 밝기 반평면 제어기", "M5b": "제안 제어기", "M6": "기울기 반평면 제어기",
        "ideal_pred": "이상적 위상 예측기", "LPH": "선형 예측 반평면 제어기", "LP": "선형 예측 제어기"}
SEQ =LinearSegmentedColormap.from_list("seq", ["#eef5fe", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])
IMG = LinearSegmentedColormap.from_list("img", ["#0b0b0b", "#0e3d7e", "#1757ac", "#338ced", "#84b9f3", "#eef5fe"])
DIV = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f9a878", "#d9541a"])


def J(name):
    return json.load(open(os.path.join(RES, name)))


def _logfmt(v, _):
    e = np.log10(v) if v > 0 else 0
    return f"$10^{{{int(round(e))}}}$" if abs(e - round(e)) < 1e-6 else ""


def _logfmt_minor(v, _):
    if v <= 0:
        return ""
    e = int(np.floor(np.log10(v) + 1e-9))
    m = v / 10.0 ** e
    return f"${int(round(m))}\\times10^{{{e}}}$" if min(abs(m - 2), abs(m - 5)) < 1e-6 else ""


def _fix_log_axis(axis, lim):
    axis.set_major_formatter(plt.FuncFormatter(_logfmt))
    span = abs(np.log10(lim[1] / lim[0]))
    axis.set_minor_formatter(plt.FuncFormatter(_logfmt_minor) if span < 1.6 else plt.NullFormatter())


# PAPER_FIGS=1: versions for the two-column paper (paper/figs). The "Fig N." line is dropped because the LaTeX
# caption carries it, and all text is enlarged so that it stays legible at the printed width.
PAPER = os.environ.get("PAPER_FIGS") == "1"
PAPER_FIG = os.path.join(ROOT, "paper", "figs")
PAPER_LAYOUT = {  # name: (text scale, tight_layout rect or None for a hand-placed layout)
    "fig1_error_budget.png": (1.3, (0, 0, 1, 1)),
    "fig2_pipeline.png": (1.25, None),
    "fig3_focal_images.png": (1.3, None),
    "fig4_paradox.png": (1.3, (0, 0, 1, 1)),
    "fig5_sweeps.png": (1.4, (0, 0, 1, 0.9)),
    "fig7_measured_boiling.png": (1.3, (0, 0, 1, 1)),
}


def lab(m):
    return (PLAB if PAPER else LAB)[m]


def _p(normal, paper):
    """text for the original figure / for the paper version"""
    return paper if PAPER else normal


def save(fig, name):
    out = PAPER_FIG if PAPER else FIG
    os.makedirs(out, exist_ok=True)
    for ax in fig.axes:                      # mathtext minus sign needs the DejaVu math font
        if ax.get_xscale() == "log" and not getattr(ax, "_keep_xfmt", False) and not ax.get_xticklabels()[0].get_text().isdigit():
            _fix_log_axis(ax.xaxis, ax.get_xlim())
        if ax.get_yscale() == "log" and not getattr(ax, "_keep_yfmt", False):
            _fix_log_axis(ax.yaxis, ax.get_ylim())
    if PAPER:
        _paper_finish(fig, *PAPER_LAYOUT.get(name, (1.0, None)))
    fig.savefig(os.path.join(out, name), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def _split_outside_math(s):
    """split at spaces that are not inside $...$ (mathtext must stay in one piece)"""
    out, cur, math = [], "", False
    for ch in s:
        if ch == "$":
            math = not math
        if ch == " " and not math:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    out.append(cur)
    return [w for w in out if w]


def _wrap_to(t, r, width, along="width"):
    size = (lambda: t.get_window_extent(r).width) if along == "width" else (lambda: t.get_window_extent(r).height)
    if not t.get_text() or "\n" in t.get_text() or size() <= width:
        return
    text = t.get_text()
    if "  (" in text:                        # a parenthetical note after two spaces goes to its own line
        head, tail = text.split("  (", 1)
        t.set_text(f"{head}\n({tail}")
        if size() <= width:
            return
        t.set_text(text)
    lines, cur = [], ""
    for w in _split_outside_math(t.get_text()):
        trial = f"{cur} {w}" if cur else w
        t.set_text(trial)
        if cur and size() > width:
            lines.append(cur)
            cur = w
        else:
            cur = trial
    lines.append(cur)
    t.set_text("\n".join(lines))


def _titles(ax):
    return [t for t in (ax.title, ax._left_title, ax._right_title) if t.get_text()]


def _paper_finish(fig, k, rect):
    """enlarge text by k, wrap panel titles and axis labels to their panel, redo the layout, then shrink tick labels
    that collide and keep white in-panel labels inside their panel"""
    if fig._suptitle is not None:
        fig._suptitle.set_visible(False)
    for t in fig.findobj(matplotlib.text.Text):
        t._paper_size0 = t.get_fontsize() * k
        t.set_fontsize(t._paper_size0)
    for _ in range(2):
        if rect is not None:
            fig.tight_layout(rect=rect)
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        for ax in fig.axes:
            b = ax.get_window_extent(r)
            for t in _titles(ax):
                _wrap_to(t, r, b.width * 1.02)
            _wrap_to(ax.xaxis.label, r, b.width * 1.1)
            _wrap_to(ax.yaxis.label, r, b.height * 1.05, along="height")
    if rect is not None:                     # final layout; the fixes below only shrink or move text inside a panel
        fig.tight_layout(rect=rect)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for ax in fig.axes:
        lo, hi = sorted(ax.get_xlim())
        for _ in range(8):
            labs = [lb for lb, v in zip(ax.get_xticklabels(), ax.get_xticks()) if lb.get_text() and lo <= v <= hi]
            ext = sorted((lb.get_window_extent(r) for lb in labs), key=lambda e: e.x0)
            if len(ext) < 2 or all(a.x1 + 3 <= c.x0 for a, c in zip(ext[:-1], ext[1:])):
                break
            size = labs[0].get_fontsize()
            if size <= plt.rcParams["font.size"] * 0.95:
                break
            ax.tick_params(axis="x", labelsize=size * 0.93)
            fig.canvas.draw()
        b = ax.get_window_extent(r)
        for t in ax.texts:
            if matplotlib.colors.to_hex(t.get_color()) != "#ffffff":
                continue
            e = t.get_window_extent(r)
            while e.x1 > b.x1 - 4 and t.get_fontsize() * 0.95 >= t._paper_size0 / k:
                t.set_fontsize(t.get_fontsize() * 0.95)
                e = t.get_window_extent(r)
            if e.x1 > b.x1 - 4:
                x, y = ax.transData.transform(t.get_position())
                t.set_position(ax.transData.inverted().transform((x - (e.x1 - b.x1 + 8), y)))


def _spread(vals, min_ratio):
    """Push direct labels apart on a log axis: returns label positions >= min_ratio apart (order preserved)."""
    if PAPER:                                # larger text in the paper versions needs wider spacing
        min_ratio = min_ratio ** 1.3
    order = np.argsort(vals)
    pos = np.array(vals, float)
    for a, b in zip(order[:-1], order[1:]):
        if pos[b] < pos[a] * min_ratio:
            pos[b] = pos[a] * min_ratio
    return pos


# ------------------------------------------------------------------ Fig 1
def fig1():
    d = J("exp0.json")
    b = d["budget"]
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.2))
    # (a) error-budget terms, spec alpha
    ax = axs[0, 0]
    terms = [("1_servo_lag_integrator(scint off)", "서보 지연(적분 제어, τ=2)"), ("2b_ideal_predictor(scint off)", "이상적 예측 후 잔차(boiling)"),
             ("aliasing(SF off)", _p("WFS 앨리어싱(공간필터 없음)", "파면센서 에일리어싱(공간 필터 없음)")), ("PH", _p("광자 잡음(WFS, 1e6/frame)", "파면센서 광자 잡음(프레임당 $10^6$)")),
             ("3_scintillation_only(phase=0)", "프레넬 섬광(위상 오차=0)"), ("fitting_foldback(phase oracle, scint off)", _p("DM 피팅·2차 접힘", "변형거울 피팅·2차 접힘")),
             ("CH", "색수차(Δλ/λ=10%, 반평면 해)")]
    regs = [("D8_0.85um_spec_alpha", "8 m · 0.85 μm", "#257de0", "o"), ("D8_1.65um_spec_alpha", "8 m · 1.65 μm", "#f47230", "s"),
            ("D4_0.85um_spec_alpha", "4 m · 0.85 μm", "#00b894", "^"), ("D4_1.65um_spec_alpha", "4 m · 1.65 μm", "#f2a600", "D")]
    for i, (k, lab) in enumerate(terms):
        for j, (rk, rl, c, mk) in enumerate(regs):
            r = b[rk]
            v = r["4_photon_noise_wfs"]["1e+06"] if k == "PH" else (r["5_chromatic"]["0.10"]["halfplane_oracle"] if k == "CH" else r[k])
            ax.plot(max(v, 1e-9), len(terms) - 1 - i + (j - 1.5) * 0.17, mk, color=c, ms=7, mec="white", mew=0.8,
                    label=rl if i == 0 else None)
    ax.set_yticks(range(len(terms)))
    ax.set_yticklabels([t[1] for t in terms][::-1])
    ax.set_xscale("log")
    ax.set_xlim(5e-10, 2e-3)
    ax.grid(axis="x")
    ax.set_xlabel("우측 반평면 대비 바닥 $C_{right}$")
    ax.set_title(_p("(a) 오차 요인별 대비 바닥 (원 설계 boiling 계수 α=0.990/0.999)", "(a) 오차 요인별 대비 바닥"), loc="left")
    ax.legend(loc="upper left", fontsize=8, ncol=1, title="망원경 · 파장")
    # (b) scintillation floor vs altitude and aperture (simulation)
    ax = axs[0, 1]
    sm = d["scint_map"]["sim"]
    hs, Ds = [5, 10, 12, 15], [4, 8, 30]
    Z = np.array([[np.mean(sm[f"D{D:g}_lam1.65_h{h:g}"][1:10]) for D in Ds] for h in hs])
    im = ax.imshow(np.log10(Z), cmap=SEQ, aspect="auto", origin="lower", vmin=-8.2, vmax=-4.8)
    for i in range(len(hs)):
        for j in range(len(Ds)):
            ax.text(j, i, f"{Z[i, j]:.1e}", ha="center", va="center", color="white" if np.log10(Z[i, j]) > -6.3 else "#191919", fontsize=9)
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"D = {D} m" for D in Ds])
    ax.set_yticks(range(4))
    ax.set_yticklabels([f"{h} km" for h in hs])
    ax.set_ylabel("제트기류 고도 $h_2$")
    ax.set_title("(b) 섬광 단독 바닥 (3–12 $\\lambda$/D 평균, 파장 무관)  $\\propto h_2^2\\,D^{-7/3}$", loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.85, label="log10 대비")
    # (c) regime map: scintillation / unpredictable-boiling ratio
    ax = axs[1, 0]
    Dg = np.logspace(np.log10(2), np.log10(40), 90)
    tg = np.logspace(-1.3, 1.3, 90)
    lam, r0_500, fh, h, L0 = 1.65e-6, 0.15, 0.35, 12e3, 25.0
    r0 = r0_500 * (lam / 0.5e-6) ** 1.2
    n = np.linspace(3.5, 11.5, 9)
    ratio = np.zeros((len(tg), len(Dg)))
    for j, D in enumerate(Dg):
        f = n / D
        psd = 0.023 * r0 ** (-5 / 3) * (f ** 2 + 1 / L0 ** 2) ** (-11 / 6)
        sc = (fh * psd * np.sin(np.pi * lam * h * f ** 2) ** 2 * n).sum()
        for i, tc in enumerate(tg):
            a1, a2 = math.exp(-1e-3 / tc), math.exp(-1e-3 / (10 * tc))
            inn = (((1 - fh) * (1 - a1 ** 4) + fh * (1 - a2 ** 4)) * psd * n).sum()
            ratio[i, j] = sc / inn
    pc = ax.pcolormesh(Dg, tg, np.log10(ratio), cmap=DIV, norm=TwoSlopeNorm(0, -3, 3), shading="auto", rasterized=True)
    ax.contour(Dg, tg, np.log10(ratio), levels=[0], colors="#191919", linewidths=1.4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([2, 4, 8, 16, 30])
    ax.set_xticklabels(["2", "4", "8", "16", "30"])
    ax.minorticks_off()
    ax.text(2.15, 12.0, "섬광 지배", fontsize=10, color="#191919")
    ax.text(11.5, 0.062, "예측 불가 잔차 지배", fontsize=10, color="white")
    ax.text(4.95, 1.45, "경계: 섬광 = 잔차", fontsize=8, color="#191919", rotation=58)
    for D, tag in [(4.0, "D4_1.65um"), (8.0, "D8_1.65um")]:
        for a1, key in [(0.990, f"{tag}_spec_alpha"), (0.997, f"{tag}_alpha_0.997_0.9997"), (0.999, f"{tag}_alpha_0.999_0.9999"),
                        (0.9997, f"{tag}_alpha_0.9997_0.99997")]:
            r = b[key]
            win = r["halfplane_causal_bound(ideal pred)"] < r["M2_phase_oracle(scint on)"]
            ax.plot(D, -1e-3 / math.log(a1), "o", ms=8, mfc="#191919" if win else "white", mec="#191919", mew=1.2)
    ax.plot([], [], "o", mfc="#191919", mec="#191919", label=_p("시뮬레이션: 인과적 반평면 한계 < M2", "인과적 반평면 한계 < 위상 오라클"))
    ax.plot([], [], "o", mfc="white", mec="#191919", label=_p("시뮬레이션: 인과적 반평면 한계 > M2", "인과적 반평면 한계 > 위상 오라클"))
    ax.axhline(0.1, color="#666666", lw=0.8, ls=":")
    ax.text(11.5, 0.105, _p("원 설계값 α₁=0.990 (0.1 s)", "원 설계값 (0.1 s)"), fontsize=8, color="white", va="bottom")
    ax.axhline(1.0, color="#666666", lw=0.8, ls=":")
    ax.text(11.5, 1.05, _p("본 연구 메인 α₁=0.999 (1 s)", "기본 조건 (1 s)"), fontsize=8, color="white", va="bottom")
    ax.set_xlabel("망원경 구경 D [m]")
    ax.set_ylabel("지표층 boiling 결맞음 시간 τc [s]  (제트기류층 = 10 τc)")
    ax.set_title(_p("(c) 섬광이 1순위 병목이 되는 영역 (해석 모델, λ=1.65 μm, 3–12 λ/D)", "(c) 섬광이 주된 오차가 되는 영역"), loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8, ncol=2)
    fig.colorbar(pc, ax=ax, shrink=0.85, label="log10(섬광 / 예측 불가 boiling 잔차)")
    # (d) causal half-plane bound vs boiling coherence time
    ax = axs[1, 1]
    for tag, lab, c, mk in [("D4_1.65um", "4 m · 1.65 μm", "#f2a600", "D"), ("D8_1.65um", "8 m · 1.65 μm", "#f47230", "s"),
                            ("D8_0.85um", "8 m · 0.85 μm", "#257de0", "o")]:
        al = [(0.990, f"{tag}_spec_alpha"), (0.997, f"{tag}_alpha_0.997_0.9997"), (0.999, f"{tag}_alpha_0.999_0.9999"),
              (0.9997, f"{tag}_alpha_0.9997_0.99997")]
        x = [-1e-3 / math.log(a) for a, _ in al]
        y = [b[k]["halfplane_causal_bound(ideal pred)"] for _, k in al]
        ax.plot(x, y, "-", marker=mk, color=c, lw=2, ms=7, mec="white", mew=0.8, label=lab if PAPER else f"{lab}: 인과적 반평면 한계")
        m2 = b[al[0][1]]["M2_phase_oracle(scint on)"]
        ax.plot([x[0], x[-1] * 1.6], [m2, m2], "--", color=c, lw=1.2)
        ax.text(x[-1] * 1.65, m2, _p("M2", "위상\n오라클"), color="#191919", fontsize=8, va="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(True)
    ax.set_xlabel("지표층 boiling 결맞음 시간 τc [s]")
    ax.set_ylabel("$C_{right}$")
    ax.set_title(_p("(d) 지연 2프레임에서 도달 가능한 한계 vs 위상 오라클 M2(점선)", "(d) 인과적 반평면 한계와 위상 오라클(점선)"), loc="left")
    ax.legend(fontsize=8, loc="upper right", title="인과적 반평면 한계" if PAPER else None)
    fig.suptitle("Fig 1. 오차 예산: 대기 섬광은 언제 진짜 병목이 되는가", x=0.02, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "fig1_error_budget.png")


# ------------------------------------------------------------------ Fig 2
def fig2():
    fig, ax = plt.subplots(figsize=(13, 4.9))
    fig.subplots_adjust(left=0.005, right=0.995, bottom=0.01, top=0.93)
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 4.9)
    ax.axis("off")
    GRAY, ORANGE = "#666666", "#f47230"

    def box(x, y, w, h, text, fc="#eef5fe", ec="#338ced", fs=8.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.08", fc=fc, ec=ec, lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.45)

    def arrow(*pts, color=GRAY):
        """poly-line arrow through the given points (right-angle routing, no crossings)"""
        xs, ys = zip(*pts)
        if len(pts) > 2:
            ax.plot(xs[:-1], ys[:-1], color=color, lw=1.3, solid_capstyle="round", solid_joinstyle="round")
        ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=11, color=color, lw=1.3,
                                     shrinkA=0, shrinkB=0))

    # --- row 1: light path -------------------------------------------------------------
    y1, h1 = 3.6, 0.9
    row = [(0.15, 1.2, "별빛\n(평면파)", "#fff6e0", "#f2a600"),
           (1.70, 2.0, _p("제트기류층 $h_2$=12 km\n20–35 m/s · frozen flow", "제트기류층 $h_2$=12 km\n20–35 m/s · 동결 흐름"), "#eef5fe", "#338ced"),
           (4.05, 1.8, "프레넬 전파\n→ 섬광(진폭 요동)", "#eef5fe", "#338ced"),
           (6.20, 1.3, "지표층\n5–10 m/s", "#eef5fe", "#338ced"),
           (7.85, 1.2, "망원경\nD = 4 m", "#eef5fe", "#338ced"),
           (9.40, 1.5, _p("변형거울(DM)\n32×32, 1개", "변형거울 1개\n32×32 작동기"), "#fde9df", ORANGE),
           (11.25, 1.6, _p("Charge-4 Vortex\n+ Lyot 조리개", "charge-4 보텍스\n+ 라이오 조리개"), "#e6f7f3", "#00b894")]
    for x, w, t, fc, ec in row:
        box(x, y1, w, h1, t, fc, ec)
    for (x, w, *_), (x2, *_) in zip(row[:-1], row[1:]):
        arrow((x + w + 0.03, y1 + h1 / 2), (x2 - 0.03, y1 + h1 / 2))

    # --- row 2: sensors ----------------------------------------------------------------
    box(9.20, 2.05, 1.8, 0.9, _p("SH 파면센서 32×32\n(공간 필터) → 위상 기울기", "샤크–하트만 파면센서\n32×32 → 위상 기울기"))
    box(11.25, 2.05, 1.6, 0.9, _p("과학 카메라 1 kHz\n(DM 프로브 0회)", "과학 카메라 1 kHz\n(프로브 없음)"), "#e6f7f3", "#00b894")
    arrow((10.55, y1 - 0.03), (10.55, 2.98))
    arrow((12.05, y1 - 0.03), (12.05, 2.98))

    # --- AI controller ------------------------------------------------------------------
    box(4.6, 0.3, 4.0, 2.65, "", "#f4f1fd", "#6a4ce2")
    ax.text(6.6, 2.68, _p("경량 시공간 AI 제어기 (0.48 M 파라미터, < 1 ms)", "신경망 제어기 (매개변수 0.48 M, 1 ms 미만)"), ha="center", fontsize=9, weight="bold")
    box(4.78, 1.52, 3.64, 0.92, _p("1) 야코비안 정렬: 초점면(k) ↔ 동공(x)\n2) 혁신 추정: 예측 밝기 − 실제 밝기 → 복소 전기장", "1) 고정 야코비안으로 초점면과 동공 대응\n2) 이노베이션으로 복소 전기장 추정"),
        "#ffffff", "#6a4ce2", fs=8.2)
    box(4.78, 0.45, 3.64, 0.92, _p("3) ConvGRU: 제트기류 풍속 추정 · 2프레임 앞 예측\n4) 반평면 상쇄 명령 (위상 + 진폭→위상 변환)", "3) ConvGRU로 풍속 추정과 2프레임 앞 예측\n4) 우측 반평면 상쇄 명령 계산"),
        "#ffffff", "#6a4ce2", fs=8.2)
    arrow((9.17, 2.5), (8.66, 2.5))
    arrow((12.05, 2.02), (12.05, 1.0), (8.66, 1.0))
    ax.text(10.35, 1.07, "초점면 밝기 시계열", fontsize=8, ha="center", va="bottom", color="#191919")
    arrow((7.6, 2.98), (7.6, 3.29), (9.8, 3.29), (9.8, y1 - 0.03), color=ORANGE)
    ax.text(8.7, 3.23, _p("DM 명령 · 지연 2프레임(2 ms)", "거울 명령 (지연 2 ms)"), fontsize=8, ha="center", va="top", color="#191919")

    # --- result ---------------------------------------------------------------------------
    box(0.2, 0.3, 3.7, 2.65, "", "#f6f6f6", "#c2c2c2")
    cx, cy = 2.05, 1.55
    ax.add_patch(Circle((cx, cy), 0.83, fc="#0b0b0b", ec="none"))
    ax.add_patch(plt.matplotlib.patches.Wedge((cx, cy), 0.8, -68, 68, width=0.56, fc="#051b3a", ec="#84b9f3", lw=1))
    ax.add_patch(plt.matplotlib.patches.Wedge((cx, cy), 0.8, 112, 248, width=0.56, fc="#338ced", ec="none", alpha=0.9))
    ax.plot(cx + 0.5, cy, "*", color="#f2a600", ms=9)
    ax.text(cx, 2.68, _p("결과: 반평면 다크홀", "반평면 다크홀"), ha="center", fontsize=9, weight="bold")
    ax.text(cx - 0.95, cy, "왼쪽\n밝아짐\n(약 4×)", ha="right", va="center", fontsize=7.8, linespacing=1.3)
    ax.text(cx + 0.95, cy, _p("오른쪽\n다크홀\n+ 행성 ★", "오른쪽\n다크홀\n(행성)"), ha="left", va="center", fontsize=7.8, linespacing=1.3)
    arrow((4.57, 1.55), (3.96, 1.55))
    fig.suptitle("Fig 2. 전체 파이프라인: 제트기류 → 프레넬 섬광 → 단일 DM → 파면센서 + 프로브 없는 초점면 시계열 → ConvGRU → 반평면 다크홀",
                 x=0.01, ha="left", fontsize=11)
    save(fig, "fig2_pipeline.png")


# ------------------------------------------------------------------ Fig 3
def _dh_outline(ax, rin=3, rout=12, xmin=2):
    th = np.linspace(0, 2 * np.pi, 200)
    for r in (rin, rout):
        ax.plot(r * np.cos(th), r * np.sin(th), color="white", lw=0.5, ls=":")
    ax.plot([xmin, xmin], [-math.sqrt(rout ** 2 - xmin ** 2), math.sqrt(rout ** 2 - xmin ** 2)], color="white", lw=0.5, ls=":")


def fig3(name="main_seeds012", planet_contrast=3e-5):
    """Single 200-ms exposure of one test episode per controller, same log colour scale, with a planet injected."""
    import torch
    if not os.path.exists(os.path.join(RES, name + "_images.pt")):
        name = "main_seeds0"
    imgs = torch.load(os.path.join(RES, name + "_images.pt"))
    agg = J(name + ".json")["agg"]
    if PAPER:                                # the paper shows four controllers in one row
        models = ["M1", "M2", "LPH", "M5b"]
        fig, axs = plt.subplots(1, 4, figsize=(13, 3.85))
        fig.subplots_adjust(left=0.045, right=0.9, bottom=0.13, top=0.84, wspace=0.12)
    else:
        models = ["M0", "M1", "M2", "M3", "M4", "M5a", "M5b", "M6"]
        fig, axs = plt.subplots(2, 4, figsize=(13, 6.9))
    ext = [-16, 16, -16, 16]
    for ax, m in zip(axs.flat, models):
        key = m if m in imgs else next(k for k in imgs if k.startswith(m + "/"))
        im_ = imgs[key]["ep0"] + planet_contrast * imgs[key]["planet_ep0"]
        im = ax.imshow(np.log10(im_.numpy() + 1e-10), origin="lower", extent=ext, cmap=IMG, vmin=-6.2, vmax=-4.0)
        _dh_outline(ax)
        ax.add_patch(Circle((6, 0), 1.6, fc="none", ec="#f2a600", lw=1.0))
        ax.set_title(f"{lab(m)}\n$C_R$={agg[m]['C_right']:.1e}   SNR={agg[m]['snr_3e-05']:.1f}", fontsize=8.5)
        ax.set_xticks([-12, -6, 0, 6, 12])
        ax.set_yticks([-12, -6, 0, 6, 12])
        for s in ax.spines.values():
            s.set_visible(False)
    for ax in (axs if PAPER else axs[1]):
        ax.set_xlabel("$\\lambda$/D")
    if PAPER:
        for ax in axs[1:]:
            ax.set_yticklabels([])
        cax = fig.add_axes([0.915, 0.13, 0.012, 0.71])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label("log10 대비")
    else:
        cb = fig.colorbar(im, ax=axs, shrink=0.8, pad=0.015)
        cb.set_label("log10 대비 (테스트 에피소드 1개, 200 ms 노출)")
    fig.suptitle(f"Fig 3. 코로나그래프 초점면 영상 (동일 컬러바) — 노란 원 안: 대비 {planet_contrast:.0e} 행성을 +6 $\\lambda$/D에 주입, 점선: 다크홀 경계\n"
                 "제목의 $C_R$과 SNR(이 행성의 검출 신호 대 잡음비)은 테스트 50 에피소드 평균, AI 모델은 학습 시드 평균", x=0.02, ha="left", fontsize=10.5)
    save(fig, "fig3_focal_images.png")


# ------------------------------------------------------------------ Fig 4
def fig4(name="main_seeds012"):
    if not os.path.exists(os.path.join(RES, name + ".json")):
        name = "main_seeds0"
    d = J(name + ".json")
    agg = d["agg"]
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.4))
    ax = axs[0, 0]
    lam_nm = d["cfg"]["lam0"] * 1e9
    order = (ORDER[:2] + ["LPH"] + ORDER[2:]) if "LPH" in agg else ORDER      # classical linear reference next to M2
    for m in order:
        a = agg[m]
        ax.errorbar(a["phase_rms_rad"] * lam_nm / (2 * np.pi), a["C_right"], yerr=a.get("C_right_seedstd", 0), fmt=MRK[m], color=COL[m],
                    ms=12 if m == "LPH" else 9, mec="white", mew=0.9, capsize=2, zorder=4 if m == "LPH" else 3)
        # keep the labels of the close points apart (M6 and LPH nearly coincide)
        dxy, ha = {"M5b": ((-9, -4), "right"), "M5a": ((10, -3), "left"), "LPH": ((-9, 7), "right"),
                   "M6": ((22, 7), "left") if "LPH" in agg else ((7, 5), "left"),
                   **({"M1": ((-9, -4), "right")} if PAPER else {})}.get(m, ((7, 5), "left"))
        ax.annotate(LAB[m], (a["phase_rms_rad"] * lam_nm / (2 * np.pi), a["C_right"]), textcoords="offset points", xytext=dxy, ha=ha, fontsize=8)
    ax.set_yscale("log")
    ax.grid(True)
    ax.set_xlabel("동공 위상 RMS [nm]  (작을수록 '평평한' 파면)")
    ax.set_ylabel("우측 반평면 대비 $C_{right}$")
    ax.set_title("(a) 위상 RMS vs 다크홀 대비: 파면이 더 평평하다고 더 어두운 것은 아니다", loc="left")
    ax = axs[0, 1]
    x = np.arange(len(order))
    dx = 0.14
    for i, m in enumerate(order):
        ax.plot([i - dx, i + dx], [agg[m]["C_right"], agg[m]["C_left"]], color="#c2c2c2", lw=2, zorder=1)
    ax.plot(x - dx, [agg[m]["C_right"] for m in order], "o", color="#257de0", ms=10, mec="white", mew=1, label="우측(관측) $C_{right}$", zorder=3)
    ax.plot(x + dx, [agg[m]["C_left"] for m in order], "s", color="#f47230", ms=9, mec="white", mew=1, label="좌측(희생) $C_{left}$", zorder=2)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(["LPH\n(AI 없음)" if m == "LPH" else m for m in order])
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.grid(axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
    ax.set_ylabel("평균 대비")
    ax.set_title("(b) 좌/우 반평면 비대칭: 왼쪽을 희생해 오른쪽을 어둡게", loc="left")
    ax = axs[1, 0]
    sw_path = os.path.join(RES, "sweeps.json")
    if os.path.exists(sw_path):
        sw = J("sweeps.json")
        groups, vals = [], []
        if "LPH" in sw.get("ncpa_nm", {}).get("0", {}):          # classical linear controller: the WFS cannot see NCPA
            groups.append("LPH\n(AI 없음)")
            vals.append((sw["ncpa_nm"]["0"]["LPH"]["C_right"], sw["ncpa_nm"]["25"]["LPH"]["C_right"], "LPH"))
        for src, tag in (("ncpa_nm", "NCPA 미학습"), ("ncpa_nm_finetuned", "NCPA 학습")):
            if src in sw:
                for m in ("M5a", "M5b"):
                    k = m if src == "ncpa_nm" else m + "_ncpa"
                    if k in sw[src]["0"]:
                        groups.append(f"{m}\n{tag}")
                        vals.append((sw[src]["0"][k]["C_right"], sw[src]["25"][k]["C_right"], m))
        xx = np.arange(len(groups))
        for i, v in enumerate(vals):
            ax.plot([i, i], [v[0], v[1]], color="#c2c2c2", lw=2, zorder=1)
        ax.plot(xx, [v[0] for v in vals], "o", color="#84b9f3", ms=10, mec="white", mew=1, label="NCPA 0 nm", zorder=3)
        ax.plot(xx, [v[1] for v in vals], "o", color="#0e3d7e", ms=10, mec="white", mew=1, label="NCPA 25 nm RMS", zorder=3)
        ax.set_xlim(-0.6, len(groups) - 0.4)
        if "ncpa_nm" in sw:
            for nc, ls in (("0", ":"), ("25", "--")):
                ax.axhline(sw["ncpa_nm"][nc]["M2"]["C_right"], color="#f47230", lw=1.2, ls=ls)
                ax.text(len(groups) - 0.45, sw["ncpa_nm"][nc]["M2"]["C_right"] * 1.07, f"M2 (NCPA {nc} nm)", fontsize=7.5, ha="right")
        ax.set_xticks(xx)
        ax.set_xticklabels(groups, fontsize=8)
        ax.set_yscale("log")
        ax.set_ylim(top=2.1e-5)
        ax.grid(axis="y")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
    ax.set_ylabel("$C_{right}$")
    ax.set_title("(c) 비공통경로수차(NCPA): 파면센서만 보는 LPH·M5a vs 카메라를 보는 M5b", loc="left")
    ax = axs[1, 1]
    r = np.arange(2, 15) + 0.5
    pr = d["per_run"]
    names = ["M1", "M2", "M3", "M4", "M5a", "M5b", "M6"]
    ys = {}
    for m in names:
        runs = [v["radial_right"] for k, v in pr.items() if k.split("/")[0] == m]
        ys[m] = np.mean(np.array(runs), 0)
        ax.plot(r, ys[m], "-", marker=MRK[m], color=COL[m], lw=2, ms=5, mec="white", mew=0.6)
    lab = _spread([ys[m][-1] for m in names], 1.27)
    for m, yl in zip(names, lab):
        ax.plot([r[-1] + 0.1, r[-1] + 0.45], [ys[m][-1], yl], color="#c2c2c2", lw=0.6)
        ax.text(r[-1] + 0.5, yl, m, fontsize=8, va="center")
    ax.axvspan(3, 12, color="#f0f0f0", zorder=0)
    ax.text(7.5, 0.985, "다크홀 범위 3–12 $\\lambda$/D", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8, color="#666666")
    ax.set_yscale("log")
    ax.grid(True)
    ax.set_xlim(2, 16.6)
    ax.set_xlabel("각분리 [λ/D]")
    ax.set_ylabel("우측 반평면 대비")
    ax.set_title("(d) 반경 방향 대비 곡선 (우측 반평면)", loc="left")
    fig.suptitle("Fig 4. '위상 RMS vs 다크홀 대비' 역설과 반평면 비대칭", x=0.02, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "fig4_paradox.png")


# ------------------------------------------------------------------ Fig 5
def fig5():
    sw = J("sweeps.json")
    if PAPER:
        panels = [("altitude_km", "제트기류 고도 $h_2$ [km]", "(a) 제트기류 고도", False), ("bandwidth", "대역폭 Δλ/λ [%]", "(b) 대역폭", False),
                  ("n_phot", "프레임당 광자 수", "(c) 별의 밝기", True), ("boiling_alpha", "지표층 결맞음 시간 [s]", "(d) 지표층 결맞음 시간", True),
                  ("jet_speed", "제트기류 풍속 [m/s]", "(e) 제트기류 풍속", False), ("wind_flip_deg", "관측 중 풍향 변화 [°]", "(f) 관측 중 풍향 변화", False)]
        lines = ["M1", "M2", "LPH", "M5a", "M5b"]
    else:
        panels = [("altitude_km", "제트기류 고도 $h_2$ [km]", "(a) 고도 스위프", False), ("bandwidth", "대역폭 Δλ/λ", "(b) 대역폭(색수차) 스위프", False),
                  ("n_phot", "프레임당 광자 수", "(c) 별 밝기(광자) 스위프", True), ("boiling_alpha", "지표층 boiling 결맞음 시간 [s]  (0.1 s = 원 설계값, 1 s = 메인)", "(d) boiling 스위프", True),
                  ("jet_speed", "제트기류 풍속 [m/s]", "(e) 풍속 스위프", False), ("wind_flip_deg", "관측 중 풍향 급변 [°]", "(f) 풍향 급변 OOD", False)]
        lines = ORDER
    fig, axs = plt.subplots(2, 3, figsize=(14.5, 8.2))
    for ax, (key, xl, title, logx) in zip(axs.flat, panels):
        if key not in sw:
            continue
        ks = list(sw[key].keys())
        if key == "boiling_alpha":
            xs = [(-1e-3 / math.log(float(k.split("/")[0])) if float(k.split("/")[0]) < 1 else 30.0) for k in ks]
        else:
            xs = [float(k) for k in ks]
        for m in lines:
            if m not in sw[key][ks[0]]:
                continue
            y = [sw[key][k][m]["C_right"] for k in ks]
            e = [sw[key][k][m].get("C_right_seedstd", 0.0) for k in ks]
            ax.errorbar(xs, y, yerr=e, fmt="-", marker=MRK[m], color=COL[m], lw=2, ms=9 if MRK[m] == "*" else 6, mec="white", mew=0.7,
                        capsize=2, label=lab(m))
        ax.set_yscale("log")
        if logx:
            ax.set_xscale("log")
        if key == "bandwidth":
            ax.set_xticks(xs)
            ax.set_xticklabels([f"{100 * x:g}" if PAPER else f"{100 * x:g} %" for x in xs])
        if key in ("altitude_km", "jet_speed", "wind_flip_deg"):
            ax.set_xticks(xs)
            ax.set_xticklabels([f"{x:g}" for x in xs])
        if key == "boiling_alpha":
            ax.set_xticks(xs)
            ax.set_xticklabels(["0.1", "0.33", "1", "3.3", _p("frozen", "동결")][: len(xs)])
            ax.xaxis.set_minor_formatter(plt.NullFormatter())
            ax._keep_xfmt = True
        ax.grid(True)
        ax.set_xlabel(xl)
        ax.set_ylabel("$C_{right}$")
        ax.set_title(title, loc="left")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.02, 0.945), ncol=len(lines), frameon=False, fontsize=9, handlelength=2.2,
               columnspacing=1.4)
    fig.suptitle("Fig 5. 과학적 스위프: 고도 · 대역폭 · 광자 수 · boiling · 풍속 · 풍향 급변 (AI 모델은 3-시드 평균 ± 표준편차)",
                 x=0.02, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, "fig5_sweeps.png")


# ------------------------------------------------------------------ Fig 7 (boiling measured on sky)
def fig7(name="main_seeds012"):
    """Measured decay of a turbulence layer, continued to short time lags in two ways, and what each does to the result."""
    chk = J("boiling_check.json")
    SM, KI, MA = "measured law, smooth start (common.MEASURED_SMOOTH)", "measured law (common.MEASURED)", "MAIN of this project"
    runs = {MA: (J(name + ".json")["agg"], ""), SM: (J("main_smooth_seeds012.json")["agg"], "_smooth"), KI: (J("main_boil_seeds012.json")["agg"], "_boil")}
    ink, mute = "#191919", "#666666"
    c_sm, c_ki = "#257de0", "#f47230"
    fig, axs = plt.subplots(1, 2, figsize=(13.4, 4.9), gridspec_kw={"width_ratios": [1.0, 1.3]})

    # (a) how much a layer has changed after a time lag: the same where it was measured, very different after 2 ms
    ax = axs[0]
    speed = 21.3
    r = 0.365 + 0.157 * speed                                   # measured decay rate of this layer [1/s]
    lnR = -0.1 * r
    x = math.sqrt(-2 * lnR)
    for _ in range(50):
        x -= (math.log1p(x) - x - lnR) * (1 + x) / (-x)
    t0 = 0.1 / x
    t = np.logspace(-3, math.log10(0.3), 200)
    kink = 1 - np.exp(-r * t)
    smooth = 1 - (1 + t / t0) * np.exp(-t / t0)
    ax.axvspan(100, 300, color="#efefef", zorder=0)
    ax.text(173, 0.0042, "측정된 구간\n(0.1초 이후)", ha="center", va="bottom", fontsize=8.5, color=mute)
    ax.axvline(2, color=mute, lw=1.0, ls=(0, (1, 2)), zorder=1)
    ax.text(2.15, 75, "제어 지연 2 ms", ha="left", va="center", fontsize=8.5, color=mute)
    ax.plot(t * 1e3, 100 * kink, color=c_ki, lw=2.2, zorder=3)
    ax.plot(t * 1e3, 100 * smooth, color=c_sm, lw=2.2, zorder=3)
    tm = np.linspace(0.1, 0.27, 20)
    ax.plot(tm * 1e3, 100 * 3.26 * tm, color=ink, lw=1.4, zorder=4)
    ax.plot(100, 100 * 3.26 * 0.1, "o", ms=6, mfc=ink, mec="white", mew=0.8, zorder=5)
    ax.annotate(_p("논문이 잰 12 km 층\n(바람 21.3 m/s)", "실측 12 km 층\n(풍속 21.3 m/s)"), (100, 32.6), xytext=(-8, 10), textcoords="offset points", ha="right", va="bottom",
                fontsize=8.5, color=ink)
    for y, col, mk in ((100 * (1 - math.exp(-r * 2e-3)), c_ki, "o"), (100 * (1 - (1 + 2e-3 / t0) * math.exp(-2e-3 / t0)), c_sm, "D")):
        ax.plot(2, y, mk, ms=9, mfc=col, mec="white", mew=1.0, zorder=5)
    ax.text(2.6, 13, _p("꺾인 시작\n(논문의 직선을 0까지 연장)", "꺾인 시작\n(1차 자기회귀)"), ha="left", va="center", fontsize=9, color=ink)
    ax.text(4.2, 0.058, _p("매끄러운 시작\n(처음에는 거의 안 변함)", "매끄러운 시작\n(2차 자기회귀)"), ha="left", va="top", fontsize=9, color=ink)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, 300)
    ax.set_ylim(0.003, 150)
    ax.set_xticks([1, 2, 10, 100, 300])
    ax.set_xticklabels(["1", "2", "10", "100", "300"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax._keep_xfmt = True
    ax.set_yticks([0.01, 0.1, 1, 10, 100])
    ax.set_yticklabels(["0.01", "0.1", "1", "10", "100"])
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax._keep_yfmt = True
    ax.grid(True)
    ax.set_xlabel("시간차 [ms]")
    ax.set_ylabel(_p("난류 무늬가 달라진 정도 [%]", "상관 감소 $1-\\rho$ [%]"))
    ax.set_title(_p("(a) 측정에 맞춘 두 모델: 0.1초 뒤는 같고, 2 ms 뒤는 30배 다르다", "(a) 측정에 맞춘 두 상관 모델"), loc="left")

    # (b) contrast against the share of the turbulence that is new (unpredictable) after the 2-frame delay
    ax = axs[1]
    new = chk["new_and_unpredictable_fraction_after_2_frames_whole_atmosphere"]
    cols = [(SM, "매끄러운 시작\n(실측 감쇠)"), (MA, _p("이 연구의\n메인 조건", "기본 조건")), (KI, "꺾인 시작\n(실측 감쇠)")]
    xs = [100 * new[k] for k, _ in cols]
    items = ["M1", "ideal_pred", "LPH", "M5a", "M5b"]
    mrk = {**MRK, "ideal_pred": "d"}
    val = {m: [runs[k][0].get(m + runs[k][1], runs[k][0][m])["C_right"] for k, _ in cols] for m in items}
    for m in items:
        ax.plot(xs, val[m], "-", color=COL[m], lw=1.8 if m in ("M5b", "M5a") else 1.3, zorder=2)
        ax.plot(xs, val[m], mrk[m], ms=12 if mrk[m] == "*" else 8, mfc=COL[m], mec="white", mew=0.9, ls="none", zorder=3 if m != "M5b" else 4)
    m2 = runs[MA][0]["M2"]["C_right"]
    ax.axhline(m2, color=ink, lw=1.4, ls=(0, (4, 2)), zorder=1)
    ax.text(8.3, m2 / 1.08, _p("M2 완벽한 위상 보정\n(지연 0, 도달 불가)", "위상 오라클\n(지연 0, 실현 불가)"), ha="right", va="top", fontsize=8.5, color=ink)
    for xx, (_, lab) in zip(xs, cols):
        ax.axvline(xx, color="#d9d9d9", lw=0.8, zorder=0)
        ax.text(xx, 1.45e-4, lab, ha="center", va="top", fontsize=8.5, color=mute, bbox=dict(fc="white", ec="none", pad=1.5))
    right = _spread([val[m][2] for m in items], 1.24)
    names = PLAB if PAPER else {"M1": "M1 현재 방식", "ideal_pred": "이상적 위상 예측기", "LPH": "LPH (AI 없음)", "M5a": "M5a", "M5b": "M5b (제안)"}
    for m, yy in zip(items, right):
        ax.plot([xs[2] * 1.12, xs[2] * 1.45], [val[m][2], yy], "-", color=COL[m], lw=0.9, zorder=1)       # leader to the label
        ax.text(xs[2] * 1.52, yy, names[m], ha="left", va="center", fontsize=8.5, color=ink)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(6e-4, 9)
    ax.set_ylim(8e-7, 1.6e-4)
    ax.set_xticks([1e-3, 1e-2, 1e-1, 1])
    ax.set_xticklabels(["0.001", "0.01", "0.1", "1"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax._keep_xfmt = True
    ax.grid(True)
    ax.set_xlabel(_p("2 ms 사이에 새로 생겨서 예측할 수 없는 난류의 몫 [%]", "예측 불가 비율 $\\eta_2$ [%]"))
    ax.set_ylabel(_p("우측 반평면 대비 $C_{right}$  (낮을수록 좋음)", "우측 반평면 대비 $C_{right}$"))
    ax.set_title(_p("(b) 같은 시험을 세 가지 대기에서: 새 난류가 약 0.5 %를 넘으면 M2를 못 넘는다", "(b) 세 가지 대기 모델에서의 우측 대비"), loc="left")
    fig.suptitle("Fig 7. 실측은 0.1초 이후만 정해 준다: 그 앞 2 ms를 어떻게 잇느냐에 따라 결론이 갈린다", x=0.02, ha="left", fontsize=12.5)
    if not PAPER:
        fig.text(0.02, 0.005, "실측: Guesalaga 외 2014 (Gemini South, 추적한 층 74개).  (b)의 AI 모델은 각 대기에서 미세조정한 값, 메인 조건은 원래 학습 그대로.",
                 fontsize=8, color=mute)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    save(fig, "fig7_measured_boiling.png")


# ------------------------------------------------------------------ Fig 6 (movie)
def fig6(seed=0, planet_contrast=3e-5, n=200):
    """200 ms of closed loop at 1 kHz: accumulating exposure (planet injected) + instantaneous right-side contrast."""
    import imageio.v2 as imageio
    import torch
    from .baselines import Integrator, PhaseOracle
    from .common import MAIN, SEED_TEST, WARM, run_handover, setup, tune_m1
    from .evaluate import PLANET, load_model
    from .loop import generate_episode, rollout
    from .model import NeuralController
    o, R, Pm = setup(MAIN)
    g, l = tune_m1(MAIN, o, R)
    ep = generate_episode(MAIN, o, 1, WARM + n, seed=SEED_TEST + 5)
    runs = {"M1": rollout(o, ep, Integrator(R, g, l), t0=WARM, buf=rollout(o, ep, Integrator(R, g, l), t0=0, T=WARM)["buf"],
                          keep_frames=True, planet=PLANET, reset=True)}
    runs["M2"] = run_handover(o, ep, R, PhaseOracle(Pm, "now"), burn=0, keep_frames=True, planet=PLANET)
    for v in ("M3", "M5b"):
        m = load_model(o, R, v, seed)
        if m is not None:
            runs[v] = run_handover(o, ep, R, NeuralController(m), burn=0, keep_frames=True, planet=PLANET)
    names = list(runs)
    cum = {k: torch.cumsum(runs[k]["frames"] + planet_contrast * runs[k]["planet_frames"], 0)
           / torch.arange(1, n + 1).reshape(-1, 1, 1) for k in names}
    cr = {k: runs[k]["C_right"][0].cpu().numpy() for k in names}
    k_s = np.ones(5)                                                  # 5-ms smoothing only for the plotted curve
    sm = {k: np.convolve(cr[k], k_s, "same") / np.convolve(np.ones(n), k_s, "same") for k in names}

    fig = plt.figure(figsize=(11.6, 6.0), dpi=100)
    gs = fig.add_gridspec(2, len(names), height_ratios=[1.55, 1.0], hspace=0.32, wspace=0.08, left=0.07, right=0.94, top=0.86, bottom=0.1)
    ims, ttl = {}, {}
    for j, k in enumerate(names):
        ax = fig.add_subplot(gs[0, j])
        ims[k] = ax.imshow(np.log10(cum[k][0].numpy() + 1e-10), origin="lower", extent=[-16, 16, -16, 16], cmap=IMG, vmin=-6.2, vmax=-4.0)
        _dh_outline(ax)
        ax.add_patch(Circle((6, 0), 1.6, fc="none", ec="#f2a600", lw=1.0))
        ttl[k] = ax.set_title(LAB[k], fontsize=9, color="#191919")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    ax = fig.add_subplot(gs[1, :])
    tt = np.arange(1, n + 1)
    lines = {}
    for k in names:
        lines[k], = ax.plot([], [], color=COL[k], lw=2)
        ax.text(n + 3, sm[k][-1], k, color="#191919", fontsize=9, va="center")
        ax.plot(n + 1.2, sm[k][-1], marker=MRK[k], color=COL[k], ms=6, mec="white", mew=0.6, clip_on=False)
    ax.set_yscale("log")
    ax.set_xlim(0, n)
    ax.set_ylim(1.5e-6, 1.5e-4)
    ax.grid(True)
    ax.set_xlabel("시간 [ms]")
    ax.set_ylabel("우측 대비 $C_{right}$")
    _fix_log_axis(ax.yaxis, ax.get_ylim())
    sup = fig.suptitle("", x=0.07, ha="left", fontsize=11)
    frames = []
    for t in range(n):
        for k in names:
            ims[k].set_data(np.log10(cum[k][t].numpy() + 1e-10))
            lines[k].set_data(tt[: t + 1], sm[k][: t + 1])
        sup.set_text(f"Fig 6. 폐루프 200 ms (1 kHz, 지연 2 ms) — 누적 노출 영상, 노란 원: 대비 {planet_contrast:.0e} 행성     t = {t + 1:3d} ms")
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    os.makedirs(FIG, exist_ok=True)
    h, w = frames[0].shape[:2]
    frames = [f[: h // 2 * 2, : w // 2 * 2] for f in frames]
    imageio.mimsave(os.path.join(FIG, "fig6_closed_loop.mp4"), frames, fps=20, macro_block_size=2)
    imageio.mimsave(os.path.join(FIG, "fig6_closed_loop.gif"), [f[::2, ::2] for f in frames[::4]] + [frames[-1][::2, ::2]] * 10, duration=0.16, loop=0)
    imageio.imwrite(os.path.join(FIG, "fig6_last_frame.png"), frames[-1])
    print("saved fig6 movie")


if __name__ == "__main__":
    which = sys.argv[1:] or ["1", "2", "3", "4", "5", "6", "7"]
    for w in which:
        {"1": fig1, "2": fig2, "3": fig3, "4": fig4, "5": fig5, "6": fig6, "7": fig7}[w]()
