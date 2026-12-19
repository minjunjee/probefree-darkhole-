"""Assemble the checkpoint tables (Markdown + JSON) and results_summary.json from the result files.

    python experiments/make_report.py cp2        # seed-0 table           -> reports/checkpoint2.json
    python experiments/make_report.py cp3        # 3-seed table + sweeps  -> reports/checkpoint3.json  (cp4: same content, final)
    python experiments/make_report.py summary    # everything             -> results/results_summary.json
"""
from __future__ import annotations

import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, REP = os.path.join(ROOT, "results"), os.path.join(ROOT, "reports")
ORDER = ["M0", "M1", "M2", "ideal_pred", "LP", "LPH", "M3", "M4", "M5a", "M5b", "M6", "M5c"]
NAME = {"M0": "M0 보정 없음", "M1": "M1 적분 제어기", "M2": "M2 위상 오라클 (지연 0)", "ideal_pred": "참고: 이상적 위상 예측기",
        "LP": "비교: LP 선형 예측 (AI 없음, 위상만)", "LPH": "비교: LPH 선형 예측 + 반평면 (AI 없음)",
        "M3": "M3 AI-위상 MSE", "M4": "M4 AI-전방향 DH", "M5a": "M5a AI-반평면 (동공 밝기)",
        "M5b": "**M5b AI-반평면 (초점면, 제안)**", "M6": "M6 AI-반평면 (기울기만)",
        "M5c": "보너스 M5c: 2단계 초점면 전용 (1단계 = M3)"}


def J(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def latency_ms():
    lat = J("latency.json") or {}
    # median per-step time of the CUDA-graph path (the mean also contains waits for other jobs sharing the GPU)
    ms = {k: v["cuda_graph"].get("ms_event_p50", v["cuda_graph"]["ms_cuda_event"]) for k, v in lat.items()
          if isinstance(v, dict) and "cuda_graph" in v}
    if "M5c" in ms and "M3" in ms:          # two networks run one after the other: first stage (M3) + second stage
        ms["M5c"] = ms["M5c"] + ms["M3"]
    return ms


def pm(a, key, fmt):
    """Value with the seed standard deviation; contrasts as (4.55 ± 0.06)e-6."""
    v, sd = a[key], a.get(key + "_seedstd")
    if "e" in fmt:
        ex = math.floor(math.log10(abs(v))) if v else 0
        if sd is None:
            return f"{v / 10 ** ex:.2f}e{ex}"
        return f"({v / 10 ** ex:.2f} ± {sd / 10 ** ex:.2f})e{ex}"
    s = fmt.format(v).replace("-", "−")
    return s if sd is None else s + " ± " + fmt.format(sd)


def standard_rows(agg, lat):
    """The five standard metrics of the design document for every model."""
    rows = {}
    for n in [k for k in ORDER if k in agg]:
        a = agg[n]
        rows[n] = {"phase_rms_rad": a["phase_rms_rad"], "phase_rms_nm": a["phase_rms_nm"], "strehl": a["strehl"],
                   "C_right": a["C_right"], "C_left": a["C_left"], "C_right_throughput_normalised": a.get("C_right_norm"),
                   "exoplanet_snr_1e-4": a.get("snr_1e-04"), "exoplanet_snr_3e-5": a.get("snr_3e-05"),
                   "exoplanet_snr_1e-5": a.get("snr_1e-05"), "detect_frac_snr5_3e-5": a.get("det5_3e-05"),
                   "detect_frac_snr5_1e-5": a.get("det5_1e-05"), "false_alarm_frac_snr5_no_planet": a.get("false_alarm_snr5"),
                   "inference_ms": lat.get(n), "n_seeds": a.get("n_seeds", 1)}
        for k in ("C_right", "C_left", "phase_rms_rad", "snr_1e-04", "snr_3e-05"):
            if k + "_seedstd" in a:
                rows[n][k + "_seedstd"] = a[k + "_seedstd"]
    return rows


def md_table(agg, lat):
    out = ["| ID | Phase RMS (rad / nm) | Strehl | C_right | C_left | Exoplanet SNR (1e-4 / 3e-5) | Inference (ms) |",
           "|:--|--:|--:|--:|--:|--:|--:|"]
    for n in [k for k in ORDER if k in agg]:
        a = agg[n]
        inf = f"{lat[n]:.2f}" if n in lat else "해당 없음"
        cr = pm(a, 'C_right', '{:.2e}')
        out.append(f"| {NAME[n]} | {a['phase_rms_rad']:.3f} / {a['phase_rms_nm']:.0f} | {a['strehl']:.3f} | {'**' + cr + '**' if n == 'M5b' else cr} | "
                   f"{pm(a, 'C_left', '{:.2e}')} | {pm(a, 'snr_1e-04', '{:.1f}')} / {pm(a, 'snr_3e-05', '{:.1f}')} | {inf} |")
    return "\n".join(out)


def sweep_table(sw, group, models=("M1", "M2", "LP", "LPH", "M3", "M4", "M5a", "M5b", "M6"), metric="C_right"):
    if group not in sw:
        return ""
    keys = list(sw[group])
    models = list(models) + [m + "_ncpa" for m in models]
    ms = [m for m in models if m in sw[group][keys[0]]]
    out = ["| " + group + " | " + " | ".join(ms) + " |", "|:--|" + "--:|" * len(ms)]
    for k in keys:
        out.append(f"| {k} | " + " | ".join(pm(sw[group][k][m], metric, "{:.2e}") if m in sw[group][k] else "–" for m in ms) + " |")
    return "\n".join(out)


def ratios(agg):
    r = {}
    if "M5b" in agg:
        for other in ("M1", "M2", "M3", "M4", "M5a", "M6", "ideal_pred", "LP", "LPH"):
            if other in agg:
                r[f"C_right_{other}_over_M5b"] = agg[other]["C_right"] / agg["M5b"]["C_right"]
        r["M5b_left_over_right"] = agg["M5b"]["C_left"] / agg["M5b"]["C_right"]
    return r


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "summary"
    os.makedirs(REP, exist_ok=True)
    lat = latency_ms()
    name = {"cp2": "main_seeds0.json"}.get(mode, "main_seeds012.json")
    d = J(name) or J("main_seeds0.json")
    if d is None:
        raise SystemExit("run `python -m src.evaluate main` first")
    agg = d["agg"]
    table = md_table(agg, lat)
    print(table, "\n")
    out = {"n_test_episodes": d["n_episodes"], "frames_scored": d["frames_scored"], "metrics": standard_rows(agg, lat),
           "ratios": ratios(agg), "latency": J("latency.json"), "markdown_table": table}
    sw = J("sweeps.json")
    if mode != "cp2" and sw:
        out["sweeps_C_right"] = {g: {k: {m: {kk: vv for kk, vv in a.items() if kk in ("C_right", "C_right_seedstd", "C_left", "snr_3e-05")}
                                         for m, a in v.items()} for k, v in grp.items()} for g, grp in sw.items()}
        for g in sw:
            print(sweep_table(sw, g), "\n")
    if mode == "summary":
        e0, ut = J("exp0.json"), J("ut_results.json")
        out = {"title": "Probe-free predictive complex-field control for a single-DM half-plane dark hole",
               "main_regime": {k: d["cfg"][k] for k in ("D", "lam0", "r0_500", "n_phot", "h2", "frac_high", "alpha1", "alpha2", "delay", "dt")},
               "unit_tests": ut, "error_budget_main": e0["budget"].get("D4_1.65um_alpha_0.999_0.9999"),
               "error_budget_spec_alpha": e0["budget"].get("D4_1.65um_spec_alpha"), **out}
        json.dump(out, open(os.path.join(RES, "results_summary.json"), "w"), indent=1, ensure_ascii=False)
        print("wrote results/results_summary.json")
    else:
        json.dump({"checkpoint": int(mode[2]), **out}, open(os.path.join(REP, f"checkpoint{mode[2]}.json"), "w"), indent=1, ensure_ascii=False)
        print(f"wrote reports/checkpoint{mode[2]}.json")


if __name__ == "__main__":
    main()
