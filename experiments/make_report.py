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


BOIL_SETS = [("smooth", "main_smooth_seeds012.json", "_smooth", "measured law, smooth start (common.MEASURED_SMOOTH)", "실측 감쇠, 매끄러운 시작"),
             ("kink", "main_boil_seeds012.json", "_boil", "measured law (common.MEASURED)", "실측 감쇠, 꺾인 시작")]


def measured_boiling(agg_main, lat):
    """The main test repeated with the decay of single layers measured on sky (Guesalaga et al. 2014), in two versions.

    The measurement fixes the correlation for time lags of 0.1 s and longer, not within the 2-ms loop delay:
      kink   (common.MEASURED, `python -m src.evaluate main --boil`): AR(1), the paper's straight line down to zero lag;
      smooth (common.MEASURED_SMOOTH, `... --boil smooth`): same correlation after 0.1 s, flat at zero lag.
    Classical controllers are the same code (M1 re-tuned on validation episodes). Networks: as trained on MAIN, and after a
    900-step fine-tune on that atmosphere where such checkpoints exist (`*_boil`, `*_smooth`)."""
    chk = J("boiling_check.json") or {}
    sets = {}
    for key, fn, tag, chk_key, label in BOIL_SETS:
        d = J(fn)
        if d is None:
            continue
        agg = d["agg"]
        tuned = {n: agg[n + tag] for n in ORDER if n + tag in agg}
        best = {**{n: agg[n] for n in ORDER if n in agg}, **tuned}        # fine-tuned networks where they exist
        r = {}
        for ref in ("M5b", "M5a"):
            for other in ("M1", "M2", "ideal_pred", "LP", "LPH", "M3", "M4", "M5a", "M6"):
                if other in best and other != ref:
                    r[f"C_right_{other}_over_{ref}"] = best[other]["C_right"] / best[ref]["C_right"]
        sets[key] = {"label": label, "agg": agg, "best": best, "tuned": tuned, "ratios": r, "n": d["n_episodes"], "frames": d["frames_scored"],
                     "floor": (chk.get("delay_floor_test_episodes") or {}).get(chk_key),
                     "new": (chk.get("new_and_unpredictable_fraction_after_2_frames") or {}).get(chk_key)}
    if not sets:
        return None
    pct = lambda v: f"{100 * v:.1f} %" if v >= 1e-2 else (f"{100 * v:.2g} %" if v >= 1e-4 else f"{100 * v:.1g} %")
    sci = lambda v: (lambda ex: f"{v / 10 ** ex:.2f}e{ex}")(math.floor(math.log10(v)))
    cell = lambda a, bold=False: (lambda c: f"{'**' + c + '**' if bold else c} ({a['snr_3e-05']:.1f})")(sci(a["C_right"]))
    keys = list(sets)
    whole = chk.get("new_and_unpredictable_fraction_after_2_frames_whole_atmosphere") or {}
    wtag = {"smooth": BOIL_SETS[0][3], "kink": BOIL_SETS[1][3]}
    out = ["| C_right (괄호: 3e-5 행성의 SNR) | 메인 조건 | " + " | ".join(sets[k]["label"] for k in keys) + " |", "|:--|--:|" + "--:|" * len(keys)]
    if whole:
        out.append("| 2 ms 사이에 새로 생겨 예측할 수 없는 난류의 몫 | " + pct(whole["MAIN of this project"]) + " | " + " | ".join(pct(whole[wtag[k]]) for k in keys) + " |")
    for n in [k for k in ORDER if k not in ("M0", "M5c")]:
        out.append(f"| {NAME[n]} | {cell(agg_main[n], n == 'M5b')} | " + " | ".join(cell(sets[k]["best"][n], n == "M5b") for k in keys) + " |")
    fl = "exact_prediction_phase_plus_half_plane"
    main_floor = (chk.get("delay_floor_test_episodes") or {}).get("MAIN of this project")
    if main_floor and all(sets[k]["floor"] for k in keys):
        out.append(f"| 참고: 정답을 아는 반평면 예측기 (잡음 없음) | {sci(main_floor[fl]['C_right'])} | " + " | ".join(sci(sets[k]['floor'][fl]['C_right']) for k in keys) + " |")
    table = "\n".join(out)
    ft = ["| | " + " | ".join(f"{sets[k]['label']}: 미세조정 전 → 후" for k in keys) + " |", "|:--|" + "--:|" * len(keys)]
    for n in ("M3", "M4", "M5a", "M5b", "M6"):
        row = []
        for k in keys:
            a, t = sets[k]["agg"].get(n), sets[k]["tuned"].get(n)
            row.append(f"{sci(a['C_right'])} → {pm(t, 'C_right', '{:.2e}')}" if t else f"{sci(a['C_right'])} (미세조정 안 함)")
        ft.append(f"| {NAME[n]} | " + " | ".join(row) + " |")
    det = ["| 3e-5 행성 검출률 (SNR > 5) | 메인 조건 | " + " | ".join(sets[k]["label"] for k in keys) + " |", "|:--|--:|" + "--:|" * len(keys)]
    for n in ("M1", "M2", "ideal_pred", "LPH", "M5a", "M5b"):
        det.append(f"| {NAME[n]} | {100 * agg_main[n]['det5_3e-05']:.0f} % | " + " | ".join(f"{100 * sets[k]['best'][n]['det5_3e-05']:.0f} %" for k in keys) + " |")
    return {"what": measured_boiling.__doc__.split("\n")[0], "boil_rate_per_s": "0.365 + 0.157 * wind speed [m/s]  (Guesalaga et al. 2014)",
            "short_lag_models": chk.get("short_lag_models"),
            "new_and_unpredictable_fraction_after_2_frames": chk.get("new_and_unpredictable_fraction_after_2_frames"),
            "new_and_unpredictable_fraction_after_2_frames_whole_atmosphere": whole,
            "decay_rate_per_s_of_each_setting": chk.get("decay_rate_per_s_of_each_setting"),
            "settings": {k: {"label": v["label"], "n_test_episodes": v["n"], "frames_scored": v["frames"],
                             "fine_tuned_networks": sorted(v["tuned"]), "metrics": standard_rows(v["best"], lat),
                             "metrics_networks_as_trained_on_main": standard_rows({n: v["agg"][n] for n in v["tuned"]}, lat),
                             "ratios": v["ratios"], "delay_floor_test_episodes": v["floor"]} for k, v in sets.items()},
            "markdown_table": table, "markdown_finetune": "\n".join(ft), "markdown_detection": "\n".join(det)}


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
    mb = measured_boiling(agg, lat) if mode != "cp2" else None
    if mb:
        out["measured_boiling"] = mb
        print(mb["markdown_table"], "\n")
        print(mb["markdown_finetune"], "\n")
        print(mb["markdown_detection"], "\n")
        for k, v in mb["settings"].items():
            print(k, {kk: round(vv, 2) for kk, vv in v["ratios"].items()}, "\n")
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
