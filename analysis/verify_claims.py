#!/usr/bin/env python3
# durian-quant -- Copyright (C) 2026 Lin Ding Shan
# Licensed under the GNU Affero General Public License v3.0 or later.
# See LICENSE and NOTICE in the repository root.
"""
verify_claims.py -- recompute every quantitative claim in the paper
straight from the released CSVs, and print PASS/FAIL for each.

    python3 analysis/verify_claims.py

No dataset, no weights, no hardware needed. Pure arithmetic over
results/. If a number in the paper cannot be reproduced from the
released data, this script says so.
"""
import csv, json, os, sys, statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda *p: os.path.join(ROOT, "results", *p)

OK, BAD = 0, 0


def check(label, got, want, tol=None, fmt="{:.4f}"):
    """want may be a scalar, or a (lo, hi) tuple meaning 'inside this range'."""
    global OK, BAD
    if isinstance(want, tuple):
        good = want[0] - (tol or 0) <= got <= want[1] + (tol or 0)
        w = f"[{fmt.format(want[0])}, {fmt.format(want[1])}]"
    else:
        good = abs(got - want) <= (tol if tol is not None else 5e-4)
        w = fmt.format(want)
    OK, BAD = OK + good, BAD + (not good)
    print(f"  [{'PASS' if good else 'FAIL'}] {label:<52s} got {fmt.format(got):>10s}  paper {w}")


def load(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


MODELS = ["YOLO11n", "YOLOv8n", "DurianDet-s", "DurianDet-s-P2"]
EVALUABLE = ["leafhopper_damage", "Psyllid", "Algal", "Pink_disease",
             "Leaf_rot", "Phomopsis", "Root_disease"]
PX2 = {"leafhopper_damage": 38, "Psyllid": 45, "Algal": 255, "Pink_disease": 631,
       "Leaf_rot": 3815, "Phomopsis": 6080, "Root_disease": 54005}


# ---------------------------------------------------------------- Section IV
def sec_hardware():
    print("\n== Sec. IV  The hardware optimum is unanimous " + "=" * 26)
    rows = load(R("ort", "mlsys_results_cache.csv"))
    by = {}
    for r in rows:
        by.setdefault(r["label"], []).append(r)
    agg = {k: dict(ms=st.mean(float(x["lat_mean_ms"]) for x in v),
                   miss=st.mean(float(x["ll_cache_miss_rd"]) for x in v))
           for k, v in by.items()}

    sp, en, ms = [], [], []
    ab = load(R("litert", "results_AB.csv"))
    d = {(r["model"], r["format"]): r for r in ab}
    for m in MODELS:
        f, i = d[(m, "FP32")], d[(m, "INT8")]
        sp.append(float(f["lat_ms"]) / float(i["lat_ms"]))
        en.append(1 - float(i["j_img"]) / float(f["j_img"]))
    check("LiteRT INT8 speedup vs FP32 (min)", min(sp), (2.9, 2.95), 0.05, "{:.2f}")
    check("LiteRT INT8 speedup vs FP32 (max)", max(sp), (4.15, 4.25), 0.05, "{:.2f}")
    check("LiteRT INT8 energy saving (min)", min(en), (0.74, 0.75), 0.01, "{:.1%}")
    check("LiteRT INT8 energy saving (max)", max(en), (0.81, 0.83), 0.01, "{:.1%}")

    for tag, base, q in [("YOLO11n", "yolo11n_tfl_fp32", "yolo11n_tfl_int8"),
                         ("YOLOv8n", "yolov8n_tfl_fp32", "yolov8n_tfl_int8")]:
        red = 1 - agg[q]["miss"] / agg[base]["miss"]
        check(f"LiteRT INT8 LLC-miss reduction, {tag}", red, (0.80, 0.82), 0.01, "{:.1%}")

    for tag, base, q in [("YOLO11n", "yolo11n_ort_int8", "yolo11n_tfl_int8"),
                         ("YOLOv8n", "yolov8n_ort_int8", "yolov8n_tfl_int8")]:
        check(f"LiteRT/ORT INT8 speed ratio, {tag}",
              agg[base]["ms"] / agg[q]["ms"], (3.9, 6.2), 0.05, "{:.2f}")

    # ORT INT8 raises absolute misses on all six models
    v4 = load(R("ort", "mlsys_results_v4.csv"))
    q2 = load(R("ort", "mlsys_results_quant2.csv"))
    fp32 = {}
    for r in v4:
        fp32.setdefault(r["model"], []).append(float(r["ll_cache_miss_rd"]))
    int8 = {}
    for r in q2:
        if r["model"].endswith("_int8"):
            int8.setdefault(r["model"][:-5], []).append(float(r["ll_cache_miss_rd"]))
    incs = [st.mean(int8[m]) / st.mean(fp32[m]) - 1 for m in fp32 if m in int8]
    check("ORT INT8 abs. LLC miss increase (min)", min(incs), (0.21, 0.22), 0.01, "{:.1%}")
    check("ORT INT8 abs. LLC miss increase (max)", max(incs), (0.48, 0.50), 0.01, "{:.1%}")
    check("ORT INT8 abs. LLC miss increase (mean)", st.mean(incs), (0.36, 0.38), 0.01, "{:.1%}")

    # FP32 miss-rate ranking claim
    rate = {m: st.mean(float(r["miss_rate_%"]) for r in v4 if r["model"] == m)
            for m in {r["model"] for r in v4}}
    top = max(rate, key=rate.get)
    print(f"  [INFO] highest FP32 miss rate: {top} at {rate[top]:.1f}% "
          f"(paper: DurianDet-s-P2, 10.3%)")


# ----------------------------------------------------------------- Section V
def sec_selective():
    print("\n== Sec. V  The failure is class-selective " + "=" * 30)
    pc = load(R("litert", "perclass_all.csv"))

    def mean7(model, fmt, col):
        v = [float(r[col]) for r in pc
             if r["model"] == model and r["format"] == fmt and r["cls"] in EVALUABLE]
        return st.mean(v)

    # YOLO11n headline
    f, i = mean7("YOLO11n", "FP32", "ap5095"), mean7("YOLO11n", "INT8", "ap5095")
    check("YOLO11n 7-class mAP50-95, FP32", f, 0.355, 0.001, "{:.3f}")
    check("YOLO11n 7-class mAP50-95, INT8", i, 0.226, 0.001, "{:.3f}")
    check("YOLO11n aggregate drop", 1 - i / f, 0.365, 0.003, "{:.1%}")

    g = lambda m, fm, c, col: float([r for r in pc if r["model"] == m
                                     and r["format"] == fm and r["cls"] == c][0][col])
    pf, pi = g("YOLO11n", "FP32", "Psyllid", "ap5095"), g("YOLO11n", "INT8", "Psyllid", "ap5095")
    check("YOLO11n Psyllid AP50-95 drop", 1 - pi / pf, 0.715, 0.003, "{:.1%}")
    check("  -> understatement ratio", (1 - pi / pf) / (1 - i / f), 1.96, 0.02, "{:.2f}")

    ratios = []
    for m in MODELS:
        a, b = mean7(m, "FP32", "ap5095"), mean7(m, "INT8", "ap5095")
        c, dd = g(m, "FP32", "Psyllid", "ap5095"), g(m, "INT8", "Psyllid", "ap5095")
        ratios.append((1 - dd / c) / (1 - b / a))
    check("understatement ratio across 4 models (min)", min(ratios), 1.45, 0.02, "{:.2f}")
    check("understatement ratio across 4 models (max)", max(ratios), 1.96, 0.02, "{:.2f}")

    # exactly one class below the AP50 bound of 0.15 under INT8, none otherwise
    for fmt, want in [("FP32", 0), ("w8a32", 0), ("INT8", 1)]:
        n = [sum(1 for c in EVALUABLE if g(m, fmt, c, "ap50") < 0.15) for m in MODELS]
        ok = all(x == want for x in n)
        globals()["OK"] = globals()["OK"] + ok
        globals()["BAD"] = globals()["BAD"] + (not ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] classes below AP50 0.15, {fmt:<6s}"
              f"{'':<28s} got {n}  paper [{want}]*4")

    # Psyllid AP50 range under INT8
    ps = [g(m, "INT8", "Psyllid", "ap50") for m in MODELS]
    check("Psyllid INT8 AP50 (min)", min(ps), 0.081, 0.001, "{:.3f}")
    check("Psyllid INT8 AP50 (max)", max(ps), 0.112, 0.001, "{:.3f}")
    drops = [1 - g(m, "INT8", "Psyllid", "ap50") / g(m, "FP32", "Psyllid", "ap50") for m in MODELS]
    check("Psyllid AP50 drop (min)", min(drops), (0.57, 0.59), 0.01, "{:.1%}")
    check("Psyllid AP50 drop (max)", max(drops), (0.68, 0.69), 0.01, "{:.1%}")

    # threshold-free evidence
    wp = load(R("litert", "p1b_workingpoints.csv"))
    w = {(r["model"], r["format"]): r for r in wp if r["cls"] == "Psyllid"}
    rmax_f = [float(w[(m, "FP32")]["recall_max"]) for m in MODELS]
    rmax_i = [float(w[(m, "INT8")]["recall_max"]) for m in MODELS]
    rmax_w = [float(w[(m, "w8a32")]["recall_max"]) for m in MODELS]
    check("Psyllid R_max FP32 (min)", min(rmax_f), 0.539, 0.002, "{:.3f}")
    check("Psyllid R_max FP32 (max)", max(rmax_f), 0.700, 0.002, "{:.3f}")
    check("Psyllid R_max INT8 (min)", min(rmax_i), 0.325, 0.002, "{:.3f}")
    check("Psyllid R_max INT8 (max)", max(rmax_i), 0.393, 0.002, "{:.3f}")
    dr = [1 - rmax_i[k] / rmax_f[k] for k in range(4)]
    check("R_max drop under INT8 (min)", min(dr), (0.32, 0.34), 0.01, "{:.1%}")
    check("R_max drop under INT8 (max)", max(dr), (0.43, 0.45), 0.01, "{:.1%}")
    dw = [rmax_w[k] / rmax_f[k] - 1 for k in range(4)]
    check("w8a32 R_max deviation (min)", min(dw), (-0.023, -0.021), 0.002, "{:+.1%}")
    check("w8a32 R_max deviation (max)", max(dw), (0.018, 0.020), 0.002, "{:+.1%}")

    pf_ = [float(w[(m, "FP32")]["prec_at_bound"]) for m in MODELS]
    pi_ = [float(w[(m, "INT8")]["prec_at_bound"]) for m in MODELS]
    check("p@R0.2 FP32 (min)", min(pf_), 0.567, 0.002, "{:.3f}")
    check("p@R0.2 FP32 (max)", max(pf_), 0.659, 0.002, "{:.3f}")
    check("p@R0.2 INT8 (min)", min(pi_), 0.095, 0.002, "{:.3f}")
    check("p@R0.2 INT8 (max)", max(pi_), 0.250, 0.002, "{:.3f}")
    fa_i = [(1 - p) / p for p in pi_]
    fa_f = [(1 - p) / p for p in pf_]
    check("false alarms per TP at R=0.2, INT8 (min)", min(fa_i), (2.9, 3.1), 0.1, "{:.1f}")
    check("false alarms per TP at R=0.2, INT8 (max)", max(fa_i), (9.4, 9.6), 0.1, "{:.1f}")
    check("false alarms per TP at R=0.2, FP32 (min)", min(fa_f), (0.5, 0.55), 0.05, "{:.1f}")
    check("false alarms per TP at R=0.2, FP32 (max)", max(fa_f), (0.75, 0.80), 0.05, "{:.1f}")

    # withdrawn claim: leafhopper never crosses at its own operating point
    lh = {(r["model"], r["format"]): r for r in wp if r["cls"] == "leafhopper_damage"}
    lr = [float(lh[(m, "INT8")]["maxf1_recall"]) for m in MODELS]
    check("leafhopper INT8 own-max-F1 recall (min)", min(lr), 0.476, 0.002, "{:.3f}")
    check("leafhopper INT8 own-max-F1 recall (max)", max(lr), 0.571, 0.002, "{:.3f}")


# ---------------------------------------------------------------- Section VI
def sec_margin():
    print("\n== Sec. VI  Margin, not size " + "=" * 43)
    pc = load(R("litert", "perclass_all.csv"))
    g = lambda m, fm, c, col: float([r for r in pc if r["model"] == m
                                     and r["format"] == fm and r["cls"] == c][0][col])
    for m in MODELS:
        d = sorted(((c, 1 - g(m, "INT8", c, "ap50") / g(m, "FP32", c, "ap50"))
                    for c in EVALUABLE), key=lambda t: t[1])
        order = [c for c, _ in d]
        lh_rank = order.index("leafhopper_damage") + 1
        ps_rank = order.index("Psyllid") + 1
        dd = dict(d)
        ok = (ps_rank == 7)
        globals()["OK"] = globals()["OK"] + ok
        globals()["BAD"] = globals()["BAD"] + (not ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {m:<16s} leafhopper rank {lh_rank}/7 "
              f"({dd['leafhopper_damage']:.1%})  Psyllid rank {ps_rank}/7 "
              f"({dd['Psyllid']:.1%})   paper: Psyllid 7/7")
    # Psyllid is the lowest FP32 AP50 class on every model
    for m in MODELS:
        lo = min(EVALUABLE, key=lambda c: g(m, "FP32", c, "ap50"))
        ok = lo == "Psyllid"
        globals()["OK"] = globals()["OK"] + ok
        globals()["BAD"] = globals()["BAD"] + (not ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {m:<16s} lowest FP32 AP50 class = {lo}")


# --------------------------------------------------------------- Section VII
def sec_ladder():
    print("\n== Sec. VII  Activation-width ladder " + "=" * 35)
    ab = load(R("litert", "results_AB.csv"))
    d = {(r["model"], r["format"]): r for r in ab}
    lat, en, ap50, ap5095, mp = [], [], [], [], []
    for m in MODELS:
        f, w = d[(m, "FP32")], d[(m, "w8a32")]
        lat.append(1 - float(w["lat_ms"]) / float(f["lat_ms"]))
        en.append(1 - float(w["j_img"]) / float(f["j_img"]))
        ap50.append(float(w["psyllid_ap50"]) / float(f["psyllid_ap50"]))
        ap5095.append(float(w["psyllid_ap5095"]) / float(f["psyllid_ap5095"]))
        mp.append(float(w["overall_ap5095"]) / float(f["overall_ap5095"]))
    check("w8a32 latency reduction (min)", min(lat), (0.009, 0.011), 0.002, "{:.1%}")
    check("w8a32 latency reduction (max)", max(lat), (0.192, 0.194), 0.002, "{:.1%}")
    check("w8a32 energy reduction (min)", min(en), (0.19, 0.20), 0.005, "{:.1%}")
    check("w8a32 energy reduction (max)", max(en), (0.34, 0.35), 0.005, "{:.1%}")
    check("w8a32 retains Psyllid AP50 (min)", min(ap50), (0.94, 0.95), 0.005, "{:.1%}")
    check("w8a32 retains Psyllid AP50 (max)", max(ap50), (1.00, 1.005), 0.005, "{:.1%}")
    check("w8a32 retains Psyllid AP50-95 (min)", min(ap5095), (0.92, 0.93), 0.005, "{:.1%}")
    check("w8a32 retains Psyllid AP50-95 (max)", max(ap5095), (0.96, 0.97), 0.005, "{:.1%}")
    check("w8a32 retains overall mAP50-95 (min)", min(mp), (0.97, 0.98), 0.005, "{:.1%}")
    check("w8a32 retains overall mAP50-95 (max)", max(mp), (0.98, 0.99), 0.005, "{:.1%}")

    slow = [float(d[(m, "w8a16")]["lat_ms"]) / float(d[(m, "FP32")]["lat_ms"]) for m in MODELS]
    check("w8a16 slowdown vs FP32 (min)", min(slow), (20.7, 20.9), 0.1, "{:.1f}")
    check("w8a16 slowdown vs FP32 (max)", max(slow), (23.4, 23.6), 0.1, "{:.1f}")
    pw16 = [float(d[(m, "w8a16")]["power_w"]) for m in MODELS]
    pw32 = [float(d[(m, "FP32")]["power_w"]) for m in MODELS]
    pw8 = [float(d[(m, "INT8")]["power_w"]) for m in MODELS]
    check("w8a16 power (min)", min(pw16), 5.93, 0.01, "{:.2f}")
    check("w8a16 power (max)", max(pw16), 6.03, 0.01, "{:.2f}")
    check("FP32 power (min)", min(pw32), 10.86, 0.01, "{:.2f}")
    check("FP32 power (max)", max(pw32), 11.70, 0.01, "{:.2f}")
    check("INT8 power (min)", min(pw8), 8.02, 0.01, "{:.2f}")
    check("INT8 power (max)", max(pw8), 9.26, 0.01, "{:.2f}")

    # P2 head at FP32: coverage improves too
    wp = load(R("litert", "p1b_workingpoints.csv"))
    w = {(r["model"], r["format"]): r for r in wp if r["cls"] == "Psyllid"}
    r_s = float(w[("DurianDet-s", "FP32")]["recall_max"])
    r_p = float(w[("DurianDet-s-P2", "FP32")]["recall_max"])
    check("P2 head raises FP32 R_max", r_p / r_s - 1, (0.24, 0.26), 0.01, "{:+.1%}")


# -------------------------------------------------------------- Sec. III/VIII
def sec_training_and_thermal():
    print("\n== Sec. III & IV  Training sanity check and thermal " + "=" * 20)
    ref = {"yolo11n_baseline": 0.395, "yolov8n_baseline": 0.373, "yolo11s_baseline": 0.470}
    for stem, r in ref.items():
        rows = load(R("training", f"{stem}_coco_results.csv"))
        k = [x for x in rows[0] if "mAP50-95(B)" in x][0]
        got = float(rows[-1][k])
        check(f"COCO mAP50-95 / reference, {stem.split('_')[0]}", got / r, (0.895, 0.925), 0.01, "{:.1%}")

    th = [{k: float(v) for k, v in r.items()} for r in load(R("thermal", "thermal_profile.csv"))]
    check("thermal: samples", len(th), (7500, 7600), 60, "{:.0f}")
    check("thermal: peak temp", max(x["temp_c"] for x in th), 77.9, 0.05, "{:.1f}")
    check("thermal: min CPU freq (MHz)", min(x["freq_mhz"] for x in th), 2400, 0.5, "{:.0f}")
    n_low = sum(1 for x in th if x["freq_mhz"] < 2400)
    check("thermal: samples below 2400 MHz", n_low, 0, 0, "{:.0f}")
    # the contaminated-phase disclosure in Sec. IV
    late = [x["lat_ms"] for x in th if x["t_s"] >= 1690]
    early = [x["lat_ms"] for x in th if x["t_s"] < 1662]
    check("thermal: latency, concurrent phase (ms)", st.mean(early), (232, 234), 1.0, "{:.1f}")
    check("thermal: latency, solo phase (ms)", st.mean(late), (115.5, 117), 0.8, "{:.1f}")


def main():
    print("=" * 78)
    print("  Recomputing every quantitative claim in the paper from results/*.csv")
    print("=" * 78)
    sec_hardware()
    sec_selective()
    sec_margin()
    sec_ladder()
    sec_training_and_thermal()
    print("\n" + "=" * 78)
    print(f"  {OK} passed, {BAD} failed")
    print("=" * 78)
    sys.exit(1 if BAD else 0)


if __name__ == "__main__":
    main()
