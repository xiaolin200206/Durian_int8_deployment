"""
analyze.py - turn results/summary.csv and results/per_class.csv into the paper's tables.

All comparisons are paired: every quantised artefact is compared with the FP32
export of the SAME trained model (same seed), then summarised over seeds as
mean and SD. Classes with fewer than MIN_GT ground-truth boxes (AP) or MIN_IMG
present images (operating point) in a set are marked "insufficient", not dropped.

Outputs (results/tables/):
  T1_map.csv            mAP50 and mAP50:95 per model x format x set (mean, SD over seeds)
  T2_damage.csv         FP32 minus format, absolute and relative, per model x format x set
  T3_class_damage.csv   per-class AP50 damage (absolute and relative), per model x format x set
  T4_operating.csv      per-class image-level recall and false alarm at conf 0.25, change vs FP32
  T5_shrink.csv         damage at content scale 0.5 against full scale (if *_s050 sets exist)
  T6_admissible.csv     admissibility rule per model x format x set (latency if available)
  summary.md            a readable digest of the above

Usage:
  python analyze.py --results results [--latency results/latency_server.csv]
      [--recall-tol 0.05] [--map-tol 0.02]
"""
import argparse, csv, os
from collections import defaultdict

import numpy as np

MIN_GT, MIN_IMG = 30, 30
FMT_ORDER = ["fp32", "fp16", "dyn", "spt", "spc", "spch", "spt_full"]


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def msd(v):
    v = [x for x in v if x is not None]
    if not v:
        return None, None, 0
    a = np.array(v, float)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0, len(a)


def write(path, rows):
    if not rows:
        return
    keys = list(rows[0])
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def r4(x):
    return None if x is None else round(x, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--latency", default=None)
    ap.add_argument("--recall-tol", type=float, default=0.05)
    ap.add_argument("--map-tol", type=float, default=0.02)
    a = ap.parse_args()
    out = os.path.join(a.results, "tables")
    os.makedirs(out, exist_ok=True)

    S = list(csv.DictReader(open(os.path.join(a.results, "summary.csv"))))
    C = list(csv.DictReader(open(os.path.join(a.results, "per_class.csv"))))
    models = sorted({r["model"] for r in S})
    sets = sorted({r["set"] for r in S}, key=lambda s: (s.endswith("_s050"), s))
    fmts = [f for f in FMT_ORDER if f in {r["format"] for r in S}]

    smap = {(r["model"], int(r["seed"]), r["format"], r["set"]): r for r in S}
    cmap = {(r["model"], int(r["seed"]), r["format"], r["set"], r["cls"]): r for r in C}
    seeds = defaultdict(set)
    for (m, s, f, st) in smap:
        seeds[m].add(s)
    classes = sorted({r["cls"] for r in C})

    # ---- T1, T2
    T1, T2 = [], []
    for m in models:
        for st in sets:
            for f in fmts:
                v50 = [fnum(smap[(m, s, f, st)]["mAP50"]) for s in seeds[m] if (m, s, f, st) in smap]
                v95 = [fnum(smap[(m, s, f, st)]["mAP50_95"]) for s in seeds[m] if (m, s, f, st) in smap]
                mu, sd, n = msd(v50)
                mu95, sd95, _ = msd(v95)
                if n:
                    T1.append(dict(model=m, set=st, format=f, seeds=n, mAP50=r4(mu), sd=r4(sd),
                                   mAP50_95=r4(mu95), sd_95=r4(sd95)))
                if f == "fp32":
                    continue
                ab, rel = [], []
                for s in seeds[m]:
                    k0, k1 = (m, s, "fp32", st), (m, s, f, st)
                    if k0 in smap and k1 in smap:
                        x0, x1 = fnum(smap[k0]["mAP50"]), fnum(smap[k1]["mAP50"])
                        ab.append(x0 - x1)
                        rel.append((x0 - x1) / x0 if x0 else None)
                mu, sd, n = msd(ab)
                mr, sr, _ = msd(rel)
                if n:
                    T2.append(dict(model=m, set=st, format=f, seeds=n, abs_damage=r4(mu), abs_sd=r4(sd),
                                   rel_damage=r4(mr), rel_sd=r4(sr)))
    write(os.path.join(out, "T1_map.csv"), T1)
    write(os.path.join(out, "T2_damage.csv"), T2)

    # ---- T3, T4
    T3, T4 = [], []
    for m in models:
        for st in sets:
            for f in fmts:
                if f == "fp32":
                    continue
                for c in classes:
                    ab, rel, rec_d, fa_d, ngt, nimg, ap0 = [], [], [], [], [], [], []
                    for s in seeds[m]:
                        k0, k1 = (m, s, "fp32", st, c), (m, s, f, st, c)
                        if k0 not in cmap or k1 not in cmap:
                            continue
                        r0, r1 = cmap[k0], cmap[k1]
                        ngt.append(int(r0["n_gt"]))
                        nimg.append(int(r0["img_present"]))
                        x0, x1 = fnum(r0["AP50"]), fnum(r1["AP50"])
                        if x0 is not None and x1 is not None:
                            ap0.append(x0)
                            ab.append(x0 - x1)
                            rel.append((x0 - x1) / x0 if x0 > 0 else None)
                        y0, y1 = fnum(r0["img_recall_at_0.25"]), fnum(r1["img_recall_at_0.25"])
                        if y0 is not None and y1 is not None:
                            rec_d.append(y0 - y1)
                        z0, z1 = fnum(r0["img_false_alarm_at_0.25"]), fnum(r1["img_false_alarm_at_0.25"])
                        if z0 is not None and z1 is not None:
                            fa_d.append(z1 - z0)
                    if not ngt:
                        continue
                    flag_ap = "insufficient" if max(ngt) < MIN_GT else ""
                    flag_op = "insufficient" if max(nimg) < MIN_IMG else ""
                    mu, sd, n = msd(ab)
                    mr, sr, _ = msd(rel)
                    m0, _, _ = msd(ap0)
                    T3.append(dict(model=m, set=st, format=f, cls=c, n_gt=max(ngt), fp32_AP50=r4(m0),
                                   abs_damage=r4(mu), abs_sd=r4(sd), rel_damage=r4(mr), rel_sd=r4(sr),
                                   flag=flag_ap))
                    rm, rs, _ = msd(rec_d)
                    fm, fs, _ = msd(fa_d)
                    T4.append(dict(model=m, set=st, format=f, cls=c, img_present=max(nimg),
                                   recall_drop=r4(rm), recall_drop_sd=r4(rs),
                                   false_alarm_rise=r4(fm), false_alarm_rise_sd=r4(fs), flag=flag_op))
    write(os.path.join(out, "T3_class_damage.csv"), T3)
    write(os.path.join(out, "T4_operating.csv"), T4)

    # ---- T5 shrink
    T5 = []
    t3 = {(r["model"], r["set"], r["format"], r["cls"]): r for r in T3}
    t2 = {(r["model"], r["set"], r["format"]): r for r in T2}
    for (m, st, f), r in t2.items():
        if not st.endswith("_s050"):
            continue
        base = st[:-5]
        if (m, base, f) in t2:
            T5.append(dict(model=m, set=base, format=f, level="mAP50",
                           rel_damage_full=t2[(m, base, f)]["rel_damage"], rel_damage_s050=r["rel_damage"],
                           abs_damage_full=t2[(m, base, f)]["abs_damage"], abs_damage_s050=r["abs_damage"]))
    for (m, st, f, c), r in t3.items():
        if not st.endswith("_s050"):
            continue
        base = st[:-5]
        if (m, base, f, c) in t3:
            b = t3[(m, base, f, c)]
            T5.append(dict(model=m, set=base, format=f, level=c,
                           rel_damage_full=b["rel_damage"], rel_damage_s050=r["rel_damage"],
                           abs_damage_full=b["abs_damage"], abs_damage_s050=r["abs_damage"]))
    write(os.path.join(out, "T5_shrink.csv"), T5)

    # ---- T6 admissibility
    lat = {}
    if a.latency and os.path.exists(a.latency):
        L = list(csv.DictReader(open(a.latency)))
        acc = defaultdict(list)
        for r in L:
            acc[(r["model"], r["format"])].append(float(r["median_ms"]))
        lat = {k: float(np.median(v)) for k, v in acc.items()}
    T6 = []
    t4 = defaultdict(list)
    for r in T4:
        t4[(r["model"], r["set"], r["format"])].append(r)
    for (m, st, f), r in t2.items():
        if st.endswith("_s050"):
            continue
        rows = [x for x in t4[(m, st, f)] if not x["flag"] and x["recall_drop"] is not None]
        worst = max((x["recall_drop"] for x in rows), default=None)
        worst_cls = max(rows, key=lambda x: x["recall_drop"])["cls"] if rows else ""
        ok_rec = None if worst is None else worst <= a.recall_tol  # None: no class large enough
        ok_map = r["abs_damage"] is not None and r["abs_damage"] <= a.map_tol
        l0, l1 = lat.get((m, "fp32")), lat.get((m, f))
        faster = None if (l0 is None or l1 is None) else (l1 < l0)
        T6.append(dict(model=m, set=st, format=f, map_drop=r["abs_damage"], ok_map=ok_map,
                       worst_recall_drop=r4(worst), worst_class=worst_cls, ok_recall=ok_rec,
                       latency_ms=r4(l1), fp32_latency_ms=r4(l0), faster_than_fp32=faster,
                       admissible=(None if ok_rec is None else
                                   (ok_map and ok_rec and (faster is not False)))))
    write(os.path.join(out, "T6_admissible.csv"), T6)

    # ---- digest
    with open(os.path.join(out, "summary.md"), "w") as fh:
        fh.write(f"# Results digest\n\nTolerances: recall drop <= {a.recall_tol}, mAP50 drop <= "
                 f"{a.map_tol}; classes with < {MIN_GT} boxes / < {MIN_IMG} images flagged.\n\n")
        fh.write("## mAP50 damage vs FP32 (mean over seeds; relative in brackets)\n\n")
        for st in [s for s in sets if not s.endswith("_s050")]:
            fh.write(f"### {st}\n\n| model | " + " | ".join(f for f in fmts if f != "fp32") + " |\n")
            fh.write("|---|" + "---|" * (len(fmts) - 1) + "\n")
            for m in models:
                cells = []
                for f in fmts:
                    if f == "fp32":
                        continue
                    r = t2.get((m, st, f))
                    cells.append("" if not r else f"{r['abs_damage']:+.3f} ({r['rel_damage']:+.1%})")
                fh.write(f"| {m} | " + " | ".join(cells) + " |\n")
            fh.write("\n")
        fh.write("## Largest per-class relative damage (spt), sufficient classes only\n\n")
        for st in [s for s in sets if not s.endswith("_s050")]:
            rows = [r for r in T3 if r["set"] == st and r["format"] == "spt" and not r["flag"]
                    and r["rel_damage"] is not None]
            rows.sort(key=lambda r: -r["rel_damage"])
            fh.write(f"- {st}: " + "; ".join(f"{r['model']} {r['cls']} {r['rel_damage']:+.1%}"
                                              for r in rows[:5]) + "\n")
    print(f"tables written to {out}/")
    print(open(os.path.join(out, "summary.md")).read())


if __name__ == "__main__":
    main()
