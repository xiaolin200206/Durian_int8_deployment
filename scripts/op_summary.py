"""
op_summary.py - paired damage of the operator-exclusion variants, and how much of the
spt loss each variant recovers. Reads results/summary.csv; writes
results/op_exclusion_summary.csv and prints a table.
  recovered = (damage_spt - damage_variant) / damage_spt   (only when damage_spt > 0.005)
"""
import csv, os, sys
from collections import defaultdict
import numpy as np

res = sys.argv[1] if len(sys.argv) > 1 else "results"
S = list(csv.DictReader(open(os.path.join(res, "summary.csv"))))
m = {(r["model"], int(r["seed"]), r["format"], r["set"]): float(r["mAP50"]) for r in S}
fmts = ["spt", "spch", "x_convonly", "x_nosilu", "x_noattn", "x_noconcat", "x_nohead", "x_nostem"]
rows = []
for model in sorted({k[0] for k in m}):
    for st in ["val", "test", "sabah", "bentong"]:
        seeds = sorted({k[1] for k in m if k[0] == model and k[2] == "x_convonly" and k[3] == st})
        if not seeds:
            continue
        dmg = {}
        for f in fmts:
            d = [m[(model, s, "fp32", st)] - m[(model, s, f, st)] for s in seeds
                 if (model, s, f, st) in m and (model, s, "fp32", st) in m]
            if d:
                dmg[f] = (float(np.mean(d)), float(np.std(d, ddof=1)) if len(d) > 1 else 0.0)
        base = dmg.get("spt", (None,))[0]
        for f, (mu, sd) in dmg.items():
            rec = (base - mu) / base if base and base > 0.005 and f != "spt" else None
            rows.append(dict(model=model, set=st, format=f, seeds=len(seeds), damage=round(mu, 4),
                             sd=round(sd, 4), recovered_share_of_spt_loss=None if rec is None else round(rec, 3)))
with open(os.path.join(res, "op_exclusion_summary.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for model in sorted({r["model"] for r in rows}):
    print(f"\n{model}: damage (sd) / share of spt loss recovered")
    print("set      " + "  ".join(f"{f:>16}" for f in fmts))
    for st in ["val", "test", "sabah", "bentong"]:
        R = {r["format"]: r for r in rows if r["model"] == model and r["set"] == st}
        if not R:
            continue
        cells = []
        for f in fmts:
            r = R.get(f)
            if not r:
                cells.append(f"{'':>16}")
                continue
            rec = "" if r["recovered_share_of_spt_loss"] is None else f" {r['recovered_share_of_spt_loss']:+.0%}"
            cells.append(f"{r['damage']:+.3f}({r['sd']:.3f}){rec:>5}"[:16].rjust(16))
        print(f"{st:8} " + "  ".join(cells))
