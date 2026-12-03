"""
cluster_bootstrap.py - paired two-level bootstrap that respects the data's dependence.

Level 1 resamples training seeds; level 2 resamples CLUSTERS of evaluation images,
not single images:
  * Peninsula val/test: the capture group used to build the split (data_manifest.csv,
    column "group": camera-burst / video / near-duplicate groups)
  * Sabah and Bentong: the tree (file-name prefix such as o1t10 or p1t3)
Every cell (model x format x set) uses the same draws for a given (set, b), so FP32 and
quantised scores are paired and contrasts between cells (format x domain, format x
model size) are computed draw by draw.

Outputs (results/cluster_bootstrap/):
  damage_ci.csv          damage = mAP50(FP32) - mAP50(format), 95% percentile CI,
                         share of draws > 0 (a bootstrap proportion, not a p-value)
  contrast_domain.csv    damage(external site) - damage(Peninsula test)
  contrast_size.csv      damage(s or m) - damage(n)
  draws.npz              all draws

Usage:
  python cluster_bootstrap.py --results results --data-dir quant_v2_data \
      --manifest data_manifest.csv --sets test sabah bentong --boot 1000 --workers 14
"""
import argparse, csv, glob, json, os, re, sys, zlib
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score_all as S

MAIN_FORMATS = ["fp16", "dyn", "spt", "spc", "spch"]


def sseed(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode()) & 0xFFFFFFFF


def load_dets(path, n):
    z = np.load(path)
    idx = z["img_idx"]
    dets = [(z["boxes"][idx == i], z["cls"][idx == i], z["conf"][idx == i]) for i in range(n)]
    return dets, list(z["images"])


def cluster_ids(images, split, manifest):
    out = []
    for name in images:
        stem = os.path.splitext(name)[0]
        if split in manifest and stem in manifest[split]:
            out.append(manifest[split][stem])
        else:  # tree prefix for Sabah / Bentong, else the image itself
            m = re.match(r"([a-z]\d+t\d+)_", stem)
            out.append(m.group(1) if m else stem)
    return out


def cell(task):
    model, fmt, split, a = task["model"], task["format"], task["set"], task["args"]
    imgs, labs = S.list_set(a["data_dir"], split)
    n = len(imgs)
    gts = []
    for p, l in zip(imgs, labs):
        w, h = Image.open(p).size
        gts.append(S.load_labels(l, w, h))
    seeds = sorted(int(re.search(r"_s(\d+)_", os.path.basename(f)).group(1))
                   for f in glob.glob(os.path.join(a["results"], "dets", f"{model}_s*_{fmt}__{split}.npz")))
    pairs = {}
    names = None
    for s in seeds:
        q, qi = load_dets(os.path.join(a["results"], "dets", f"{model}_s{s}_{fmt}__{split}.npz"), n)
        r, ri = load_dets(os.path.join(a["results"], "dets", f"{model}_s{s}_fp32__{split}.npz"), n)
        if qi != ri or qi != [os.path.basename(p) for p in imgs]:
            raise RuntimeError(f"image order mismatch {model} s{s} {fmt} {split}")
        pairs[s] = (q, r)
        names = qi
    cl = cluster_ids(names, split, task["manifest"])
    uniq = sorted(set(cl))
    members = {c: [i for i, x in enumerate(cl) if x == c] for c in uniq}

    def dmg(s, idx):
        q, r = pairs[s]
        g = [gts[i] for i in idx]
        return S.evaluate([r[i] for i in idx], g)[1][0] - S.evaluate([q[i] for i in idx], g)[1][0]

    point = float(np.mean([dmg(s, range(n)) for s in seeds]))
    draws = np.empty(a["boot"])
    for b in range(a["boot"]):
        picked = np.random.default_rng(sseed("seed", b)).choice(seeds, size=len(seeds))
        vals = []
        for occ, s in enumerate(picked):
            # same cluster draw for every model and format at this (set, b, occurrence)
            rng = np.random.default_rng(sseed("cluster", split, b, occ))
            cs = rng.choice(len(uniq), size=len(uniq))
            idx = [i for c in cs for i in members[uniq[c]]]
            vals.append(dmg(int(s), idx))
        draws[b] = np.mean(vals)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return dict(model=model, format=fmt, set=split, n_seeds=len(seeds), n_images=n,
                n_clusters=len(uniq), point_damage=point, ci_low=float(lo), ci_high=float(hi),
                share_draws_gt_0=float(np.mean(draws > 0))), draws


def write(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--data-dir", default="quant_v2_data")
    ap.add_argument("--manifest", default="data_manifest.csv")
    ap.add_argument("--sets", nargs="+", default=["test", "sabah", "bentong"])
    ap.add_argument("--models", nargs="+", default=["yolo11n", "yolo11s", "yolo11m"])
    ap.add_argument("--formats", nargs="+", default=MAIN_FORMATS)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(a.results, "cluster_bootstrap")
    os.makedirs(out, exist_ok=True)

    manifest = defaultdict(dict)
    if os.path.exists(a.manifest):
        for r in csv.DictReader(open(a.manifest, newline="")):
            stem = os.path.splitext(os.path.basename(r["path"]))[0]
            manifest[r["split"]][stem] = f"g{r['group']}"
    tasks = []
    for st in a.sets:
        for m in a.models:
            for f in a.formats:
                if glob.glob(os.path.join(a.results, "dets", f"{m}_s*_{f}__{st}.npz")):
                    tasks.append(dict(model=m, format=f, set=st, manifest=dict(manifest),
                                      args=dict(results=a.results, data_dir=a.data_dir, boot=a.boot)))
    print(f"{len(tasks)} cells x {a.boot} draws on {a.workers} workers")
    rows, D = [], {}
    with Pool(a.workers) as pool:
        for i, (row, draws) in enumerate(pool.imap_unordered(cell, tasks), 1):
            rows.append(row)
            D[(row["model"], row["format"], row["set"])] = draws
            print(f"  [{i}/{len(tasks)}] {row['model']} {row['format']} {row['set']}: "
                  f"{row['point_damage']:+.4f} [{row['ci_low']:+.4f}, {row['ci_high']:+.4f}] "
                  f"({row['n_clusters']} clusters)", flush=True)
    rows.sort(key=lambda r: (r["model"], r["format"], r["set"]))
    write(os.path.join(out, "damage_ci.csv"), rows)

    cd, cs = [], []
    for (m, f, st), d in D.items():
        if st != "test" and (m, f, "test") in D:
            x = d - D[(m, f, "test")]
            cd.append(dict(model=m, format=f, contrast=f"{st}-test", point=float(x.mean()),
                           ci_low=float(np.quantile(x, .025)), ci_high=float(np.quantile(x, .975)),
                           share_draws_gt_0=float(np.mean(x > 0))))
        if m != "yolo11n" and ("yolo11n", f, st) in D:
            x = d - D[("yolo11n", f, st)]
            cs.append(dict(set=st, format=f, contrast=f"{m}-yolo11n", point=float(x.mean()),
                           ci_low=float(np.quantile(x, .025)), ci_high=float(np.quantile(x, .975)),
                           share_draws_gt_0=float(np.mean(x > 0))))
    if cd:
        write(os.path.join(out, "contrast_domain.csv"), sorted(cd, key=lambda r: (r["model"], r["format"], r["contrast"])))
    if cs:
        write(os.path.join(out, "contrast_size.csv"), sorted(cs, key=lambda r: (r["set"], r["format"], r["contrast"])))
    np.savez_compressed(os.path.join(out, "draws.npz"),
                        **{f"{m}|{f}|{st}": d for (m, f, st), d in D.items()})
    json.dump(dict(boot=a.boot, levels=["training seed", "evaluation cluster"],
                   clusters={"val/test": "capture group from data_manifest.csv",
                             "sabah/bentong": "tree prefix"},
                   paired="same draws for FP32 and every format, model and set"),
              open(os.path.join(out, "config.json"), "w"), indent=1)
    print("written", out)


if __name__ == "__main__":
    main()
