"""
make_split.py - group Peninsula images into capture sessions and split by group.

Groups (union-find):
  * iPhone camera counter IMG_#### (incl. -HEIC): consecutive counters within GAP
  * video frames: same source video (IMG_####_frame#, or frame_# as one video)
  * WhatsApp / Weixin images: same calendar date
  * perceptual near-duplicates: pHash Hamming distance <= PHASH_MAX
Then assigns whole groups to train / val / test, aiming at 70/15/15 of boxes
for every class (greedy, seeded). Sabah is kept whole as an external test set.

Usage: python make_split.py peninsula/manifest.csv peninsula/labels_pack OUTDIR
                           [--gap 20] [--phash 10] [--seed 0]
"""
import argparse, collections, csv, json, os, random, re

NAMES = ["Algal", "Leaf_rot", "Phomopsis", "Psyllid", "Psyllid_damage", "leafhopper_damage"]
TARGET = {"train": 0.70, "val": 0.15, "test": 0.15}


def load(manifest, labroot):
    rows = list(csv.DictReader(open(manifest, newline="")))
    for r in rows:
        cnt = collections.Counter()
        if r["label_file"]:
            for line in open(os.path.join(labroot, r["label_file"])):
                p = line.split()
                if len(p) >= 5:
                    cnt[int(p[0])] += 1
        r["_cnt"] = cnt
    return rows


def group(rows, gap, phash_max):
    par = list(range(len(rows)))

    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    def u(a, b):
        par[f(a)] = f(b)

    keyed = collections.defaultdict(list)
    counters = []
    for i, r in enumerate(rows):
        s = r["stem"]
        m = re.match(r"IMG_(\d+)_frame", s)
        if m:
            keyed[("video", m.group(1))].append(i)
            counters.append((int(m.group(1)), i))
            continue
        if re.match(r"frame_\d+", s):
            keyed[("video", "frame_")].append(i)
            continue
        m = re.match(r"IMG_(\d+)", s)
        if m:
            counters.append((int(m.group(1)), i))
            continue
        m = re.match(r"(WhatsApp-Image|Weixin-Image)[-_](\d{4}[-_]\d{2}[-_]\d{2})", s)
        if m:
            keyed[("chat", m.group(2))].append(i)
            continue
        m = re.match(r"Weixin-Image_(\d{8})", s)
        if m:
            keyed[("chat", m.group(1))].append(i)
    for v in keyed.values():
        for i in v[1:]:
            u(v[0], i)
    counters.sort()
    for (a, i), (b, j) in zip(counters, counters[1:]):
        if b - a <= gap:
            u(i, j)
    ph = [int(r["phash"], 16) for r in rows]
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            if bin(ph[i] ^ ph[j]).count("1") <= phash_max:
                u(i, j)
    g = collections.defaultdict(list)
    for i in range(len(rows)):
        g[f(i)].append(i)
    return list(g.values())


def split(rows, groups, seed):
    rnd = random.Random(seed)
    total = collections.Counter()
    for r in rows:
        total.update(r["_cnt"])
    gc = []
    for g in groups:
        c = collections.Counter()
        for i in g:
            c.update(rows[i]["_cnt"])
        gc.append((g, c))
    rnd.shuffle(gc)
    gc.sort(key=lambda x: -sum(x[1].values()))  # big groups first
    have = {s: collections.Counter() for s in TARGET}
    nimg = collections.Counter()
    assign = {}
    n_all = len(rows)
    for g, c in gc:
        best, score = None, None
        for s, t in TARGET.items():
            # deficit: how far below target this split is, per class and in images
            d = 0.0
            for k in range(len(NAMES)):
                if total[k]:
                    d += max(0.0, t - have[s][k] / total[k]) * (c[k] / total[k])
            d += max(0.0, t - nimg[s] / n_all) * (len(g) / n_all)
            # penalty for overshooting
            over = sum(max(0.0, (have[s][k] + c[k]) / total[k] - t * 1.15)
                       for k in range(len(NAMES)) if total[k])
            sc = d - over
            if score is None or sc > score:
                best, score = s, sc
        for i in g:
            assign[i] = best
        have[best].update(c)
        nimg[best] += len(g)
    return assign, have, nimg, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest"); ap.add_argument("labroot"); ap.add_argument("outdir")
    ap.add_argument("--gap", type=int, default=20)
    ap.add_argument("--phash", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = load(a.manifest, a.labroot)
    groups = group(rows, a.gap, a.phash)
    assign, have, nimg, total = split(rows, groups, a.seed)
    gid = {}
    for k, g in enumerate(sorted(groups, key=lambda g: min(g))):
        for i in g:
            gid[i] = k
    os.makedirs(a.outdir, exist_ok=True)
    with open(os.path.join(a.outdir, "split_manifest.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "label_file", "group", "split", "sha256"])
        for i, r in enumerate(rows):
            w.writerow([r["path"], r["label_file"], gid[i], assign[i], r["sha256"]])
    stats = {
        "params": {"gap": a.gap, "phash_max": a.phash, "seed": a.seed},
        "images": dict(nimg), "groups": len(groups),
        "largest_group": max(len(g) for g in groups),
        "boxes": {s: {NAMES[k]: have[s][k] for k in range(len(NAMES))} for s in have},
        "box_share": {s: {NAMES[k]: round(have[s][k] / total[k], 3) for k in range(len(NAMES))}
                      for s in have},
    }
    json.dump(stats, open(os.path.join(a.outdir, "split_stats.json"), "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
