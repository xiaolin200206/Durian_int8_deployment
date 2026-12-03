"""
find_and_build.py - locate every image of data_manifest.csv on this machine by
SHA-256, check its label content, and build the quant_v2 dataset.

  * searches only the folders given with --search (default: dataset_store)
  * refuses to read from folders reserved for other, unrelated held-out studies
  * an image is accepted only if its bytes match the manifest SHA-256 AND its
    label file (found next to it or in the matching labels/ folder) has the same
    normalised content (class + coordinates to 6 decimals) as the manifest
  * copies, never moves; writes OUT/{train,val,test,sabah}/{images,labels},
    OUT/data.yaml and OUT/build_report.json

Usage:
  python find_and_build.py --manifest data_manifest.csv \
      --search /root/autodl-tmp/durian/dataset_store --out quant_v2_data
"""
import argparse, collections, csv, hashlib, json, os, shutil, sys

NAMES = ["Algal", "Leaf_rot", "Phomopsis", "Psyllid", "Psyllid_damage", "leaf_hopper_damage"]
IMG_EXT = {".jpg", ".jpeg", ".png"}
FORBIDDEN = ("prospective", "pwa")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def norm_label_sha(p):
    lines = []
    with open(p, encoding="utf-8", errors="replace") as f:
        for l in f:
            q = l.split()
            if q:
                lines.append(" ".join([q[0]] + [f"{float(x):.6f}" for x in q[1:]]))
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


EMPTY_SHA = hashlib.sha256(b"").hexdigest()


def label_candidates(img_path):
    d, f = os.path.split(img_path)
    stem = os.path.splitext(f)[0]
    yield os.path.join(d, stem + ".txt")
    parts = d.split(os.sep)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == "images":
            q = parts.copy()
            q[i] = "labels"
            yield os.path.join(os.sep.join(q), stem + ".txt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--search", nargs="+", default=["/root/autodl-tmp/durian/dataset_store"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    for s in a.search:
        if any(k in s.lower() for k in FORBIDDEN):
            sys.exit(f"refusing to search {s}")
    if os.path.exists(a.out) and os.listdir(a.out):
        sys.exit(f"{a.out} is not empty; choose a new folder or delete it first.")

    rows = list(csv.DictReader(open(a.manifest, newline="")))
    want = collections.defaultdict(list)
    for r in rows:
        want[r["sha256"]].append(r)
    print(f"manifest: {len(rows)} images "
          f"({collections.Counter(r['split'] for r in rows)})")

    # 1. hash every candidate image under the search roots
    found = collections.defaultdict(list)
    n_seen = 0
    for root in a.search:
        for dp, dn, fn in os.walk(root):
            dn[:] = [d for d in dn if not any(k in d.lower() for k in FORBIDDEN)]
            for f in fn:
                if os.path.splitext(f)[1].lower() not in IMG_EXT:
                    continue
                p = os.path.join(dp, f)
                n_seen += 1
                if n_seen % 2000 == 0:
                    print(f"  hashed {n_seen} files")
                h = sha256_file(p)
                if h in want:
                    found[h].append(p)
    print(f"searched {n_seen} image files")

    # 2. for each manifest image choose a copy whose label matches
    report = {"searched_files": n_seen, "missing_image": [], "label_mismatch": [],
              "chosen": {}}
    chosen = {}
    for r in rows:
        cands = found.get(r["sha256"], [])
        if not cands:
            report["missing_image"].append(r["path"])
            continue
        ok = None
        for p in sorted(cands):
            for lp in label_candidates(p):
                if os.path.isfile(lp):
                    ls = norm_label_sha(lp)
                    want_ls = r["label_norm_sha256"] or EMPTY_SHA
                    if ls == want_ls or (not r["label_norm_sha256"] and ls == EMPTY_SHA):
                        ok = (p, lp)
                        break
            if ok:
                break
        if ok is None:
            report["label_mismatch"].append({"path": r["path"], "copies": cands})
            continue
        chosen[(r["set"], r["path"])] = ok

    n_bad = len(report["missing_image"]) + len(report["label_mismatch"])
    print(f"matched {len(chosen)} / {len(rows)}; missing images "
          f"{len(report['missing_image'])}; label mismatches {len(report['label_mismatch'])}")
    os.makedirs(a.out, exist_ok=True)
    if n_bad:
        json.dump(report, open(os.path.join(a.out, "build_report.json"), "w"), indent=1)
        sys.exit(f"Not building: see {a.out}/build_report.json")

    # 3. copy into the split folders
    seen_names = collections.defaultdict(set)
    for r in rows:
        img, lab = chosen[(r["set"], r["path"])]
        split = r["split"]
        base = os.path.basename(r["path"])
        if base in seen_names[split]:
            sys.exit(f"duplicate file name {base} in split {split}")
        seen_names[split].add(base)
        di, dl = os.path.join(a.out, split, "images"), os.path.join(a.out, split, "labels")
        os.makedirs(di, exist_ok=True)
        os.makedirs(dl, exist_ok=True)
        shutil.copy2(img, os.path.join(di, base))
        shutil.copy2(lab, os.path.join(dl, os.path.splitext(base)[0] + ".txt"))
        report["chosen"][f'{r["set"]}:{r["path"]}'] = img

    out_abs = os.path.abspath(a.out)
    with open(os.path.join(a.out, "data.yaml"), "w") as fh:
        fh.write(f"path: {out_abs}\ntrain: train/images\nval: val/images\n"
                 f"test: test/images\nnc: {len(NAMES)}\nnames: {NAMES}\n")
    with open(os.path.join(a.out, "sabah.yaml"), "w") as fh:
        fh.write(f"path: {out_abs}\ntrain: train/images\nval: sabah/images\n"
                 f"nc: {len(NAMES)}\nnames: {NAMES}\n")
    report["counts"] = {s: len(v) for s, v in seen_names.items()}
    json.dump(report, open(os.path.join(a.out, "build_report.json"), "w"), indent=1)
    print("built:", report["counts"])
    print(f"data.yaml written to {out_abs}/data.yaml")


if __name__ == "__main__":
    main()
