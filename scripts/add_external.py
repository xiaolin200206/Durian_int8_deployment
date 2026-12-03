"""
add_external.py - add one external test site to quant_v2_data, verified file by file.

Reads ONLY the folder given with --src. Every image must match the SHA-256 in the
manifest and its label must have the same normalised content; otherwise nothing
is copied. Writes quant_v2_data/<split>/{images,labels} and a <split>.yaml.

Usage:
  python add_external.py --manifest bentong_manifest.csv \
      --src /path/to/bentong_images_and_labels --data quant_v2_data
"""
import argparse, csv, hashlib, json, os, shutil, sys

NAMES = ["Algal", "Leaf_rot", "Phomopsis", "Psyllid", "Psyllid_damage", "leaf_hopper_damage"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def nl(p):
    L = []
    for l in open(p, encoding="utf-8", errors="replace"):
        q = l.split()
        if q:
            L.append(" ".join([q[0]] + [f"{float(x):.6f}" for x in q[1:]]))
    return hashlib.sha256("\n".join(L).encode()).hexdigest()


ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True)
ap.add_argument("--src", required=True)
ap.add_argument("--data", default="quant_v2_data")
a = ap.parse_args()

rows = list(csv.DictReader(open(a.manifest, newline="")))
split = rows[0]["split"]
if any(r["split"] != split for r in rows):
    sys.exit("manifest mixes splits")
dst = os.path.join(a.data, split)
if os.path.exists(dst) and os.listdir(dst):
    sys.exit(f"{dst} already exists and is not empty")

bad = []
for r in rows:
    img = os.path.join(a.src, r["path"])
    lab = os.path.join(a.src, r["label_file"])
    if not os.path.isfile(img) or sha(img) != r["sha256"]:
        bad.append(("image", r["path"]))
    elif not os.path.isfile(lab) or nl(lab) != r["label_norm_sha256"]:
        bad.append(("label", r["label_file"]))
print(f"{len(rows)} files checked; problems: {len(bad)}")
if bad:
    for k, p in bad[:20]:
        print("  ", k, p)
    sys.exit("nothing copied")

os.makedirs(os.path.join(dst, "images"))
os.makedirs(os.path.join(dst, "labels"))
for r in rows:
    base = os.path.basename(r["path"])
    shutil.copy2(os.path.join(a.src, r["path"]), os.path.join(dst, "images", base))
    shutil.copy2(os.path.join(a.src, r["label_file"]),
                 os.path.join(dst, "labels", os.path.splitext(base)[0] + ".txt"))
out_abs = os.path.abspath(a.data)
with open(os.path.join(a.data, f"{split}.yaml"), "w") as fh:
    fh.write(f"path: {out_abs}\ntrain: train/images\nval: {split}/images\n"
             f"nc: {len(NAMES)}\nnames: {NAMES}\n")
json.dump({"split": split, "source": os.path.abspath(a.src), "images": len(rows)},
          open(os.path.join(a.data, f"{split}_build.json"), "w"), indent=1)
print(f"added {len(rows)} images to {dst}")
