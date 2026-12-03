"""
apply_split.py - build the YOLO dataset folders from split_manifest.csv.

Copies (never moves) images and labels from the original folders into:
  OUT/train, OUT/val, OUT/test, OUT/sabah   each with images/ and labels/
and writes OUT/data.yaml. Verifies every image's SHA-256 against the manifest.

Usage:
  python apply_split.py split_manifest.csv PENINSULA_DIR SABAH_DIR OUT_DIR
"""
import csv, hashlib, os, shutil, sys

NAMES = ["Algal", "Leaf_rot", "Phomopsis", "Psyllid", "Psyllid_damage", "leaf_hopper_damage"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def copy_pair(src_root, img_rel, lab_rel, dst):
    os.makedirs(os.path.join(dst, "images"), exist_ok=True)
    os.makedirs(os.path.join(dst, "labels"), exist_ok=True)
    img = os.path.join(src_root, img_rel)
    shutil.copy2(img, os.path.join(dst, "images", os.path.basename(img_rel)))
    stem = os.path.splitext(os.path.basename(img_rel))[0]
    out_lab = os.path.join(dst, "labels", stem + ".txt")
    if lab_rel:
        shutil.copy2(os.path.join(src_root, lab_rel), out_lab)
    else:
        open(out_lab, "w").close()
    return img


def main():
    man, pen, sab, out = sys.argv[1:5]
    if os.path.exists(out) and os.listdir(out):
        sys.exit(f"{out} is not empty; choose a new folder.")
    bad, n = [], 0
    for r in csv.DictReader(open(man, newline="")):
        img = copy_pair(pen, r["path"], r["label_file"], os.path.join(out, r["split"]))
        if sha(img) != r["sha256"]:
            bad.append(r["path"])
        n += 1
    m = 0
    for root, _, files in os.walk(os.path.join(sab, "images")):
        for f in sorted(files):
            if os.path.splitext(f)[1].lower() in {".jpg", ".jpeg", ".png"}:
                rel = os.path.relpath(os.path.join(root, f), sab)
                lab = os.path.join("labels", os.path.splitext(f)[0] + ".txt")
                copy_pair(sab, rel, lab if os.path.exists(os.path.join(sab, lab)) else "",
                          os.path.join(out, "sabah"))
                m += 1
    with open(os.path.join(out, "data.yaml"), "w") as fh:
        fh.write(f"path: {os.path.abspath(out)}\ntrain: train/images\nval: val/images\n"
                 f"test: test/images\nnc: {len(NAMES)}\nnames: {NAMES}\n")
    print(f"peninsula images copied: {n}; sabah images copied: {m}")
    print("SHA-256 mismatches:", len(bad))
    for b in bad[:20]:
        print("  ", b)


if __name__ == "__main__":
    main()
