"""
make_audit_pack.py  -  build a small upload pack from a YOLO dataset zip.

Reads the dataset zip (or an extracted folder) without unpacking it, and writes
audit_pack.zip containing:
  manifest.csv   one row per image: path, split, stem, size, SHA-256,
                 64-bit dHash and pHash, number of boxes, classes present
  labels/...     every label .txt file, same relative paths
  meta/...       every .yaml / .yml / .txt / .csv / .json that is not a label
  extra/...      any extra files given with --extra (e.g. merge_dataset.py)

Needs only Python 3.8+, Pillow and numpy:
    pip install pillow numpy

Usage (Windows example):
    python make_audit_pack.py "C:\\...\\mlsys\\model\\unified_640.zip" ^
        --extra "C:\\...\\mlsys\\model\\merge_dataset.py"

The output audit_pack.zip is written next to this script. Images are read
but never copied into the pack.
"""
import argparse
import csv
import hashlib
import io
import os
import sys
import zipfile
from pathlib import PurePosixPath

import numpy as np
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
META_EXT = {".yaml", ".yml", ".txt", ".csv", ".json"}


# ---------- hashing ----------
def dhash64(img):
    g = img.convert("L").resize((9, 8), Image.LANCZOS)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return "".join("1" if b else "0" for b in bits)


_DCT = None


def _dct_matrix(n=32):
    k = np.arange(n)
    m = np.cos(np.pi * (2 * k[None, :] + 1) * k[:, None] / (2 * n))
    m[0, :] *= 1 / np.sqrt(2)
    return m * np.sqrt(2 / n)


def phash64(img):
    global _DCT
    if _DCT is None:
        _DCT = _dct_matrix(32)
    g = img.convert("L").resize((32, 32), Image.LANCZOS)
    a = np.asarray(g, dtype=np.float64)
    d = _DCT @ a @ _DCT.T
    low = d[:8, :8].flatten()
    med = np.median(low[1:])
    bits = low > med
    return "".join("1" if b else "0" for b in bits)


def bits_to_hex(b):
    return "%016x" % int(b, 2)


# ---------- dataset access ----------
class Source:
    def __init__(self, path):
        self.path = path
        self.is_zip = zipfile.is_zipfile(path)
        if self.is_zip:
            self.z = zipfile.ZipFile(path)
            self.names = [n for n in self.z.namelist() if not n.endswith("/")]
        else:
            self.names = []
            for root, _, files in os.walk(path):
                for f in files:
                    full = os.path.join(root, f)
                    self.names.append(os.path.relpath(full, path).replace(os.sep, "/"))

    def read(self, name):
        if self.is_zip:
            return self.z.read(name)
        with open(os.path.join(self.path, name), "rb") as fh:
            return fh.read()


def guess_split(parts):
    for p in parts:
        pl = p.lower()
        if pl in ("train", "training"):
            return "train"
        if pl in ("val", "valid", "validation"):
            return "val"
        if pl in ("test", "testing"):
            return "test"
    return ""


def label_key(img_name):
    """images/.../x.jpg -> labels/.../x.txt (YOLO convention)."""
    p = PurePosixPath(img_name)
    parts = list(p.parts)
    for i, part in enumerate(parts):
        if part.lower() == "images":
            parts[i] = "labels"
            break
    return str(PurePosixPath(*parts).with_suffix(".txt"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", help="dataset .zip or extracted folder")
    ap.add_argument("--extra", nargs="*", default=[], help="extra files to include")
    ap.add_argument("--out", default=None, help="output zip path")
    args = ap.parse_args()

    src = Source(args.dataset)
    names = src.names
    imgs = [n for n in names if PurePosixPath(n).suffix.lower() in IMG_EXT]
    name_set = set(names)

    def find_label(img):
        for cand in (label_key(img), str(PurePosixPath(img).with_suffix(".txt"))):
            if cand in name_set:
                return cand
        return ""

    img_label = {n: find_label(n) for n in imgs}
    label_set = {v for v in img_label.values() if v}
    labels = sorted(label_set | {n for n in names if n.lower().endswith(".txt")
                    and "labels" in [p.lower() for p in PurePosixPath(n).parts]})
    metas = [n for n in names if PurePosixPath(n).suffix.lower() in META_EXT
             and n not in set(labels)]

    print(f"{len(imgs)} images, {len(labels)} label files, {len(metas)} meta files")
    if not imgs:
        sys.exit("No images found - check the path.")

    out = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   "audit_pack.zip")
    rows, bad = [], []
    for i, n in enumerate(sorted(imgs), 1):
        data = src.read(n)
        sha = hashlib.sha256(data).hexdigest()
        try:
            im = Image.open(io.BytesIO(data))
            im.load()
            w, h = im.size
            dh, ph = bits_to_hex(dhash64(im)), bits_to_hex(phash64(im))
        except Exception as e:  # unreadable image
            w = h = 0
            dh = ph = ""
            bad.append((n, str(e)))
        lk = img_label[n]
        nbox, classes = 0, ""
        if lk:
            lines = [l.split() for l in src.read(lk).decode("utf-8", "replace").splitlines()
                     if l.strip()]
            nbox = len(lines)
            classes = " ".join(sorted({l[0] for l in lines if l}, key=lambda c: int(c)
                                      if c.isdigit() else 999))
        p = PurePosixPath(n)
        rows.append({
            "path": n, "split": guess_split(p.parts), "stem": p.stem,
            "width": w, "height": h, "bytes": len(data), "sha256": sha,
            "dhash": dh, "phash": ph, "label_file": lk,
            "n_boxes": nbox, "classes": classes,
        })
        if i % 200 == 0:
            print(f"  hashed {i}/{len(imgs)}")

    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zout:
        buf = io.StringIO()
        wr = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
        zout.writestr("manifest.csv", buf.getvalue())
        for n in labels:
            zout.writestr("labels_pack/" + n, src.read(n))
        for n in metas:
            zout.writestr("meta/" + n, src.read(n))
        for e in args.extra:
            if os.path.isfile(e):
                zout.write(e, "extra/" + os.path.basename(e))
            else:
                print(f"  extra file not found, skipped: {e}")
        if bad:
            zout.writestr("unreadable_images.txt",
                          "\n".join(f"{n}\t{err}" for n, err in bad))

    no_label = sum(1 for r in rows if not r["label_file"])
    print(f"\nWrote {out}  ({os.path.getsize(out) / 1e6:.1f} MB)")
    print(f"images without a label file: {no_label}; unreadable images: {len(bad)}")


if __name__ == "__main__":
    main()
