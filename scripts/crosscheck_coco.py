"""
crosscheck_coco.py - recompute per-class AP50 and AP50:95 of cached detections with
pycocotools and compare with score_all.py's own implementation.

Usage: python crosscheck_coco.py --results results --data-dir quant_v2_data \
           [--tags yolo11n_s0_fp32 yolo11n_s0_spt] [--sets val test sabah]
Writes results/crosscheck_coco.csv and prints the largest per-class difference.
"""
import argparse, contextlib, csv, io, os, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score_all as S
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
ap.add_argument("--data-dir", default="quant_v2_data")
ap.add_argument("--tags", nargs="+", default=["yolo11n_s0_fp32", "yolo11n_s0_spt"])
ap.add_argument("--sets", nargs="+", default=["val", "test", "sabah"])
a = ap.parse_args()
rows, worst = [], 0.0
for tag in a.tags:
    for split in a.sets:
        f = os.path.join(a.results, "dets", f"{tag}__{split}.npz")
        if not os.path.exists(f):
            print("missing", f); continue
        imgs, labs = S.list_set(a.data_dir, split)
        z = np.load(f); idx = z["img_idx"]
        dets = [(z["boxes"][idx == i], z["cls"][idx == i], z["conf"][idx == i]) for i in range(len(imgs))]
        G = {"images": [], "annotations": [], "categories": [{"id": c} for c in range(S.NC)]}
        D, gts, aid = [], [], 1
        for i, (p, l) in enumerate(zip(imgs, labs)):
            w, h = Image.open(p).size
            gb, gc = S.load_labels(l, w, h); gts.append((gb, gc))
            G["images"].append({"id": i, "width": w, "height": h})
            for b, c in zip(gb, gc):
                G["annotations"].append({"id": aid, "image_id": i, "category_id": int(c),
                    "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]],
                    "area": float((b[2] - b[0]) * (b[3] - b[1])), "iscrowd": 0}); aid += 1
            for b, c, s in zip(*dets[i]):
                D.append({"image_id": i, "category_id": int(c), "score": float(s),
                          "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]})
        ours, _ = S.evaluate(dets, gts)
        with contextlib.redirect_stdout(io.StringIO()):
            cg = COCO(); cg.dataset = G; cg.createIndex()
            E = COCOeval(cg, cg.loadRes(D), "bbox"); E.params.maxDets = [300] * 3
            E.evaluate(); E.accumulate()
        pr = E.eval["precision"]
        for k in range(S.NC):
            o = ours[S.NAMES[k]]
            if not o["n_gt"]:
                continue
            p50 = pr[0, :, k, 0, -1]; pall = pr[:, :, k, 0, -1]
            c50, c95 = float(np.mean(p50[p50 > -1])), float(np.mean(pall[pall > -1]))
            d = max(abs(o["AP50"] - c50), abs(o["AP50_95"] - c95)); worst = max(worst, d)
            rows.append(dict(tag=tag, set=split, cls=S.NAMES[k], n_gt=o["n_gt"],
                             AP50_ours=o["AP50"], AP50_coco=c50,
                             AP50_95_ours=o["AP50_95"], AP50_95_coco=c95, max_abs_diff=d))
with open(os.path.join(a.results, "crosscheck_coco.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"{len(rows)} class-set pairs; largest |ours - pycocotools| = {worst:.6f}")
