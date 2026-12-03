"""
score_all.py - run every quantised artefact on every evaluation set and score it.

One decode path for every format (the deployed one):
  letterbox 640, RGB, /255  ->  ONNX Runtime CPU  ->  output (1, 4+nc, N)
  single-label (argmax class per anchor), conf >= 0.001, class-aware NMS
  IoU 0.7, at most 300 boxes per image.

Metrics, per (model, format, set):
  * per-class AP50 and AP50:95, COCO-style greedy matching, 101-point
    interpolation; mAP over the classes present in the set
  * image-level recall and false-alarm rate per class at the product
    threshold conf 0.25: a class is "named" on an image if any box of that
    class has conf >= 0.25, "present" if the label holds one
Raw detections are saved so every metric can be recomputed without inference.

Usage:
  python score_all.py --quant-dir quant --data-dir quant_v2_data \
      --sets val test sabah --out results [--workers 10] [--formats ...]
"""
import argparse, glob, json, os, re, sys, time
from multiprocessing import Pool

import numpy as np
from PIL import Image

NAMES = ["Algal", "Leaf_rot", "Phomopsis", "Psyllid", "Psyllid_damage", "leaf_hopper_damage"]
NC = len(NAMES)
CONF_EVAL, IOU_NMS, MAX_DET, MAX_NMS = 0.001, 0.7, 300, 30000
CONF_OP = 0.25
IOU_T = np.linspace(0.5, 0.95, 10)


# ---------------- data ----------------
def letterbox(path, size=640):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    r = min(size / w, size / h)
    nw, nh = round(w * r), round(h * r)
    if (nw, nh) != (w, h):
        im = im.resize((nw, nh), Image.BILINEAR)
    px, py = (size - nw) // 2, (size - nh) // 2
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(im, (px, py))
    a = np.asarray(canvas, dtype=np.float32) / 255.0
    return a.transpose(2, 0, 1)[None], (w, h, r, px, py)


def load_labels(lab_path, w, h):
    """YOLO normalised xywh -> pixel xyxy in original image coordinates."""
    boxes, cls = [], []
    if os.path.isfile(lab_path):
        for line in open(lab_path):
            p = line.split()
            if len(p) >= 5:
                c, x, y, bw, bh = int(p[0]), *map(float, p[1:5])
                boxes.append([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h])
                cls.append(c)
    return np.array(boxes, dtype=np.float64).reshape(-1, 4), np.array(cls, dtype=np.int64)


def list_set(data_dir, split):
    d = os.path.join(data_dir, split, "images")
    imgs = sorted(p for p in glob.glob(os.path.join(d, "*"))
                  if os.path.splitext(p)[1].lower() in {".jpg", ".jpeg", ".png"})
    labs = [os.path.join(data_dir, split, "labels", os.path.splitext(os.path.basename(p))[0] + ".txt")
            for p in imgs]
    return imgs, labs


# ---------------- decode ----------------
def iou_matrix(a, b):
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(2)
    aa = (a[:, 2:] - a[:, :2]).prod(1)
    bb = (b[:, 2:] - b[:, :2]).prod(1)
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def nms(boxes, scores, iou):
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        ious = iou_matrix(boxes[i:i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou]
    return np.array(keep, dtype=np.int64)


def decode(out, meta):
    w, h, r, px, py = meta
    p = out[0].T  # (N, 4+nc)
    xywh, sc = p[:, :4], p[:, 4:4 + NC]
    cls = sc.argmax(1)
    conf = sc[np.arange(len(sc)), cls]
    m = conf >= CONF_EVAL
    xywh, cls, conf = xywh[m], cls[m], conf[m]
    if len(conf) > MAX_NMS:
        o = conf.argsort()[::-1][:MAX_NMS]
        xywh, cls, conf = xywh[o], cls[o], conf[o]
    xyxy = np.concatenate([xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2], 1)
    off = xyxy + cls[:, None] * 7680.0  # class-aware NMS by coordinate offset
    k = nms(off, conf, IOU_NMS)[:MAX_DET]
    xyxy, cls, conf = xyxy[k], cls[k], conf[k]
    # undo letterbox
    xyxy = (xyxy - np.array([px, py, px, py])) / r
    xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w)
    xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h)
    return xyxy.astype(np.float32), cls.astype(np.int16), conf.astype(np.float32)


# ---------------- metrics ----------------
def ap101(tp, conf, n_gt):
    if n_gt == 0:
        return np.full(tp.shape[1], np.nan)
    if len(conf) == 0:
        return np.zeros(tp.shape[1])
    o = np.argsort(-conf, kind="mergesort")  # stable: same tie order as pycocotools
    tp = tp[o]
    ctp = tp.cumsum(0)
    cfp = (1 - tp).cumsum(0)
    rec = ctp / n_gt
    prec = ctp / (ctp + cfp)
    out = []
    rs = np.linspace(0, 1, 101)
    for j in range(tp.shape[1]):
        p = np.concatenate([[0], prec[:, j], [0]])
        rr = np.concatenate([[0], rec[:, j], [1]])
        p = np.flip(np.maximum.accumulate(np.flip(p)))
        idx = np.searchsorted(rr, rs, side="left")
        out.append(np.mean([p[i] if i < len(p) else 0 for i in idx]))
    return np.array(out)


def evaluate(dets, gts):
    """dets/gts: lists per image of (boxes, cls[, conf]). Returns per-class metrics."""
    res = {}
    for c in range(NC):
        tps, confs, n_gt = [], [], 0
        img_present = img_named = img_named_absent = img_absent = 0
        for (db, dc, dconf), (gb, gc) in zip(dets, gts):
            gsel = gc == c
            g = gb[gsel]
            n_gt += len(g)
            dsel = dc == c
            d, s = db[dsel], dconf[dsel]
            named = bool((s >= CONF_OP).any())
            if len(g):
                img_present += 1
                img_named += named
            else:
                img_absent += 1
                img_named_absent += named
            if len(d) == 0:
                continue
            o = np.argsort(-s, kind="mergesort")
            d, s = d[o], s[o]
            tp = np.zeros((len(d), len(IOU_T)))
            if len(g):
                iou = iou_matrix(d.astype(np.float64), g)
                for j, t in enumerate(IOU_T):
                    used = np.zeros(len(g), bool)
                    for i in range(len(d)):
                        cand = np.where((iou[i] >= t) & ~used)[0]
                        if cand.size:
                            k = cand[iou[i, cand].argmax()]
                            used[k] = True
                            tp[i, j] = 1
            tps.append(tp)
            confs.append(s)
        tp = np.concatenate(tps) if tps else np.zeros((0, len(IOU_T)))
        cf = np.concatenate(confs) if confs else np.zeros(0)
        ap = ap101(tp, cf, n_gt)
        res[NAMES[c]] = {
            "n_gt": int(n_gt), "AP50": float(ap[0]) if n_gt else None,
            "AP50_95": float(np.nanmean(ap)) if n_gt else None,
            "img_present": img_present, "img_recall_at_0.25":
                (img_named / img_present) if img_present else None,
            "img_absent": img_absent, "img_false_alarm_at_0.25":
                (img_named_absent / img_absent) if img_absent else None,
        }
    present = [v["AP50"] for v in res.values() if v["AP50"] is not None]
    present95 = [v["AP50_95"] for v in res.values() if v["AP50_95"] is not None]
    return res, (float(np.mean(present)) if present else None,
                 float(np.mean(present95)) if present95 else None)


# ---------------- jobs ----------------
def run_job(job):
    import onnxruntime as ort
    model_path, split, data_dir, out_dir = job
    tag = os.path.basename(model_path)[:-5]
    det_path = os.path.join(out_dir, "dets", f"{tag}__{split}.npz")
    imgs, labs = list_set(data_dir, split)
    if os.path.exists(det_path):
        z = np.load(det_path)
        idx = z["img_idx"]
        dets = [(z["boxes"][idx == i], z["cls"][idx == i], z["conf"][idx == i])
                for i in range(len(imgs))]
    else:
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name
        dets = []
        t0 = time.time()
        for p in imgs:
            x, meta = letterbox(p)
            dets.append(decode(sess.run(None, {name: x})[0], meta))
        np.savez_compressed(
            det_path,
            boxes=np.concatenate([d[0] for d in dets]).reshape(-1, 4),
            cls=np.concatenate([d[1] for d in dets]),
            conf=np.concatenate([d[2] for d in dets]),
            img_idx=np.concatenate([np.full(len(d[2]), i, np.int32) for i, d in enumerate(dets)]),
            images=np.array([os.path.basename(p) for p in imgs]),
            seconds=np.array(time.time() - t0))
    gts = []
    for p, l in zip(imgs, labs):
        w, h = Image.open(p).size
        gts.append(load_labels(l, w, h))
    per_class, (m50, m5095) = evaluate(dets, gts)
    return tag, split, per_class, m50, m5095, len(imgs)


def parse_tag(tag):
    m = re.match(r"(.+?)_s(\d+)_(.+)$", tag)
    return (m.group(1), int(m.group(2)), m.group(3)) if m else (tag, -1, "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant-dir", default="quant")
    ap.add_argument("--data-dir", default="quant_v2_data")
    ap.add_argument("--sets", nargs="+", default=["val", "test", "sabah"])
    ap.add_argument("--formats", nargs="*", default=None)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()

    os.makedirs(os.path.join(a.out, "dets"), exist_ok=True)
    models = sorted(p for p in glob.glob(os.path.join(a.quant_dir, "*.onnx"))
                    if not p.endswith("_pre.onnx"))
    sel = []
    for p in models:
        mdl, seed, fmt = parse_tag(os.path.basename(p)[:-5])
        if a.formats and fmt not in a.formats:
            continue
        if a.models and f"{mdl}_s{seed}" not in a.models:
            continue
        sel.append(p)
    jobs = [(p, s, a.data_dir, a.out) for p in sel for s in a.sets]
    print(f"{len(sel)} artefacts x {len(a.sets)} sets = {len(jobs)} jobs on {a.workers} workers")

    rows_c, rows_s = [], []
    t0 = time.time()
    with Pool(a.workers) as pool:
        for i, (tag, split, pc, m50, m5095, n) in enumerate(pool.imap_unordered(run_job, jobs), 1):
            mdl, seed, fmt = parse_tag(tag)
            rows_s.append(dict(model=mdl, seed=seed, format=fmt, set=split, images=n,
                               mAP50=m50, mAP50_95=m5095))
            for c, v in pc.items():
                rows_c.append(dict(model=mdl, seed=seed, format=fmt, set=split, cls=c, **v))
            print(f"  [{i}/{len(jobs)}] {tag} {split}: mAP50 {m50:.4f}  ({time.time() - t0:.0f} s)")

    import csv
    for fn, rows in (("summary.csv", rows_s), ("per_class.csv", rows_c)):
        path = os.path.join(a.out, fn)
        key = lambda r: (r["model"], str(r["seed"]), r["format"], r["set"], r.get("cls", ""))
        if os.path.exists(path):  # merge: keep earlier rows that this run did not recompute
            new = {key(r) for r in rows}
            for r in csv.DictReader(open(path, newline="")):
                if key(r) not in new:
                    rows.append(r)
        rows.sort(key=lambda r: (r["model"], int(r["seed"]), r["format"], r["set"], r.get("cls", "")))
        with open(os.path.join(a.out, fn), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    json.dump({"decode": dict(conf_eval=CONF_EVAL, iou_nms=IOU_NMS, max_det=MAX_DET,
                              single_label=True, conf_operating_point=CONF_OP),
               "metric": "COCO-style greedy matching, 101-point AP"},
              open(os.path.join(a.out, "scoring_config.json"), "w"), indent=1)
    print(f"written {a.out}/summary.csv and {a.out}/per_class.csv")


if __name__ == "__main__":
    main()
