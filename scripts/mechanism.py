"""
mechanism.py - the three mechanism experiments.

  shrink   Build evaluation sets whose content is scaled by s (default 0.5) inside the
           same 640x640 canvas (grey padding, labels rescaled). Score them afterwards
           with score_all.py --sets <set>_s050. Changes target size in pixels while
           holding scene, class and annotation fixed.

  levels   For a trained .pt model, register hooks on every Conv module (output after
           its activation), set each layer's int8 range from calibration images
           (min-max, as in the static formats), then on evaluation images measure, for
           every ground-truth box, how many distinct uint8 levels the activations inside
           the box occupy on the head's input feature maps (P3/P4/P5), under per-tensor
           and per-channel scales. Writes levels_<model>_<set>.csv (one row per box).

  simq     Simulated quantisation in PyTorch: int8 per-channel weights, and 8-bit
           activations at every Conv output with either per-tensor or per-channel
           scales (min-max from calibration). The decode tail stays in float, as in the
           ONNX spt/spc formats. Scores with the same decode and metric as score_all.py.
           Separates scale granularity from bit width.

Usage:
  python mechanism.py shrink --data quant_v2_data --sets test sabah bentong --scale 0.5
  python mechanism.py levels --weights runs/yolo11n_s0/weights/last.pt --data quant_v2_data \
         --sets test sabah --out mech
  python mechanism.py simq   --weights runs/yolo11n_s0/weights/last.pt --data quant_v2_data \
         --sets test sabah bentong --out mech
"""
import argparse, csv, glob, json, os, random, sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score_all as S  # same letterbox, decode and metric


# ------------------------------------------------------------------ shrink
def cmd_shrink(a):
    tag = f"s{int(round(a.scale * 100)):03d}"
    for split in a.sets:
        src_i = os.path.join(a.data, split, "images")
        src_l = os.path.join(a.data, split, "labels")
        dst = os.path.join(a.data, f"{split}_{tag}")
        if os.path.exists(dst):
            print(f"{dst} exists, skipping")
            continue
        os.makedirs(os.path.join(dst, "images"))
        os.makedirs(os.path.join(dst, "labels"))
        n = 0
        for p in sorted(glob.glob(os.path.join(src_i, "*"))):
            if os.path.splitext(p)[1].lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            im = Image.open(p).convert("RGB")
            w, h = im.size
            nw, nh = max(1, round(w * a.scale)), max(1, round(h * a.scale))
            small = im.resize((nw, nh), Image.BILINEAR)
            canvas = Image.new("RGB", (w, h), (114, 114, 114))
            ox, oy = (w - nw) // 2, (h - nh) // 2
            canvas.paste(small, (ox, oy))
            base = os.path.basename(p)
            canvas.save(os.path.join(dst, "images", os.path.splitext(base)[0] + ".png"))
            lab = os.path.join(src_l, os.path.splitext(base)[0] + ".txt")
            out = []
            if os.path.isfile(lab):
                for line in open(lab):
                    q = line.split()
                    if len(q) >= 5:
                        c, x, y, bw, bh = q[0], *map(float, q[1:5])
                        x = (x * nw + ox) / w
                        y = (y * nh + oy) / h
                        out.append(f"{c} {x:.6f} {y:.6f} {bw * nw / w:.6f} {bh * nh / h:.6f}")
            open(os.path.join(dst, "labels", os.path.splitext(base)[0] + ".txt"), "w").write(
                "\n".join(out) + ("\n" if out else ""))
            n += 1
        json.dump({"source": split, "scale": a.scale, "images": n, "format": "png (lossless)"},
                  open(os.path.join(dst, "shrink.json"), "w"), indent=1)
        print(f"{dst}: {n} images")


# ------------------------------------------------------------------ model helpers
DEVICE = None


def load_model(weights):
    """Load in float32 on the GPU if one is available (results do not depend on it:
    every comparison is made within the same run and device)."""
    global DEVICE
    import torch
    from ultralytics import YOLO
    if DEVICE is None:
        DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        if DEVICE == "cuda":
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
        print(f"mechanism: running on {DEVICE}")
    m = YOLO(weights).model.float().eval().to(DEVICE)
    for p in m.parameters():
        p.requires_grad_(False)
    return m, torch


def to_dev(torch, x):
    return torch.from_numpy(x).to(DEVICE)


def conv_modules(model):
    """Ultralytics Conv blocks (conv + bn + act) in forward order, excluding the head's
    final 1x1 output convolutions and DFL (they feed the float decode tail)."""
    from ultralytics.nn.modules import Conv
    head = model.model[-1]
    head_out = set()
    for seq_list in (getattr(head, "cv2", []), getattr(head, "cv3", [])):
        for seq in seq_list:
            last = list(seq.modules())[-1]
            head_out.add(id(last))
    mods = []
    for name, mod in model.named_modules():
        if isinstance(mod, Conv) and id(mod) not in head_out and "dfl" not in name:
            mods.append((name, mod))
    return mods, head


def calib_images(data, n, seed):
    imgs = sorted(p for p in glob.glob(os.path.join(data, "train", "images", "*"))
                  if os.path.splitext(p)[1].lower() in {".jpg", ".jpeg", ".png"})
    return sorted(random.Random(seed).sample(imgs, min(n, len(imgs))))


def collect_ranges(model, torch, mods, paths):
    """Per-tensor and per-channel min/max of every hooked Conv output over the images."""
    rng = {}

    def mk(name):
        def hook(_m, _i, out):
            t = out.detach()
            pt = (float(t.min()), float(t.max()))
            pc_min = t.amin(dim=(0, 2, 3)).cpu().numpy()
            pc_max = t.amax(dim=(0, 2, 3)).cpu().numpy()
            if name not in rng:
                rng[name] = [pt[0], pt[1], pc_min, pc_max]
            else:
                r = rng[name]
                r[0], r[1] = min(r[0], pt[0]), max(r[1], pt[1])
                r[2], r[3] = np.minimum(r[2], pc_min), np.maximum(r[3], pc_max)
        return hook

    hs = [m.register_forward_hook(mk(n)) for n, m in mods]
    with torch.no_grad():
        for p in paths:
            x, _ = S.letterbox(p)
            model(to_dev(torch, x))
    for h in hs:
        h.remove()
    return rng


def uint8_params(lo, hi):
    lo, hi = np.minimum(lo, 0.0), np.maximum(hi, 0.0)  # range must contain zero
    scale = np.maximum((hi - lo) / 255.0, 1e-12)
    zp = np.clip(np.round(-lo / scale), 0, 255)
    return scale, zp


# ------------------------------------------------------------------ levels
def cmd_levels(a):
    model, torch = load_model(a.weights)
    _, head = conv_modules(model)
    head_in = head.f if isinstance(head.f, (list, tuple)) else [head.f]
    feats = {}

    def mk(i):
        def hook(_m, _i, out):
            feats[i] = out.detach()
        return hook

    hs = [model.model[i].register_forward_hook(mk(i)) for i in head_in]
    # int8 ranges of the head's input feature maps, from calibration images (min-max)
    rng = {}
    with torch.no_grad():
        for p in calib_images(a.data, a.n_calib, a.seed):
            x, _ = S.letterbox(p)
            model(to_dev(torch, x))
            for i in head_in:
                t = feats[i]
                lo, hi = float(t.min()), float(t.max())
                lc, hc = t.amin(dim=(0, 2, 3)).cpu().numpy(), t.amax(dim=(0, 2, 3)).cpu().numpy()
                if i not in rng:
                    rng[i] = [lo, hi, lc, hc]
                else:
                    r = rng[i]
                    r[0], r[1] = min(r[0], lo), max(r[1], hi)
                    r[2], r[3] = np.minimum(r[2], lc), np.maximum(r[3], hc)
    params = {}
    for i in head_in:
        lo_t, hi_t, lo_c, hi_c = rng[i]
        params[i] = (uint8_params(np.array(lo_t), np.array(hi_t)), uint8_params(lo_c, hi_c),
                     hi_t - lo_t)
    os.makedirs(a.out, exist_ok=True)
    tag = os.path.basename(os.path.dirname(os.path.dirname(a.weights)))
    for split in a.sets:
        imgs, labs = S.list_set(a.data, split)
        rows = []
        with torch.no_grad():
            for p, l in zip(imgs, labs):
                x, (w, h, r, px, py) = S.letterbox(p)
                model(to_dev(torch, x))
                med_cache = {}
                gb, gc = S.load_labels(l, w, h)
                for b, c in zip(gb, gc):
                    bx = b * r + np.array([px, py, px, py])  # box in the 640 canvas
                    rec = {"image": os.path.basename(p), "cls": S.NAMES[int(c)],
                           "area_px": float((b[2] - b[0]) * (b[3] - b[1]))}
                    for lvl, i in enumerate(head_in):
                        f = feats[i][0]  # C,H,W
                        if i not in med_cache:
                            med_cache[i] = f.flatten(1).median(dim=1).values.cpu().numpy()
                        bg = med_cache[i]
                        H, W = f.shape[-2], f.shape[-1]
                        stride = 640 / W
                        # cell range covering the box, clamped to the map (boxes on the
                        # image edge would otherwise start one cell outside it)
                        x0 = min(max(int(np.floor(bx[0] / stride)), 0), W - 1)
                        y0 = min(max(int(np.floor(bx[1] / stride)), 0), H - 1)
                        x1 = min(max(x0 + 1, int(np.ceil(bx[2] / stride))), W)
                        y1 = min(max(y0 + 1, int(np.ceil(bx[3] / stride))), H)
                        patch = f[:, y0:y1, x0:x1].cpu().numpy()
                        (s_t, z_t), (s_c, z_c), span = params[i]
                        q_t = np.clip(np.round(patch / s_t) + z_t, 0, 255)
                        q_c = np.clip(np.round(patch / s_c[:, None, None]) + z_c[:, None, None], 0, 255)
                        lv_t = [len(np.unique(q_t[k])) for k in range(q_t.shape[0])]
                        lv_c = [len(np.unique(q_c[k])) for k in range(q_c.shape[0])]
                        P = f"P{lvl + 3}"
                        rec[f"{P}_stride"] = int(stride)
                        rec[f"{P}_cells"] = int(patch.shape[1] * patch.shape[2])
                        rec[f"{P}_levels_pt_median"] = float(np.median(lv_t))
                        rec[f"{P}_levels_pc_median"] = float(np.median(lv_c))
                        # contrast: in-box peak above the map's per-channel median, in
                        # quantisation steps (per-tensor vs per-channel scale)
                        peak = patch.max(axis=(1, 2)) - bg
                        rec[f"{P}_contrast_steps_pt"] = float(np.median(peak / s_t))
                        rec[f"{P}_contrast_steps_pc"] = float(np.median(peak / s_c))
                        rec[f"{P}_range_frac_pt"] = float(np.median(
                            (patch.max(axis=(1, 2)) - patch.min(axis=(1, 2))) / max(span, 1e-12)))
                    rows.append(rec)
        out = os.path.join(a.out, f"levels_{tag}_{split}.csv")
        with open(out, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        print(f"{out}: {len(rows)} boxes")
    for h in hs:
        h.remove()


# ------------------------------------------------------------------ simq
def fake_quant(t, scale, zp, torch):
    s = torch.as_tensor(scale, dtype=t.dtype, device=t.device)
    z = torch.as_tensor(zp, dtype=t.dtype, device=t.device)
    if s.ndim == 1:
        s, z = s[None, :, None, None], z[None, :, None, None]
    return (torch.clamp(torch.round(t / s) + z, 0, 255) - z) * s


def quantize_weights(model, torch, mods):
    """int8 symmetric per-output-channel weights for every hooked Conv (BN already folded
    or not: fold first so weights match the deployed graph)."""
    for _, m in mods:
        if hasattr(m, "bn") and not isinstance(m.bn, torch.nn.Identity):
            from ultralytics.utils.torch_utils import fuse_conv_and_bn
            m.conv = fuse_conv_and_bn(m.conv, m.bn)
            m.bn = torch.nn.Identity()
            m.forward = m.forward_fuse
        w = m.conv.weight.data
        amax = w.abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-12)
        s = amax / 127.0
        m.conv.weight.data = torch.clamp(torch.round(w / s), -127, 127) * s


def cmd_simq(a):
    os.makedirs(a.out, exist_ok=True)
    tag = os.path.basename(os.path.dirname(os.path.dirname(a.weights)))
    results = []
    for mode in ("fp32", "w8", "w8a8_pt", "w8a8_pc"):
        model, torch = load_model(a.weights)
        mods, _ = conv_modules(model)
        if mode != "fp32":
            quantize_weights(model, torch, mods)
        hs = []
        if mode.startswith("w8a8"):
            rng = collect_ranges(model, torch, mods, calib_images(a.data, a.n_calib, a.seed))
            for name, m in mods:
                lo_t, hi_t, lo_c, hi_c = rng[name]
                if mode == "w8a8_pt":
                    s, z = uint8_params(np.array(lo_t), np.array(hi_t))
                else:
                    s, z = uint8_params(lo_c, hi_c)
                hs.append(m.register_forward_hook(
                    lambda _m, _i, out, s=s, z=z: fake_quant(out, s, z, torch)))
        for split in a.sets:
            imgs, labs = S.list_set(a.data, split)
            dets, gts = [], []
            with torch.no_grad():
                for p, l in zip(imgs, labs):
                    x, meta = S.letterbox(p)
                    y = model(to_dev(torch, x))
                    y = y[0] if isinstance(y, (list, tuple)) else y
                    dets.append(S.decode(y.cpu().numpy(), meta))
                    w, h = Image.open(p).size
                    gts.append(S.load_labels(l, w, h))
            pc, (m50, m95) = S.evaluate(dets, gts)
            results.append({"model": tag, "mode": mode, "set": split, "mAP50": m50,
                            "mAP50_95": m95, **{f"AP50_{k}": v["AP50"] for k, v in pc.items()}})
            print(f"{tag} {mode:8s} {split:8s} mAP50 {m50:.4f}")
        for h in hs:
            h.remove()
    out = os.path.join(a.out, f"simq_{tag}.csv")
    with open(out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(results[0]))
        wr.writeheader()
        wr.writerows(results)
    print("written", out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("shrink")
    p.add_argument("--data", default="quant_v2_data")
    p.add_argument("--sets", nargs="+", default=["test", "sabah", "bentong"])
    p.add_argument("--scale", type=float, default=0.5)
    for name in ("levels", "simq"):
        p = sub.add_parser(name)
        p.add_argument("--weights", required=True)
        p.add_argument("--data", default="quant_v2_data")
        p.add_argument("--sets", nargs="+", default=["test", "sabah", "bentong"])
        p.add_argument("--out", default="mech")
        p.add_argument("--n-calib", type=int, default=200)
        p.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"shrink": cmd_shrink, "levels": cmd_levels, "simq": cmd_simq}[a.cmd](a)


if __name__ == "__main__":
    main()
