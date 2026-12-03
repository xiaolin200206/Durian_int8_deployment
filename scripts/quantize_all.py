"""
quantize_all.py - export every FP32 ONNX model to the study's numeric formats.

Formats (all from the same FP32 graph, ONNX Runtime quantisation tools):
  fp32    copy of the trained export (reference)
  fp16    float16 weights and activations, float32 I/O
  dyn     dynamic quantisation: int8 per-channel weights, float activations
  spt     static QDQ: int8 per-tensor weights, uint8 per-tensor activations
  spc     static QDQ: int8 per-channel weights, uint8 per-tensor activations
  spch    as spc, but the detection head (last /model.<k>/ block) kept in float32

Calibration: N images drawn with a fixed seed from the TRAINING split only,
min-max estimator. The list is written to calibration_images.txt and hashed.

Integrity check (calibration images only, never evaluation data): every
artefact must load, return finite outputs and the same output shape as FP32.

Usage:
  python quantize_all.py --export-dir export --calib-dir quant_v2_data/train/images \
      --out quant [--n-calib 200] [--seed 0] [--formats fp32 fp16 dyn spt spc spch]
"""
import argparse, glob, hashlib, json, os, random, re, shutil, sys, time

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image

ALL_FORMATS = ["fp32", "fp16", "dyn", "spt", "spc", "spch"]
DIAG_FORMATS = ["spt_full"]  # whole graph quantised, decode tail included: reproduces the collapse


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def letterbox(path, size=640):
    """RGB letterbox to size x size, pad 114, centred; returns 1x3xHxW float32 in [0,1]."""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    r = min(size / w, size / h)
    nw, nh = round(w * r), round(h * r)
    if (nw, nh) != (w, h):
        im = im.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(im, ((size - nw) // 2, (size - nh) // 2))
    a = np.asarray(canvas, dtype=np.float32) / 255.0
    return a.transpose(2, 0, 1)[None]


class Reader:
    def __init__(self, paths, input_name):
        self.paths, self.name, self.i = paths, input_name, 0

    def get_next(self):
        if self.i >= len(self.paths):
            return None
        x = letterbox(self.paths[self.i])
        self.i += 1
        return {self.name: x}

    def rewind(self):
        self.i = 0


def head_nodes(model_path):
    """Node names of the last top-level /model.<k>/ block (the Detect head and decode)."""
    m = onnx.load(model_path)
    ks = []
    for n in m.graph.node:
        mm = re.match(r"/model\.(\d+)/", n.name)
        if mm:
            ks.append(int(mm.group(1)))
    if not ks:
        return [], None
    k = max(ks)
    pref = f"/model.{k}/"
    # include unnamed-prefix tail nodes that come after the head (e.g. final Concat)
    names = [n.name for n in m.graph.node if n.name.startswith(pref)]
    return names, k


def decode_tail(model_path):
    """Nodes downstream of the head's output convolutions: DFL, box decoding,
    sigmoid and the final output Concat. Kept in float32 in spt / spc because
    they mix pixel-unit boxes with 0-1 scores in one tensor.

    Output convolutions = Conv nodes in the last /model.<k>/ block whose output
    is not fed to an activation (SiLU is exported as Sigmoid + Mul), excluding DFL.
    """
    m = onnx.load(model_path)
    cons = {}
    for n in m.graph.node:
        for i in n.input:
            cons.setdefault(i, []).append(n)
    _, k = head_nodes(model_path)
    pref = f"/model.{k}/"
    seeds = []
    for n in m.graph.node:
        if n.op_type != "Conv" or not n.name.startswith(pref) or "/dfl/" in n.name:
            continue
        c = cons.get(n.output[0], [])
        if c and not any(x.op_type == "Sigmoid" for x in c):
            seeds.append(n)
    tail, stack = set(), [x for n in seeds for x in cons.get(n.output[0], [])]
    while stack:
        n = stack.pop()
        if n.name in tail:
            continue
        tail.add(n.name)
        for o in n.output:
            stack.extend(cons.get(o, []))
    return sorted(tail), len(seeds)


def session(path, threads=4):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-dir", default="export")
    ap.add_argument("--calib-dir", required=True)
    ap.add_argument("--out", default="quant")
    ap.add_argument("--n-calib", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--formats", nargs="+", default=ALL_FORMATS,
                    help=f"any of {ALL_FORMATS + DIAG_FORMATS}")
    ap.add_argument("--models", nargs="*", default=None, help="subset of model names, e.g. yolo11n_s0")
    a = ap.parse_args()

    from onnxruntime.quantization import (CalibrationMethod, QuantFormat, QuantType,
                                          quantize_dynamic, quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    os.makedirs(a.out, exist_ok=True)
    fp32s = sorted(glob.glob(os.path.join(a.export_dir, "*_fp32.onnx")))
    if a.models:
        fp32s = [p for p in fp32s if os.path.basename(p).replace("_fp32.onnx", "") in a.models]
    if not fp32s:
        sys.exit("no *_fp32.onnx found")

    imgs = sorted(p for p in glob.glob(os.path.join(a.calib_dir, "*"))
                  if os.path.splitext(p)[1].lower() in {".jpg", ".jpeg", ".png"})
    if "val" in a.calib_dir.lower() or "test" in a.calib_dir.lower() or "sabah" in a.calib_dir.lower():
        sys.exit("calibration must come from the training split")
    rnd = random.Random(a.seed)
    calib = sorted(rnd.sample(imgs, min(a.n_calib, len(imgs))))
    with open(os.path.join(a.out, "calibration_images.txt"), "w") as fh:
        fh.write("\n".join(os.path.basename(p) for p in calib) + "\n")
    check_imgs = calib[:5]

    man_path = os.path.join(a.out, "quant_manifest.json")
    man = json.load(open(man_path)) if os.path.exists(man_path) else {}
    man["_meta"] = {"onnxruntime": ort.__version__, "onnx": onnx.__version__,
                    "n_calib": len(calib), "seed": a.seed,
                    "calibration_list_sha256": sha256(os.path.join(a.out, "calibration_images.txt")),
                    "calibrate_method": "MinMax"}

    for fp in fp32s:
        name = os.path.basename(fp).replace("_fp32.onnx", "")
        print(f"== {name}")
        rec = man.setdefault(name, {})
        pre = os.path.join(a.out, f"{name}_pre.onnx")
        if not os.path.exists(pre):
            # per-channel QDQ needs DequantizeLinear(axis), i.e. opset >= 13
            m = onnx.load(fp)
            op = max(o.version for o in m.opset_import if o.domain in ("", "ai.onnx"))
            up = os.path.join(a.out, f"{name}_op13.onnx")
            if op < 13:
                from onnx import version_converter
                onnx.save(version_converter.convert_version(m, 13), up)
            else:
                shutil.copy2(fp, up)
            quant_pre_process(up, pre, skip_symbolic_shape=True)
            os.remove(up)
            rec["pre_opset"] = max(op, 13)
        inp = session(fp).get_inputs()[0].name
        excl, k = head_nodes(pre)
        tail, n_seeds = decode_tail(pre)
        if n_seeds == 0:
            sys.exit(f"{name}: could not locate the head output convolutions")
        rec["decode_tail_nodes"] = len(tail)
        for f in a.formats:
            out = os.path.join(a.out, f"{name}_{f}.onnx")
            if os.path.exists(out) and rec.get(f, {}).get("sha256") == sha256(out):
                print(f"   {f}: exists")
                continue
            t0 = time.time()
            if f == "fp32":
                shutil.copy2(fp, out)
            elif f == "fp16":
                from onnxconverter_common import float16
                block = list(float16.DEFAULT_OP_BLOCK_LIST) + ["Resize"]
                m32 = onnx.load(fp)
                del m32.graph.value_info[:]  # stale shape/type info breaks the cast insertion
                m16 = float16.convert_float_to_float16(m32, keep_io_types=True,
                                                       op_block_list=block)
                onnx.save(m16, out)
            elif f == "dyn":
                quantize_dynamic(pre, out, weight_type=QuantType.QInt8,
                                 per_channel=True)
            else:
                kw = dict(quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8,
                          weight_type=QuantType.QInt8, calibrate_method=CalibrationMethod.MinMax,
                          per_channel=(f in ("spc", "spch")))
                if f == "spch":
                    kw["nodes_to_exclude"] = excl
                elif f in ("spt", "spc"):
                    kw["nodes_to_exclude"] = tail
                quantize_static(pre, out, Reader(calib, inp), **kw)
            rec[f] = {"path": out, "sha256": sha256(out), "seconds": round(time.time() - t0, 1),
                      "mb": round(os.path.getsize(out) / 1e6, 2)}
            if f == "spch":
                rec[f]["excluded_nodes"] = len(excl)
                rec[f]["head_block"] = k
            print(f"   {f}: {rec[f]['mb']} MB, {rec[f]['seconds']} s")
            json.dump(man, open(man_path, "w"), indent=1)

        # integrity check on calibration images only
        ref = session(os.path.join(a.out, f"{name}_fp32.onnx"))
        xs = [letterbox(p) for p in check_imgs]
        yref = [ref.run(None, {inp: x})[0] for x in xs]
        for f in a.formats:
            s = session(os.path.join(a.out, f"{name}_{f}.onnx"))
            ys = [s.run(None, {inp: x})[0] for x in xs]
            ok = all(y.shape == r.shape and np.isfinite(y).all() for y, r in zip(ys, yref))
            # class-score channels only (rows 4:), the part that collapses in a bad export
            cls_max = float(max(y[0, 4:].max() for y in ys))
            diff = float(max(np.abs(y[0, 4:] - r[0, 4:]).max() for y, r in zip(ys, yref)))
            rec[f]["check"] = {"ok": bool(ok), "max_class_score": round(cls_max, 4),
                               "max_abs_class_diff_vs_fp32": round(diff, 4)}
            flag = "" if ok and cls_max > 1e-3 else (
                "   (collapse expected: diagnostic format)" if f in DIAG_FORMATS else "   <-- PROBLEM")
            print(f"   check {f}: ok={ok} max class score {cls_max:.3f} "
                  f"max |diff| {diff:.3f}{flag}")
        json.dump(man, open(man_path, "w"), indent=1)
    print(f"written {man_path}")


if __name__ == "__main__":
    main()
