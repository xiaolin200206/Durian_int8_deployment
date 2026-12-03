"""
op_exclusion.py - where does static INT8 lose accuracy? Ablate operator groups.

Starting from the per-tensor static format (spt: int8 per-tensor weights, uint8
per-tensor activations, decode tail in float), build variants that keep ONE group of
operators in float32 (or quantise ONLY convolutions), with the same calibration images
and estimator as quantize_all.py:

  x_convonly   quantise Conv nodes only (closest to the PyTorch simulation in mechanism.py)
  x_nosilu     keep the SiLU activations (exported as Sigmoid + Mul) in float
  x_noattn     keep the attention block (C2PSA: nodes under '/attn/') in float
  x_noconcat   keep Concat / Split / Resize (neck routing) in float
  x_nohead     keep the whole detection head in float (per-tensor weights; cf. spch)
  x_nostem     keep the first two convolution blocks (/model.0/, /model.1/) in float

Score them afterwards with score_all.py (formats x_*). This script writes
quant/op_manifest.json with the excluded-node counts and SHA-256 of every artefact.

Usage:
  python op_exclusion.py --export-dir export --calib-dir quant_v2_data/train/images \
      --out quant --models yolo11n_s0 yolo11n_s1 yolo11n_s2 yolo11s_s0 yolo11s_s1 yolo11s_s2
"""
import argparse, glob, json, os, random, re, shutil, sys, time

import onnx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quantize_all as Q

VARIANTS = ["x_convonly", "x_nosilu", "x_noattn", "x_noconcat", "x_nohead", "x_nostem"]


def silu_nodes(m):
    """Sigmoid + Mul pairs where Mul multiplies the Sigmoid's input by its output."""
    prod = {o: n for n in m.graph.node for o in n.output}
    out = set()
    for n in m.graph.node:
        if n.op_type != "Mul" or len(n.input) != 2:
            continue
        a, b = n.input
        for s, x in ((a, b), (b, a)):
            p = prod.get(s)
            if p is not None and p.op_type == "Sigmoid" and p.input and p.input[0] == x:
                out.update([p.name, n.name])
    return sorted(out)


def groups(pre_path):
    m = onnx.load(pre_path)
    names = [n.name for n in m.graph.node]
    head, _ = Q.head_nodes(pre_path)
    tail, _ = Q.decode_tail(pre_path)
    g = {
        "x_nosilu": silu_nodes(m),
        "x_noattn": [n.name for n in m.graph.node if "/attn/" in n.name],
        "x_noconcat": [n.name for n in m.graph.node if n.op_type in ("Concat", "Split", "Resize")],
        "x_nohead": head,
        "x_nostem": [x for x in names if x.startswith("/model.0/") or x.startswith("/model.1/")],
    }
    return g, tail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-dir", default="export")
    ap.add_argument("--calib-dir", required=True)
    ap.add_argument("--out", default="quant")
    ap.add_argument("--n-calib", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--variants", nargs="+", default=VARIANTS)
    a = ap.parse_args()

    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    imgs = sorted(p for p in glob.glob(os.path.join(a.calib_dir, "*"))
                  if os.path.splitext(p)[1].lower() in {".jpg", ".jpeg", ".png"})
    calib = sorted(random.Random(a.seed).sample(imgs, min(a.n_calib, len(imgs))))
    listed = os.path.join(a.out, "calibration_images.txt")
    if os.path.exists(listed):  # must be the same calibration set as the main formats
        want = open(listed).read().split()
        if [os.path.basename(p) for p in calib] != want:
            sys.exit("calibration list differs from quant/calibration_images.txt")

    man_path = os.path.join(a.out, "op_manifest.json")
    man = json.load(open(man_path)) if os.path.exists(man_path) else {}
    for name in a.models:
        fp = os.path.join(a.export_dir, f"{name}_fp32.onnx")
        if not os.path.exists(fp):
            sys.exit(f"missing {fp}")
        pre = os.path.join(a.out, f"{name}_pre.onnx")
        if not os.path.exists(pre):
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
        g, tail = groups(pre)
        inp = Q.session(fp).get_inputs()[0].name
        rec = man.setdefault(name, {})
        print(f"== {name}: " + ", ".join(f"{k} {len(v)}" for k, v in g.items()) + f", tail {len(tail)}")
        for v in a.variants:
            out = os.path.join(a.out, f"{name}_{v}.onnx")
            if os.path.exists(out) and rec.get(v, {}).get("sha256") == Q.sha256(out):
                print(f"   {v}: exists")
                continue
            kw = dict(quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8,
                      weight_type=QuantType.QInt8, calibrate_method=CalibrationMethod.MinMax,
                      per_channel=False)
            if v == "x_convonly":
                kw["op_types_to_quantize"] = ["Conv"]
                excl = list(tail)
            else:
                excl = sorted(set(tail) | set(g[v]))
            kw["nodes_to_exclude"] = excl
            t0 = time.time()
            quantize_static(pre, out, Q.Reader(calib, inp), **kw)
            rec[v] = {"sha256": Q.sha256(out), "excluded_nodes": len(excl),
                      "group_nodes": len(g.get(v, [])), "seconds": round(time.time() - t0, 1)}
            print(f"   {v}: excluded {len(excl)} nodes, {rec[v]['seconds']} s")
            json.dump(man, open(man_path, "w"), indent=1)
    print("written", man_path)


if __name__ == "__main__":
    main()
