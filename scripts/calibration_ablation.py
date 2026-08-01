#!/usr/bin/env python3
# durian-quant -- Copyright (C) 2026 Lin Ding Shan
# Licensed under the GNU Affero General Public License v3.0 or later.
# See LICENSE and NOTICE in the repository root.
"""
Phase 1A — 标定算法消融（ONNX Runtime）

回答的问题：
    per-tensor 激活范围如果用 percentile / entropy 估计而不是 min-max，
    Psyllid 能不能被救回来？

为什么在 ONNX 上做而不是 TFLite：
    ORT 内置三种 range estimator，改一个枚举就行；TFLite 的 MLIR 量化器
    只暴露 min-max，换估计器要改 flatbuffer（见文末 Plan B）。
    本脚本给出的是「同一量化栈内」的对照，逻辑上足以判定
    「是 8-bit 激活本身的问题，还是 min-max 估计器的问题」。

在训练主机（4090 那台）上跑，不需要 Pi。约 15 分钟。

    python3 p1a_calibration_ablation.py 2>&1 | tee p1a.log
"""
import os, sys, csv, json, glob, random
import numpy as np
import cv2

# ---- paths: override with environment variables, no code edits needed ----
#   MODELS_DIR  directory holding the .tflite / .onnx models
#   DATA_YAML   Ultralytics dataset yaml
#   OUT_DIR     where results are written
import os as _os
MODELS_DIR = _os.environ.get("MODELS_DIR", _os.path.expanduser("~/models"))
DATA_YAML  = _os.environ.get("DATA_YAML",  _os.path.expanduser("~/data.yaml"))
OUT_DIR    = _os.environ.get("OUT_DIR",    _os.path.expanduser("~/results"))
_os.makedirs(OUT_DIR, exist_ok=True)
# --------------------------------------------------------------------------


# ----------------------------------------------------------------------------
# 配置：按你的机器改这四行
# ----------------------------------------------------------------------------
FP32_ONNX  = _os.environ.get("FP32_ONNX", f"{MODELS_DIR}/model_fp32.onnx")
DATA_YAML  = DATA_YAML
CALIB_DIR  = _os.environ.get("CALIB_DIR", f"{_os.path.dirname(DATA_YAML)}/train/images")
OUT_DIR    = OUT_DIR

IMGSZ      = 640
N_CALIB    = 1337          # 与论文 §4 一致；先用全量
SEED       = 0

os.makedirs(OUT_DIR, exist_ok=True)

# 类别索引（来自 data.yaml 的 names 顺序）
CLS = {'Algal':0,'Leaf_rot':1,'leafhopper_damage':2,'Phomopsis':3,'Pink_disease':4,
       'Psyllid':5,'Root_disease':6,'Stem_borer':7,'weevil_damage':8}
WATCH = ['Psyllid', 'leafhopper_damage']


# ----------------------------------------------------------------------------
# 预处理：必须和 Ultralytics val 的 letterbox 一致，否则标定分布是错的
# ----------------------------------------------------------------------------
def letterbox(im, new_shape=640, color=(114, 114, 114)):
    """复刻 ultralytics val 的 LetterBox(auto=False, scaleup=False)。"""
    shape = im.shape[:2]                       # (h, w)
    r = min(new_shape / shape[0], new_shape / shape[1])
    r = min(r, 1.0)                            # scaleup=False
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
    dw, dh = new_shape - new_unpad[0], new_shape - new_unpad[1]
    dw, dh = dw / 2, dh / 2
    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    return cv2.copyMakeBorder(im, top, bottom, left, right,
                              cv2.BORDER_CONSTANT, value=color)


def preprocess(path):
    im = cv2.imread(path)
    if im is None:
        return None
    im = letterbox(im, IMGSZ)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    im = im.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(im)


# ----------------------------------------------------------------------------
# 标定数据读取器
# ----------------------------------------------------------------------------
from onnxruntime.quantization import (
    quantize_static, CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType
)


class DurianCalibReader(CalibrationDataReader):
    def __init__(self, img_dir, n, input_name="images"):
        files = sorted(glob.glob(os.path.join(img_dir, "*.jpg")) +
                       glob.glob(os.path.join(img_dir, "*.png")) +
                       glob.glob(os.path.join(img_dir, "*.jpeg")))
        random.Random(SEED).shuffle(files)
        self.files = files[:n]
        self.input_name = input_name
        self.i = 0
        print(f"  calibration set: {len(self.files)} images from {img_dir}")

    def get_next(self):
        while self.i < len(self.files):
            x = preprocess(self.files[self.i]); self.i += 1
            if x is not None:
                return {self.input_name: x}
        return None

    def rewind(self):
        self.i = 0


# ----------------------------------------------------------------------------
# 要跑的标定配置
# ----------------------------------------------------------------------------
CONFIGS = [
    # (tag,        CalibrationMethod,           extra_options)
    ("minmax",     CalibrationMethod.MinMax,    {}),
    ("pct999",     CalibrationMethod.Percentile, {"CalibPercentile": 99.9,  "CalibNumBins": 2048}),
    ("pct9999",    CalibrationMethod.Percentile, {"CalibPercentile": 99.99, "CalibNumBins": 2048}),
    ("entropy",    CalibrationMethod.Entropy,   {"CalibNumBins": 128}),
]


def quantize_all():
    made = {}
    for tag, method, extra in CONFIGS:
        out = os.path.join(OUT_DIR, f"yolo11n_int8_{tag}.onnx")
        if os.path.exists(out):
            print(f"[skip] {tag} already exists"); made[tag] = out; continue
        print(f"\n[quantize] {tag}  ({method})")
        reader = DurianCalibReader(CALIB_DIR, N_CALIB)
        opts = dict(extra)
        opts.setdefault("ActivationSymmetric", False)
        opts.setdefault("WeightSymmetric", True)
        try:
            quantize_static(
                FP32_ONNX, out,
                calibration_data_reader=reader,
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QInt8,
                weight_type=QuantType.QInt8,
                per_channel=True,                # 与 LiteRT 默认一致
                calibrate_method=method,
                extra_options=opts,
            )
            made[tag] = out
            print(f"  -> {out}  ({os.path.getsize(out)/1e6:.1f} MB)")
        except Exception as e:
            print(f"  !! FAILED: {type(e).__name__}: {e}")
    return made


# ----------------------------------------------------------------------------
# 评测
# ----------------------------------------------------------------------------
def evaluate(path, name):
    from ultralytics import YOLO
    r = YOLO(path, task="detect").val(
        data=DATA_YAML, imgsz=IMGSZ, device="cpu",
        project=os.path.join(OUT_DIR, "runs"), name=name,
        verbose=False, plots=False)
    idx = {int(c): i for i, c in enumerate(r.box.ap_class_index)}
    row = {"config": name,
           "overall_ap50": round(float(r.box.map50), 4),
           "overall_ap5095": round(float(r.box.map), 4)}
    for cname in WATCH:
        c = CLS[cname]
        if c in idx:
            i = idx[c]
            row[f"{cname}_ap50"]   = round(float(r.box.ap50[i]), 4)
            row[f"{cname}_ap5095"] = round(float(r.box.ap[i]), 4)
            row[f"{cname}_prec"]   = round(float(r.box.p[i]), 4)
            row[f"{cname}_recall"] = round(float(r.box.r[i]), 4)
        else:
            for k in ("ap50", "ap5095", "prec", "recall"):
                row[f"{cname}_{k}"] = 0.0
    return row


def main():
    print("=" * 72)
    print("  Phase 1A — calibration algorithm ablation")
    print("=" * 72)

    made = quantize_all()

    rows = []
    print(f"\n[eval] FP32 baseline")
    rows.append(evaluate(FP32_ONNX, "fp32"))
    for tag, _, _ in CONFIGS:
        if tag in made:
            print(f"[eval] {tag}")
            rows.append(evaluate(made[tag], tag))

    out_csv = os.path.join(OUT_DIR, "p1a_results.csv")
    keys = list(rows[0].keys())
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

    # ---------------- 判读 ----------------
    print("\n" + "=" * 72)
    print(f"  {'config':<10}{'PsyAP50':>9}{'PsyAP5095':>11}{'PsyRec':>9}"
          f"{'LhAP50':>9}{'LhRec':>8}{'mAP50':>9}")
    print("-" * 72)
    for r in rows:
        print(f"  {r['config']:<10}{r['Psyllid_ap50']:>9.4f}{r['Psyllid_ap5095']:>11.4f}"
              f"{r['Psyllid_recall']:>9.4f}{r['leafhopper_damage_ap50']:>9.4f}"
              f"{r['leafhopper_damage_recall']:>8.4f}{r['overall_ap50']:>9.4f}")
    print("=" * 72)

    d = {r["config"]: r for r in rows}
    fp32, mm = d.get("fp32"), d.get("minmax")
    if not (fp32 and mm):
        print("\n[!] 缺 fp32 或 minmax，无法判读"); return

    collapse = mm["Psyllid_ap50"] < 0.15
    print(f"\n控制检查：ORT min-max INT8 是否复现了塌陷？")
    print(f"  FP32 Psyllid AP50 = {fp32['Psyllid_ap50']:.4f}")
    print(f"  min-max  AP50     = {mm['Psyllid_ap50']:.4f}   -> "
          f"{'复现了（可以继续判读）' if collapse else '没有复现（见下）'}")

    if not collapse:
        print("""
  ORT 的 QDQ 栈没有复现 TFLite 上的塌陷。本消融无法回答原问题。
  转 Plan B：直接在 TFLite flatbuffer 上改激活量化参数（见脚本末尾注释）。
  同时这本身是个结果：塌陷可能是 LiteRT 量化器特有的，必须在论文里说明。
        """)
        return

    best = max((d[t] for t, _, _ in CONFIGS if t in d and t != "minmax"),
               key=lambda r: r["Psyllid_ap50"], default=None)
    if best is None:
        print("\n  只有 min-max 成功导出，其余失败，需排查"); return

    gain = best["Psyllid_ap50"] - mm["Psyllid_ap50"]
    frac = best["Psyllid_ap50"] / fp32["Psyllid_ap50"]
    print(f"\n最好的替代估计器：{best['config']}  AP50 {best['Psyllid_ap50']:.4f} "
          f"(min-max +{gain:.4f}, 达到 FP32 的 {frac:.0%})")
    print("\n判读：")
    if best["Psyllid_ap50"] < 0.15:
        print("""  >>> 情形 1：换估计器救不回来（仍低于 0.15）
      论文的中心主张成立。§6.2 增加「标定算法」一段，§6.4 中该条删除，
      「激活位宽是原因」可以正式主张。按计划推进，目标 Accept。""")
    elif frac < 0.80:
        print("""  >>> 情形 2：部分恢复（过了 0.15 但没回到 FP32）
      改写成「两个正交的补救方向」。w8a32 仍是端到端最优（同时省能耗、
      缩模型），但必须承认换估计器也能部分缓解。中心叙事变宽，不变弱。""")
    else:
        print("""  >>> 情形 3：基本救回（≥80% FP32）
      中心主张必须换：不是「8-bit 激活不够」，而是「min-max 范围估计器
      在弱信号类上不够」。这仍是一篇好论文，而且更贴合量化文献。
      w8a32 从主角降为「另一条同样有效且顺带省能耗的路」。
      重写 abstract / §1 / §7 / §9。""")
    print(f"\n结果已写入 {out_csv}")


if __name__ == "__main__":
    main()


# ============================================================================
# Plan B — 如果 ORT 没能复现塌陷，就得在 TFLite 上直接做
# ============================================================================
# 思路：先用 min-max 正常导出 INT8 tflite，然后把 flatbuffer 里激活张量的
#       scale / zero_point 换成 percentile 估计值。四步：
#
#   1. 用 float tflite 跑 1337 张标定图，抓每个激活张量的直方图。
#      LiteRT 可以通过 interpreter.get_tensor_details() + 逐算子输出拿到，
#      或者在 Keras/TF 侧加 hook 更省事。
#   2. 对每个张量算 99.9 分位的 |max|，得到 clipped_range。
#   3. 用 `tflite` python 包（本机已验证可解析）读 int8 模型，
#      找到 subgraph.Tensors(i).Quantization()，改写 Scale/ZeroPoint。
#      注意 flatbuffer 不可原地改，要用 flatbuffers 重建，或者用
#      `tf.lite.experimental` 的 mutable 接口。
#   4. 重跑 val，比对 Psyllid AP50。
#
# 工作量约半天。只有在上面判读进入「没有复现」分支时才需要。
# ============================================================================
