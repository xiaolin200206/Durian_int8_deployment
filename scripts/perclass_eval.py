#!/usr/bin/env python3
# durian-quant -- Copyright (C) 2026 Lin Ding Shan
# Licensed under the GNU Affero General Public License v3.0 or later.
# See LICENSE and NOTICE in the repository root.
"""
run_D_perclass.py  —  四個模型 x 三個格式的完整 per-class 精度

results_AB.csv 只存了 Psyllid 和 leafhopper 兩類。要判定「到底幾個類跌破
可部署判據」需要全部類別。跳過 w8a16（精度與 w8a32 幾乎相同，但 val 要跑
7-15 分鐘一個，不值得）。

可以插著充電線跑，這一步不測功耗。約 25 分鐘。

    nohup python3 ~/run_D_perclass.py > ~/run_D.log 2>&1 &
    tail -f ~/run_D.log
"""
import csv, os
from ultralytics import YOLO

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


DATA = DATA_YAML
MD   = MODELS_DIR
OUT  = f"{OUT_DIR}/perclass_all.csv"

# 可部署判據（見論文 §4）
AP50_BOUND   = 0.15
RECALL_BOUND = 0.20

CONFIGS = [
    ("YOLO11n",        "FP32",  "yolo11n_v2"),
    ("YOLO11n",        "w8a32", "yolo11n_v2_w8a32"),
    ("YOLO11n",        "INT8",  "yolo11n_v2_int8_cal"),
    ("YOLOv8n",        "FP32",  "yolov8n_v2"),
    ("YOLOv8n",        "w8a32", "yolov8n_v2_w8a32"),
    ("YOLOv8n",        "INT8",  "yolov8n_v2_int8_cal"),
    ("DurianDet-s",    "FP32",  "duriandet_s_v2"),
    ("DurianDet-s",    "w8a32", "duriandet_s_v2_w8a32"),
    ("DurianDet-s",    "INT8",  "duriandet_s_v2_int8"),
    ("DurianDet-s-P2", "FP32",  "duriandet_s_p2_v2"),
    ("DurianDet-s-P2", "w8a32", "duriandet_s_p2_v2_w8a32"),
    ("DurianDet-s-P2", "INT8",  "duriandet_s_p2_v2_int8"),
]

rows = []

for model, fmt, stem in CONFIGS:
    path = f"{MD}/{stem}.tflite"
    if not os.path.exists(path):
        print(f"SKIP {model} {fmt}: {stem}.tflite missing")
        continue

    print(f"\n{'='*70}\n  {model}  {fmt}\n{'='*70}", flush=True)
    r = YOLO(path, task="detect").val(
        data=DATA, imgsz=640, device="cpu",
        project=f"runs/PC/{stem}", name="v", verbose=False, plots=False)

    names = r.names
    print(f"  {'class':<20}{'AP50-95':>9}{'AP50':>9}{'prec':>9}{'recall':>9}   verdict")
    print("  " + "-" * 68)

    n_fail = 0
    for i, ci in enumerate(r.box.ap_class_index):
        ci = int(ci)
        cls = names.get(ci, str(ci))
        ap5095 = float(r.box.maps[ci])
        ap50   = float(r.box.ap50[i])
        prec   = float(r.box.p[i])
        rec    = float(r.box.r[i])

        # 全零的類（Stem_borer / weevil_damage）不參與判定
        evaluable = (ap50 > 0) or (rec > 0)
        fail = evaluable and (ap50 < AP50_BOUND or rec < RECALL_BOUND)
        if fail:
            n_fail += 1
        verdict = "UNDEPLOYABLE" if fail else ("--" if not evaluable else "ok")

        print(f"  {cls:<20}{ap5095:>9.4f}{ap50:>9.4f}{prec:>9.4f}{rec:>9.4f}   {verdict}")
        rows.append(dict(model=model, format=fmt, cls=cls,
                         ap5095=round(ap5095, 4), ap50=round(ap50, 4),
                         precision=round(prec, 4), recall=round(rec, 4),
                         evaluable=int(evaluable), undeployable=int(fail)))

    print("  " + "-" * 68)
    print(f"  OVERALL             {r.box.map:>9.4f}{r.box.map50:>9.4f}"
          f"{r.box.mp:>9.4f}{r.box.mr:>9.4f}")
    print(f"  >>> classes below deployability bound: {n_fail}")

    rows.append(dict(model=model, format=fmt, cls="_OVERALL",
                     ap5095=round(float(r.box.map), 4),
                     ap50=round(float(r.box.map50), 4),
                     precision=round(float(r.box.mp), 4),
                     recall=round(float(r.box.mr), 4),
                     evaluable=1, undeployable=n_fail))

    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

# ---------- summary ----------
print(f"\n\n{'='*70}")
print("  HOW MANY CLASSES FALL BELOW THE BOUND")
print(f"{'='*70}")
print(f"  {'Model':<18}{'FP32':>8}{'w8a32':>8}{'INT8':>8}")
print("  " + "-" * 44)
for m in ["YOLO11n", "YOLOv8n", "DurianDet-s", "DurianDet-s-P2"]:
    line = f"  {m:<18}"
    for f_ in ["FP32", "w8a32", "INT8"]:
        v = [r["undeployable"] for r in rows
             if r["model"] == m and r["format"] == f_ and r["cls"] == "_OVERALL"]
        line += f"{v[0] if v else '-':>8}"
    print(line)

print(f"\n  which classes fail, by config:")
for m in ["YOLO11n", "YOLOv8n", "DurianDet-s", "DurianDet-s-P2"]:
    for f_ in ["FP32", "w8a32", "INT8"]:
        bad = [r["cls"] for r in rows
               if r["model"] == m and r["format"] == f_ and r["undeployable"] == 1
               and r["cls"] != "_OVERALL"]
        if bad:
            print(f"    {m:<18}{f_:<7}{', '.join(bad)}")

print(f"\nsaved -> {OUT}")
