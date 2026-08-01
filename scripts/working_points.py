#!/usr/bin/env python3
# durian-quant -- Copyright (C) 2026 Lin Ding Shan
# Licensed under the GNU Affero General Public License v3.0 or later.
# See LICENSE and NOTICE in the repository root.
"""
Phase 1B — 置信阈值工作点扫描

回答的问题：
    论文报的 recall 是 max-F1 工作点的值（Ultralytics r.box.r）。
    如果在 INT8 下把置信阈值压低，recall 能不能抬过 0.20 的判据？
    代价是多少 precision？

关键事实（已核对 ultralytics 8.4 源码）：
    ap_per_class() 里 x = linspace(0,1,1000) 是置信度轴，
    r_curve[ci] = 该类在每个置信度下的 recall（IoU=0.5）。
    所以 r_curve[ci][0] 就是「阈值压到底能达到的最大 recall」。
    这个数就是本实验的答案，不需要重跑任何东西——val 一次全拿到。

在 Pi 上跑（与 Table 5/6/7 同一环境，保证可比）。约 10 分钟。

    nohup python3 p1b_threshold_sweep.py > p1b.log 2>&1 &
"""
import os, csv, json
import numpy as np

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


MD        = MODELS_DIR
DATA_YAML = DATA_YAML
OUT_DIR   = OUT_DIR
IMGSZ     = 640

os.makedirs(OUT_DIR, exist_ok=True)

CLS = {'Algal':0,'Leaf_rot':1,'leafhopper_damage':2,'Phomopsis':3,'Pink_disease':4,
       'Psyllid':5,'Root_disease':6,'Stem_borer':7,'weevil_damage':8}
WATCH = ['Psyllid', 'leafhopper_damage']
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


def analyse_curve(px, r_curve, p_curve, bound=RECALL_BOUND):
    """从 recall-vs-conf 曲线里提取工作点信息。

    px 单调递增（0→1），r_curve 单调递减（阈值越高 recall 越低）。
    """
    r_max = float(r_curve[0])                 # 阈值压到底的 recall
    p_at_rmax = float(p_curve[0])

    # 满足 recall >= bound 的最高置信阈值，以及那里的 precision
    ok = np.where(r_curve >= bound)[0]
    if len(ok):
        j = int(ok[-1])                       # 最高的可行阈值
        conf_at_bound = float(px[j])
        prec_at_bound = float(p_curve[j])
        reachable = True
    else:
        conf_at_bound = prec_at_bound = float("nan")
        reachable = False

    # max-F1 工作点（论文报的那个）
    f1 = 2 * p_curve * r_curve / (p_curve + r_curve + 1e-16)
    k = int(np.argmax(f1))
    return dict(recall_max=r_max, prec_at_recall_max=p_at_rmax,
                reachable=reachable,
                conf_for_bound=conf_at_bound, prec_at_bound=prec_at_bound,
                maxf1_conf=float(px[k]), maxf1_recall=float(r_curve[k]),
                maxf1_prec=float(p_curve[k]))


def main():
    from ultralytics import YOLO
    rows, curves = [], {}

    for model, fmt, stem in CONFIGS:
        path = f"{MD}/{stem}.tflite"
        if not os.path.exists(path):
            print(f"SKIP {model} {fmt}: {stem}.tflite missing"); continue
        print(f"\n{'='*70}\n  {model}  {fmt}\n{'='*70}", flush=True)

        r = YOLO(path, task="detect").val(
            data=DATA_YAML, imgsz=IMGSZ, device="cpu",
            project=os.path.join(OUT_DIR, "runs"), name=stem,
            verbose=False, plots=False)

        px = np.asarray(r.box.px)
        idx = {int(c): i for i, c in enumerate(r.box.ap_class_index)}

        for cname in WATCH:
            c = CLS[cname]
            if c not in idx:
                print(f"  {cname}: absent from this run"); continue
            i = idx[c]
            rc = np.asarray(r.box.r_curve[i])
            pc = np.asarray(r.box.p_curve[i])
            a = analyse_curve(px, rc, pc)

            ap50 = float(r.box.ap50[i])
            rows.append(dict(model=model, format=fmt, cls=cname,
                             ap50=round(ap50, 4),
                             ap5095=round(float(r.box.ap[i]), 4),
                             maxf1_recall=round(a["maxf1_recall"], 4),
                             maxf1_prec=round(a["maxf1_prec"], 4),
                             maxf1_conf=round(a["maxf1_conf"], 4),
                             recall_max=round(a["recall_max"], 4),
                             prec_at_recall_max=round(a["prec_at_recall_max"], 4),
                             bound_reachable=int(a["reachable"]),
                             conf_for_bound=round(a["conf_for_bound"], 4)
                                 if a["reachable"] else "",
                             prec_at_bound=round(a["prec_at_bound"], 4)
                                 if a["reachable"] else ""))
            curves[f"{model}|{fmt}|{cname}"] = dict(
                px=px.tolist(), recall=rc.tolist(), precision=pc.tolist())

            print(f"  {cname:<20} AP50={ap50:.4f}  "
                  f"maxF1 R={a['maxf1_recall']:.3f}@conf{a['maxf1_conf']:.3f}  "
                  f"Rmax={a['recall_max']:.3f}  "
                  + (f"bound reachable @conf {a['conf_for_bound']:.3f}, "
                     f"prec {a['prec_at_bound']:.3f}"
                     if a["reachable"] else ">>> BOUND UNREACHABLE AT ANY THRESHOLD"))

    out_csv = os.path.join(OUT_DIR, "p1b_workingpoints.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open(os.path.join(OUT_DIR, "p1b_curves.json"), "w") as f:
        json.dump(curves, f)

    # ---------------- 判读 ----------------
    print("\n" + "=" * 78)
    print("  能否靠调阈值把 Psyllid 的 recall 抬过 0.20？")
    print("=" * 78)
    print(f"  {'model':<16}{'fmt':<7}{'AP50':>8}{'maxF1 R':>9}{'R_max':>8}"
          f"{'prec@bound':>12}  verdict")
    print("-" * 78)
    for r in rows:
        if r["cls"] != "Psyllid":
            continue
        if not r["bound_reachable"]:
            v = "无法达到 —— recall 崩塌不是工作点问题"
        elif r["ap50"] < 0.15:
            v = "recall 可达，但 AP50 仍低于判据（AP50 与阈值无关）"
        else:
            v = "!! 调阈值即可满足两条判据"
        print(f"  {r['model']:<16}{r['format']:<7}{r['ap50']:>8.4f}"
              f"{r['maxf1_recall']:>9.3f}{r['recall_max']:>8.3f}"
              f"{str(r['prec_at_bound']):>12}  {v}")

    int8 = [r for r in rows if r["cls"] == "Psyllid" and r["format"] == "INT8"]
    n_reach = sum(r["bound_reachable"] for r in int8)
    n_ap_ok = sum(r["ap50"] >= 0.15 for r in int8)
    print("\n判读：")
    if n_reach == 0:
        print("""  >>> 最强的情形：任何阈值都达不到 recall 0.20。
      §6.2 直接加一句「工作点重调无法恢复」，W5 关闭。""")
    elif n_ap_ok == 0:
        print(f"""  >>> 常见且够用的情形：{n_reach}/{len(int8)} 个模型调阈值能到 recall 0.20，
      但没有一个的 AP50 到得了 0.15。因为 AP50 与阈值无关，判据仍然失败。
      论文要做的是：明说 recall 是 max-F1 工作点值，明说阈值可以换 recall，
      并指出 AP50 才是承重的那条判据。这反而让判据显得更稳健。
      同时报告为达到 recall 0.20 所需付出的 precision。""")
    else:
        print(f"""  >>> 需要正视：{n_ap_ok} 个模型调完阈值两条判据都能过。
      「INT8 移除了这个能力」这句话必须弱化为「在默认工作点下移除」。
      w8a32 的优势要重述为「不需要重调工作点、且 AP50 不降」。""")
    print(f"\n结果：{out_csv}")
    print(f"曲线：{os.path.join(OUT_DIR, 'p1b_curves.json')}（用于画 Fig.5）")


if __name__ == "__main__":
    main()
