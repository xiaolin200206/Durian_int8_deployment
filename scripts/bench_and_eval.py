#!/usr/bin/env python3
# durian-quant -- Copyright (C) 2026 Lin Ding Shan
# Licensed under the GNU Affero General Public License v3.0 or later.
# See LICENSE and NOTICE in the repository root.
"""
run_A_B.py  —  補齊 w8a32/w8a16 到四個模型 + 所有 LiteRT 配置跑 3 trials 取 std

在 Pi 5 上跑，務必先拔充電線。
    for c in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor; do
        echo performance | sudo tee $c > /dev/null; done
    nohup python3 ~/run_A_B.py > ~/run_A_B.log 2>&1 &
    tail -f ~/run_A_B.log
"""
import os, time, csv, json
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


MD   = MODELS_DIR
DATA = DATA_YAML
OUT  = f"{OUT_DIR}/results_AB.csv"
TRIALS = 3
N_TIMED = 100          # inferences per trial

# (file stem, model label, format label)
CONFIGS = [
    ("yolo11n_v2",            "YOLO11n",        "FP32"),
    ("yolo11n_v2_w8a32",      "YOLO11n",        "w8a32"),
    ("yolo11n_v2_w8a16",      "YOLO11n",        "w8a16"),
    ("yolo11n_v2_int8_cal",   "YOLO11n",        "INT8"),
    ("yolov8n_v2",            "YOLOv8n",        "FP32"),
    ("yolov8n_v2_w8a32",      "YOLOv8n",        "w8a32"),
    ("yolov8n_v2_w8a16",      "YOLOv8n",        "w8a16"),
    ("yolov8n_v2_int8_cal",   "YOLOv8n",        "INT8"),
    ("duriandet_s_v2",        "DurianDet-s",    "FP32"),
    ("duriandet_s_v2_w8a32",  "DurianDet-s",    "w8a32"),
    ("duriandet_s_v2_w8a16",  "DurianDet-s",    "w8a16"),
    ("duriandet_s_v2_int8",   "DurianDet-s",    "INT8"),
    ("duriandet_s_p2_v2",       "DurianDet-s-P2", "FP32"),
    ("duriandet_s_p2_v2_w8a32", "DurianDet-s-P2", "w8a32"),
    ("duriandet_s_p2_v2_w8a16", "DurianDet-s-P2", "w8a16"),
    ("duriandet_s_p2_v2_int8",  "DurianDet-s-P2", "INT8"),
]


def read_power():
    """Battery V x |I| via UPS HAT fuel gauge. Returns watts, 0 on failure."""
    try:
        import smbus2
        bus = smbus2.SMBus(1)
        d = bus.read_i2c_block_data(0x2d, 0x20, 0x06)
        bus.close()
        v = (d[0] | d[1] << 8) / 1000.0
        c = d[2] | d[3] << 8
        if c > 0x7FFF:
            c -= 0xFFFF
        return v * abs(c / 1000.0)
    except Exception:
        return 0.0


def on_battery():
    try:
        import smbus2
        bus = smbus2.SMBus(1)
        d = bus.read_i2c_block_data(0x2d, 0x20, 0x06)
        bus.close()
        c = d[2] | d[3] << 8
        if c > 0x7FFF:
            c -= 0xFFFF
        soc = d[4] | d[5] << 8
        return c < 0, soc
    except Exception:
        return False, -1


def timed_trials(path):
    """3 trials x N_TIMED inferences. Returns dict of mean/std for latency, power, energy."""
    from ai_edge_litert.interpreter import Interpreter
    lat_means, pow_means = [], []
    for t in range(TRIALS):
        it = Interpreter(model_path=path, num_threads=4)
        it.allocate_tensors()
        inp = it.get_input_details()[0]
        if inp["dtype"] == np.float32:
            dummy = np.random.rand(*inp["shape"]).astype(np.float32)
        else:
            dummy = np.random.randint(0, 255, inp["shape"], dtype=inp["dtype"])
        for _ in range(5):                       # warm-up
            it.set_tensor(inp["index"], dummy); it.invoke()
        lats, pows = [], []
        for _ in range(N_TIMED):
            p = read_power()
            t0 = time.perf_counter()
            it.set_tensor(inp["index"], dummy); it.invoke()
            lats.append((time.perf_counter() - t0) * 1000.0)
            pows.append(p)
        lat_means.append(float(np.mean(lats)))
        pow_means.append(float(np.mean(pows)))
        del it
        time.sleep(20)                           # let the SoC settle between trials
    lm, ls = float(np.mean(lat_means)), float(np.std(lat_means))
    pm, ps = float(np.mean(pow_means)), float(np.std(pow_means))
    return dict(lat_mean=lm, lat_std=ls, pow_mean=pm, pow_std=ps,
                j_mean=pm * lm / 1000.0,
                j_std=abs(pm * lm / 1000.0) * ((ls / lm if lm else 0) ** 2 +
                                               (ps / pm if pm else 0) ** 2) ** 0.5,
                trials=lat_means)


def perclass(path, proj):
    """Per-class AP50-95 / AP50 / P / R via Ultralytics val."""
    from ultralytics import YOLO
    r = YOLO(path, task="detect").val(
        data=DATA, imgsz=640, device="cpu", project=proj, name="val", verbose=False)
    names = r.names if hasattr(r, "names") else {}
    out = {}
    try:
        for i, ci in enumerate(r.box.ap_class_index):
            out[names.get(int(ci), str(ci))] = dict(
                ap5095=float(r.box.maps[int(ci)]),
                ap50=float(r.box.ap50[i]),
                p=float(r.box.p[i]),
                rec=float(r.box.r[i]))
    except Exception as e:
        print("   per-class parse failed:", e)
    out["_overall"] = dict(ap5095=float(r.box.map), ap50=float(r.box.map50),
                           p=float(r.box.mp), rec=float(r.box.mr))
    return out


def main():
    bat, soc = on_battery()
    print(f"Battery: {'ON BATTERY' if bat else '*** CHARGING — UNPLUG NOW ***'}  SoC={soc}%")
    if not bat:
        print("Refusing to run on charger. Unplug and restart.")
        return
    if soc < 40:
        print(f"SoC {soc}% too low for a 2h run. Charge first.")
        return

    rows = []
    for stem, model, fmt in CONFIGS:
        path = f"{MD}/{stem}.tflite"
        if not os.path.exists(path):
            print(f"\nSKIP {model} {fmt}: {stem}.tflite not found")
            continue
        print(f"\n{'='*64}\n  {model}  {fmt}\n{'='*64}")

        pc = perclass(path, f"runs/AB_{stem}")
        ps = pc.get("Psyllid", {})
        lh = pc.get("leafhopper_damage", {})
        ov = pc["_overall"]
        print(f"  overall  AP50-95 {ov['ap5095']:.4f}  AP50 {ov['ap50']:.4f}")
        print(f"  Psyllid  AP50-95 {ps.get('ap5095',0):.4f}  AP50 {ps.get('ap50',0):.4f}  R {ps.get('rec',0):.4f}")

        tm = timed_trials(path)
        print(f"  latency  {tm['lat_mean']:.1f} +/- {tm['lat_std']:.1f} ms   trials {['%.1f'%x for x in tm['trials']]}")
        print(f"  power    {tm['pow_mean']:.2f} +/- {tm['pow_std']:.2f} W")
        print(f"  energy   {tm['j_mean']:.3f} +/- {tm['j_std']:.3f} J/img")

        rows.append(dict(
            model=model, format=fmt,
            lat_ms=round(tm["lat_mean"], 2), lat_std=round(tm["lat_std"], 2),
            power_w=round(tm["pow_mean"], 3), power_std=round(tm["pow_std"], 3),
            j_img=round(tm["j_mean"], 4), j_std=round(tm["j_std"], 4),
            overall_ap5095=round(ov["ap5095"], 4), overall_ap50=round(ov["ap50"], 4),
            psyllid_ap5095=round(ps.get("ap5095", 0), 4),
            psyllid_ap50=round(ps.get("ap50", 0), 4),
            psyllid_recall=round(ps.get("rec", 0), 4),
            leafhopper_ap50=round(lh.get("ap50", 0), 4),
            leafhopper_recall=round(lh.get("rec", 0), 4),
        ))
        with open(OUT, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)

    print(f"\n{'='*64}\nDONE — {len(rows)} configs written to {OUT}\n{'='*64}")
    print(f"\n{'Model':<16}{'Fmt':<8}{'ms':>16}{'J/img':>14}{'Psyl AP50':>11}{'Psyl R':>9}")
    for r in rows:
        print(f"{r['model']:<16}{r['format']:<8}"
              f"{r['lat_ms']:>9.1f}+/-{r['lat_std']:<4.1f}"
              f"{r['j_img']:>8.3f}+/-{r['j_std']:<5.3f}"
              f"{r['psyllid_ap50']:>11.3f}{r['psyllid_recall']:>9.3f}")


if __name__ == "__main__":
    main()
