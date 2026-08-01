# durian-quant -- Copyright (C) 2026 Lin Ding Shan
# Licensed under the GNU Affero General Public License v3.0 or later.
# See LICENSE and NOTICE in the repository root.
from ultralytics import YOLO
import time, numpy as np, subprocess, csv, os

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


def read_power():
    try:
        import smbus2
        bus = smbus2.SMBus(1)
        d = bus.read_i2c_block_data(0x2d, 0x20, 0x06)
        bus.close()
        v = (d[0] | d[1] << 8) / 1000.0
        c = d[2] | d[3] << 8
        if c > 0x7FFF: c -= 0xFFFF
        return v * abs(c / 1000.0)
    except: return 0

MD = MODELS_DIR

# ============ PART 1: w8a16 / w8a32 精度+性能 ============
print("\n" + "#"*70)
print("# PART 1: INTERMEDIATE PRECISION FORMATS")
print("#"*70)

for fname, label in [
    ("yolo11n_v2_w8a16", "YOLO11n w8a16"),
    ("yolo11n_v2_w8a32", "YOLO11n w8a32"),
    ("yolov8n_v2_w8a16", "YOLOv8n w8a16"),
    ("yolov8n_v2_w8a32", "YOLOv8n w8a32"),
]:
    path = f"{MD}/{fname}.tflite"
    if not os.path.exists(path):
        print(f"SKIP {label}: file not found")
        continue
    print(f"\n{'='*60}\n  {label}\n{'='*60}")
    YOLO(path, task="detect").val(data=DATA_YAML,
                                   imgsz=640, device="cpu",
                                   project=f"runs/{fname}", name="val")
    from ai_edge_litert.interpreter import Interpreter
    it = Interpreter(model_path=path, num_threads=4); it.allocate_tensors()
    inp = it.get_input_details()[0]
    dummy = np.random.rand(*inp['shape']).astype(np.float32) if inp['dtype']==np.float32 \
            else np.random.randint(0,255,inp['shape'],dtype=inp['dtype'])
    for _ in range(3): it.set_tensor(inp['index'],dummy); it.invoke()
    lats, pows = [], []
    for _ in range(50):
        p = read_power(); t = time.perf_counter()
        it.set_tensor(inp['index'],dummy); it.invoke()
        lats.append((time.perf_counter()-t)*1000); pows.append(p)
    ml, mp = np.mean(lats), np.mean(pows)
    print(f"  >>> PERF: {ml:.1f}ms, {mp:.2f}W, {mp*ml/1000:.3f} J/img")

# ============ PART 2: 混淆矩阵 ============
print("\n" + "#"*70)
print("# PART 2: CONFUSION MATRIX (Psyllid vs leafhopper)")
print("#"*70)
YOLO(f"{MD}/yolo11n_v2.pt").val(data=DATA_YAML,
                                 imgsz=640, device="cpu", plots=True,
                                 project="runs/confusion", name="val")
print("Confusion matrix: ~/runs/confusion/val/confusion_matrix_normalized.png")

# ============ PART 3: 热特性 30 分钟 ============
print("\n" + "#"*70)
print("# PART 3: THERMAL PROFILE (30 min sustained FP32)")
print("#"*70)
from ai_edge_litert.interpreter import Interpreter
it = Interpreter(model_path=f"{MD}/yolo11n_v2.tflite", num_threads=4)
it.allocate_tensors()
inp = it.get_input_details()[0]
dummy = np.random.rand(*inp['shape']).astype(np.float32)
rows = []; t0 = time.time()
while time.time()-t0 < 1800:
    try:
        temp = float(subprocess.check_output(['vcgencmd','measure_temp']).decode().split('=')[1].split("'")[0])
        freq = int(subprocess.check_output(['vcgencmd','measure_clock','arm']).decode().split('=')[1])/1e6
    except: temp, freq = 0, 0
    t1 = time.perf_counter()
    it.set_tensor(inp['index'],dummy); it.invoke()
    lat = (time.perf_counter()-t1)*1000
    rows.append({'t_s':round(time.time()-t0,1),'temp_c':temp,'freq_mhz':round(freq),
                 'lat_ms':round(lat,2),'power_w':round(read_power(),2)})
    if len(rows) % 200 == 0:
        print(f"  {time.time()-t0:.0f}s: {temp:.1f}C, {freq:.0f}MHz, {lat:.1f}ms")
with open(f"{OUT_DIR}/thermal_profile.csv",'w',newline='') as f:
    w = csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
temps = [r['temp_c'] for r in rows]; lats2 = [r['lat_ms'] for r in rows]
print(f"\n  THERMAL SUMMARY:")
print(f"    Start temp: {temps[0]:.1f}C -> End: {temps[-1]:.1f}C (max {max(temps):.1f}C)")
print(f"    Start lat: {np.mean(lats2[:50]):.1f}ms -> End: {np.mean(lats2[-50:]):.1f}ms")
print(f"    Throttled: {'YES' if np.mean(lats2[-50:]) > np.mean(lats2[:50])*1.05 else 'NO'}")
print(f"    Saved: ~/thermal_profile.csv")

print("\n" + "#"*70)
print("# ALL EXPERIMENTS COMPLETE")
print("#"*70)
