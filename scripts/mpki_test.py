# durian-quant -- Copyright (C) 2026 Lin Ding Shan
# Licensed under the GNU Affero General Public License v3.0 or later.
# See LICENSE and NOTICE in the repository root.
import subprocess, json, re, os, sys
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


configs = [
    ("yolo11n_v2.onnx",        "ort",    "YOLO11n ORT FP32"),
    ("yolo11n_v2_int8.onnx",   "ort",    "YOLO11n ORT INT8"),
    ("yolo11n_v2.tflite",      "tflite", "YOLO11n TFL FP32"),
    ("yolo11n_v2_int8.tflite", "tflite", "YOLO11n TFL INT8"),
    ("yolov8n_v2.onnx",        "ort",    "YOLOv8n ORT FP32"),
    ("yolov8n_v2_int8.onnx",   "ort",    "YOLOv8n ORT INT8"),
    ("yolov8n_v2.tflite",      "tflite", "YOLOv8n TFL FP32"),
    ("yolov8n_v2_int8.tflite", "tflite", "YOLOv8n TFL INT8"),
]

def worker():
    cfg = json.loads(os.environ['BENCH_CFG'])
    N = 100
    if cfg['engine'] == 'ort':
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(cfg['path'], sess_options=so, providers=['CPUExecutionProvider'])
        inp = sess.get_inputs()[0]
        dummy = np.random.rand(*inp.shape).astype(np.float32)
        for _ in range(3): sess.run(None, {inp.name: dummy})
        for _ in range(N): sess.run(None, {inp.name: dummy})
    else:
        from ai_edge_litert.interpreter import Interpreter
        interp = Interpreter(model_path=cfg['path'], num_threads=4)
        interp.allocate_tensors()
        inp = interp.get_input_details()[0]
        dummy = np.random.rand(*inp['shape']).astype(np.float32)
        for _ in range(3):
            interp.set_tensor(inp['index'], dummy)
            interp.invoke()
        for _ in range(N):
            interp.set_tensor(inp['index'], dummy)
            interp.invoke()
    print(json.dumps({"n": N}))

if '--worker' in sys.argv:
    worker()
    sys.exit(0)

print(f"{'Config':<25} {'Instructions':>14} {'LLC miss':>12} {'MPKI':>8}")
print("-" * 65)

for model_file, engine, label in configs:
    path = os.path.expanduser(f"~/mlsys_models/{model_file}")
    if not os.path.exists(path):
        print(f"SKIP: {model_file}")
        continue
    env = dict(os.environ)
    env['BENCH_CFG'] = json.dumps({"path": path, "engine": engine})
    cmd = ['perf', 'stat', '-e', 'instructions,ll_cache_miss_rd',
           'python3', os.path.abspath(__file__), '--worker']
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    
    instr = miss = 0
    for line in p.stderr.split('\n'):
        m = re.search(r'([\d,]+)\s+instructions', line)
        if m: instr = int(m.group(1).replace(',', ''))
        m = re.search(r'([\d,]+)\s+ll_cache_miss_rd', line)
        if m: miss = int(m.group(1).replace(',', ''))
    
    mpki = (miss / (instr / 1000)) if instr > 0 else 0
    print(f"{label:<25} {instr:>14,} {miss:>12,} {mpki:>7.2f}")
