#!/usr/bin/env python3
# durian-quant -- Copyright (C) 2026 Lin Ding Shan
# Licensed under the GNU Affero General Public License v3.0 or later.
# See LICENSE and NOTICE in the repository root.
"""
ORT vs TFLite INT8 Cache Benchmark
Proves whether INT8 cache penalty is ORT-specific or fundamental to ARM INT8.
"""
import os, sys, json, time, re, csv, subprocess, threading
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


MODELS_DIR = MODELS_DIR

# ORT FP32 vs ORT INT8 vs TFLite FP32 vs TFLite INT8
EXPERIMENTS = [
    # (model_file, engine, label)
    ("yolo11n_v2.onnx",         "ort",    "yolo11n_ort_fp32"),
    ("yolo11n_v2_int8.onnx",    "ort",    "yolo11n_ort_int8"),
    ("yolo11n_v2.tflite",       "tflite", "yolo11n_tfl_fp32"),
    ("yolo11n_v2_int8.tflite",  "tflite", "yolo11n_tfl_int8"),
    ("yolov8n_v2.onnx",         "ort",    "yolov8n_ort_fp32"),
    ("yolov8n_v2_int8.onnx",    "ort",    "yolov8n_ort_int8"),
    ("yolov8n_v2.tflite",       "tflite", "yolov8n_tfl_fp32"),
    ("yolov8n_v2_int8.tflite",  "tflite", "yolov8n_tfl_int8"),
]

N_IMAGES = 200
N_TRIALS = 3
COOLDOWN = 30
IMGSZ = 640
THREADS = 4
CSV_FILE = f"{OUT_DIR}/mlsys_results_tflite.csv"
UPS_ADDR = 0x2D

def read_temp():
    try:
        return float(open("/sys/class/thermal/thermal_zone0/temp").read()) / 1000
    except:
        return 0

def read_throttle():
    try:
        out = subprocess.check_output(['vcgencmd', 'get_throttled'], text=True).strip()
        return int(out.split('=')[1], 16) & 0xF
    except:
        return 0

def read_power():
    try:
        import smbus2
        bus = smbus2.SMBus(1)
        data = bus.read_i2c_block_data(UPS_ADDR, 0x20, 0x0C)
        bus.close()
        voltage = (data[0] | data[1] << 8) / 1000.0
        current = data[2] | data[3] << 8
        if current > 0x7FFF:
            current -= 0xFFFF
        current = current / 1000.0
        soc = data[4] | data[5] << 8
        power = voltage * abs(current)
        on_battery = (current < 0)
        return voltage, current, power, soc, on_battery
    except:
        return 0, 0, 0, 0, False

class PowerSampler:
    def __init__(self, interval=0.1):
        self.interval = interval
        self.samples = []
        self._stop = False
        self._thread = None
    def start(self):
        self._stop = False
        self.samples = []
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
    def _run(self):
        while not self._stop:
            t = time.time()
            v, i, p, soc, on_bat = read_power()
            self.samples.append({'t': t, 'p': p, 'on_bat': on_bat})
            time.sleep(self.interval)
    def stop(self):
        self._stop = True
        if self._thread:
            self._thread.join(timeout=2)
    def slice(self, t_start, t_end):
        window = [s for s in self.samples if t_start <= s['t'] <= t_end]
        if not window:
            return 0, 0, False
        return float(np.mean([s['p'] for s in window])), len(window), all(s['on_bat'] for s in window)

def worker():
    cfg = json.loads(os.environ['BENCH_CFG'])
    model_path = cfg['model_path']
    engine = cfg['engine']
    n_images = cfg['n_images']
    threads = cfg['threads']

    if engine == 'ort':
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess = ort.InferenceSession(model_path, sess_options=so,
                                     providers=['CPUExecutionProvider'])
        inp_name = sess.get_inputs()[0].name
        inp_shape = sess.get_inputs()[0].shape
        dummy = np.random.randint(0, 255, inp_shape, dtype=np.uint8).astype(np.float32) / 255.0
        run_fn = lambda: sess.run(None, {inp_name: dummy})

    elif engine == 'tflite':
        from ai_edge_litert.interpreter import Interpreter
        interp = Interpreter(model_path=model_path, num_threads=threads)
        interp.allocate_tensors()
        inp_detail = interp.get_input_details()[0]
        inp_shape = inp_detail['shape']
        inp_dtype = inp_detail['dtype']
        if inp_dtype == np.uint8:
            dummy = np.random.randint(0, 255, inp_shape, dtype=np.uint8)
        elif inp_dtype == np.int8:
            dummy = np.random.randint(-128, 127, inp_shape, dtype=np.int8)
        else:
            dummy = np.random.rand(*inp_shape).astype(np.float32)
        interp.set_tensor(inp_detail['index'], dummy)
        def run_fn():
            interp.set_tensor(inp_detail['index'], dummy)
            interp.invoke()

    # Warmup
    for _ in range(5):
        run_fn()

    # Timed
    lat = []
    peak_temp = read_temp()
    t_start = time.time()
    for _ in range(n_images):
        st = time.perf_counter()
        run_fn()
        lat.append((time.perf_counter() - st) * 1000)
        if len(lat) % 50 == 0:
            t = read_temp()
            if t > peak_temp:
                peak_temp = t
    t_end = time.time()

    print(json.dumps({
        'lat_mean': float(np.mean(lat)),
        'lat_median': float(np.median(lat)),
        'lat_p95': float(np.percentile(lat, 95)),
        'lat_std': float(np.std(lat)),
        'peak_temp': peak_temp,
        'throttle': read_throttle(),
        'n_inf': len(lat),
        't_start': t_start,
        't_end': t_end,
        'engine': engine,
    }))

def run_trial(model_path, engine, sampler):
    env = dict(os.environ)
    env['BENCH_CFG'] = json.dumps({
        'model_path': model_path,
        'engine': engine,
        'n_images': N_IMAGES,
        'threads': THREADS,
    })
    cmd = [
        'perf', 'stat', '-e',
        'l2d_cache,l2d_cache_refill,l3d_cache,ll_cache_miss_rd',
        'python3', os.path.abspath(__file__), '--worker'
    ]
    sampler.start()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    sampler.stop()

    res = {}
    for line in p.stdout.splitlines():
        if line.strip().startswith('{'):
            res.update(json.loads(line))
    for ev in ['l2d_cache', 'l2d_cache_refill', 'l3d_cache', 'll_cache_miss_rd']:
        m = re.search(r'([\d,]+)\s+' + ev + r'(?::u)?\b', p.stderr)
        if m:
            res[ev] = int(m.group(1).replace(',', ''))
    if 't_start' in res and 't_end' in res:
        mean_power, n_samples, on_bat = sampler.slice(res['t_start'], res['t_end'])
        duration = res['t_end'] - res['t_start']
        n_inf = res.get('n_inf', N_IMAGES)
        res['mean_power_w'] = mean_power
        res['energy_per_img_j'] = (mean_power * duration / n_inf) if n_inf > 0 else 0
        res['on_battery'] = on_bat
    if 'lat_mean' not in res:
        print(f"  WARNING: failed. stderr: {p.stderr[-300:]}")
    return res

if __name__ == '__main__':
    if '--worker' in sys.argv:
        worker()
        sys.exit(0)

    # Check governor
    govs = []
    for c in sorted(os.listdir('/sys/devices/system/cpu/')):
        gf = f'/sys/devices/system/cpu/{c}/cpufreq/scaling_governor'
        if os.path.exists(gf):
            govs.append(open(gf).read().strip())
    print(f"Governor: {set(govs)}")

    v, i, p, soc, on_bat = read_power()
    print(f"Battery: {v:.2f}V {soc}% [{'ON BATTERY' if on_bat else 'CHARGING'}]")

    print(f"\nORT vs TFLite INT8 Cache Benchmark")
    print(f"Experiments: {len(EXPERIMENTS)}, Images: {N_IMAGES}, Trials: {N_TRIALS}")
    print(f"Output: {CSV_FILE}\n")

    with open(CSV_FILE, 'w', newline='') as f:
        csv.writer(f).writerow([
            'label', 'engine', 'format', 'trial',
            'lat_mean_ms', 'lat_median_ms', 'lat_p95_ms',
            'l2d_cache', 'l2d_cache_refill', 'l3d_cache', 'll_cache_miss_rd',
            'miss_rate_%', 'mean_power_w', 'energy_per_img_j',
            'peak_temp',
        ])

    sampler = PowerSampler(interval=0.1)

    for model_file, engine, label in EXPERIMENTS:
        model_path = os.path.join(MODELS_DIR, model_file)
        if not os.path.exists(model_path):
            print(f"SKIP: {model_file} not found")
            continue

        fmt = "int8" if "int8" in model_file else "fp32"
        print(f"=== {label} ({engine} {fmt}) ===")

        for trial in range(N_TRIALS):
            temp = read_temp()
            while temp > 55:
                print(f"  Waiting to cool ({temp:.1f}C)...")
                time.sleep(10)
                temp = read_temp()

            print(f"  Trial {trial+1}/{N_TRIALS} (temp={temp:.1f}C)...", end=' ', flush=True)
            res = run_trial(model_path, engine, sampler)

            l2d = res.get('l2d_cache', 0)
            miss = res.get('ll_cache_miss_rd', 0)
            miss_rate = (miss / l2d * 100) if l2d > 0 else 0
            power = res.get('mean_power_w', 0)
            epj = res.get('energy_per_img_j', 0)

            print(f"mean={res.get('lat_mean',0):.1f}ms  "
                  f"LLC={miss:,}  rate={miss_rate:.1f}%  "
                  f"power={power:.2f}W  E/img={epj:.3f}J")

            with open(CSV_FILE, 'a', newline='') as f:
                csv.writer(f).writerow([
                    label, engine, fmt, trial + 1,
                    f"{res.get('lat_mean',0):.1f}",
                    f"{res.get('lat_median',0):.1f}",
                    f"{res.get('lat_p95',0):.1f}",
                    res.get('l2d_cache', 0),
                    res.get('l2d_cache_refill', 0),
                    res.get('l3d_cache', 0),
                    res.get('ll_cache_miss_rd', 0),
                    f"{miss_rate:.2f}",
                    f"{power:.3f}",
                    f"{epj:.4f}",
                    f"{res.get('peak_temp',0):.1f}",
                ])

        print(f"  Cooling {COOLDOWN}s...")
        time.sleep(COOLDOWN)

    # Summary
    print(f"\n{'='*85}")
    print(f"{'Label':<25} {'Engine':>6} {'Fmt':>5} {'Mean ms':>8} {'LLC miss':>14} {'Rate%':>7}")
    print(f"{'-'*85}")

    from collections import defaultdict
    agg = defaultdict(lambda: {'mean':[], 'miss':[], 'rate':[]})
    with open(CSV_FILE) as f:
        for row in csv.DictReader(f):
            agg[row['label']]['mean'].append(float(row['lat_mean_ms']))
            agg[row['label']]['miss'].append(int(row['ll_cache_miss_rd']))
            agg[row['label']]['rate'].append(float(row['miss_rate_%']))

    for model_file, engine, label in EXPERIMENTS:
        if label in agg:
            d = agg[label]
            fmt = "int8" if "int8" in label else "fp32"
            print(f"{label:<25} {engine:>6} {fmt:>5} {np.mean(d['mean']):>7.1f}ms "
                  f"{int(np.mean(d['miss'])):>13,} {np.mean(d['rate']):>6.1f}%")

    print(f"\nResults saved to {CSV_FILE}")
