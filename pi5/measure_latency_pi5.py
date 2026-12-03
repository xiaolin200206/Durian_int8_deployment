"""
measure_latency.py - per-image latency of every artefact on the machine it runs on
(Raspberry Pi 5 or the server CPU), with ONNX Runtime CPU.

Protocol: single-image batch, the same N evaluation images for every artefact,
W warm-up inferences, T trials per artefact, artefact order shuffled per trial
(seeded). Latency = session.run wall time (preprocessing excluded; it is the same
for every format). On a Raspberry Pi the die temperature, ARM clock and
get_throttled are logged before and after every trial.

Optional energy mode: --continuous MINUTES runs one artefact back to back for that
long and logs start/stop timestamps and the inference count, so total energy can be
read from an external USB power meter (Wh at start and stop) and divided by the count.

Usage:
  python measure_latency.py --quant-dir quant --images quant_v2_data/test/images \
      --out latency_pi5.csv [--threads 4] [--n 200] [--warmup 20] [--trials 3]
      [--formats fp32 fp16 dyn spt spc spch] [--models yolo11n_s0 yolo11s_s0]
  python measure_latency.py --quant-dir quant --images quant_v2_data/test/images \
      --continuous 30 --models yolo11n_s0 --formats spt --out energy_log.csv
"""
import argparse, csv, glob, json, os, platform, random, shutil, subprocess, time

import numpy as np

import score_all as S


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ""


def board_state():
    st = {}
    if shutil.which("vcgencmd"):
        st["temp"] = sh(["vcgencmd", "measure_temp"]).replace("temp=", "")
        st["arm_hz"] = sh(["vcgencmd", "measure_clock", "arm"]).split("=")[-1]
        st["throttled"] = sh(["vcgencmd", "get_throttled"]).split("=")[-1]
    else:
        t = "/sys/class/thermal/thermal_zone0/temp"
        if os.path.exists(t):
            st["temp"] = f"{int(open(t).read()) / 1000:.1f}'C"
    return st


def main():
    import onnxruntime as ort
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant-dir", default="quant")
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--formats", nargs="*", default=["fp32", "fp16", "dyn", "spt", "spc", "spch"])
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--continuous", type=float, default=None, help="minutes, energy mode")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    arts = []
    for p in sorted(glob.glob(os.path.join(a.quant_dir, "*.onnx"))):
        if p.endswith("_pre.onnx"):
            continue
        mdl, seed, fmt = S.parse_tag(os.path.basename(p)[:-5])
        if fmt in a.formats and (not a.models or f"{mdl}_s{seed}" in a.models):
            arts.append(p)
    imgs = sorted(p for p in glob.glob(os.path.join(a.images, "*"))
                  if os.path.splitext(p)[1].lower() in {".jpg", ".jpeg", ".png"})[:a.n]
    xs = [S.letterbox(p)[0] for p in imgs]
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    env = {"platform": platform.platform(), "machine": platform.machine(),
           "onnxruntime": ort.__version__, "threads": a.threads,
           "cpu": sh(["bash", "-c", "lscpu | grep 'Model name' | head -1"]),
           "governor": sh(["bash", "-c", "cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"])}
    print(json.dumps(env))
    print(f"{len(arts)} artefacts, {len(xs)} images, {a.trials} trials")

    if a.continuous:
        p = arts[0]
        sess = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name
        for x in xs[:a.warmup]:
            sess.run(None, {name: x})
        input(f"Note the power meter reading (Wh), then press Enter to start {os.path.basename(p)}")
        t0, n, end = time.time(), 0, time.time() + a.continuous * 60
        while time.time() < end:
            sess.run(None, {name: xs[n % len(xs)]})
            n += 1
        t1 = time.time()
        print(f"Stopped after {n} inferences in {t1 - t0:.1f} s. Note the meter reading now.")
        with open(a.out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["artefact", "start_unix", "stop_unix", "inferences", "seconds", "env"])
            w.writerow([os.path.basename(p), t0, t1, n, round(t1 - t0, 2), json.dumps(env)])
        return

    rows = []
    raw_rows = []
    rnd = random.Random(a.seed)
    for t in range(a.trials):
        order = arts[:]
        rnd.shuffle(order)
        for p in order:
            sess = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
            name = sess.get_inputs()[0].name
            for x in xs[:a.warmup]:
                sess.run(None, {name: x})
            before = board_state()
            lat = []
            start_unix = time.time()
            for x in xs:
                t0 = time.perf_counter()
                sess.run(None, {name: x})
                lat.append((time.perf_counter() - t0) * 1000)
            stop_unix = time.time()
            after = board_state()
            mdl, seed, fmt = S.parse_tag(os.path.basename(p)[:-5])
            lat = np.array(lat)
            for image_i, latency_ms in enumerate(lat):
                raw_rows.append(dict(
                    model=mdl,
                    seed=seed,
                    format=fmt,
                    trial=t,
                    image_index=image_i,
                    image=os.path.basename(imgs[image_i]),
                    latency_ms=round(float(latency_ms), 6),
                ))
            rows.append(dict(model=mdl, seed=seed, format=fmt, trial=t,
                             start_unix=start_unix, stop_unix=stop_unix,
                             median_ms=round(float(np.median(lat)), 3),
                             p95_ms=round(float(np.percentile(lat, 95)), 3),
                             mean_ms=round(float(lat.mean()), 3), n=len(lat),
                             temp_before=before.get("temp", ""), temp_after=after.get("temp", ""),
                             arm_hz_after=after.get("arm_hz", ""),
                             throttled_after=after.get("throttled", "")))
            print(f"trial {t} {os.path.basename(p):28s} median {rows[-1]['median_ms']:8.2f} ms "
                  f"p95 {rows[-1]['p95_ms']:8.2f}  {after}")
            del sess
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    raw_out = os.path.splitext(a.out)[0] + "_raw.csv"
    with open(raw_out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(raw_rows[0]))
        w.writeheader()
        w.writerows(raw_rows)
    json.dump(env, open(os.path.splitext(a.out)[0] + "_env.json", "w"), indent=1)
    print("written", a.out)
    print("written", raw_out)


if __name__ == "__main__":
    main()
