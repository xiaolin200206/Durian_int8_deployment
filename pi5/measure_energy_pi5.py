#!/usr/bin/env python3
"""Battery-side energy benchmark for ONNX models on Raspberry Pi 5.

Designed for Waveshare UPS HAT (E). It launches Waveshare's official ups.py as
a read-only telemetry source, measures continuous CPU inference in randomized
blocks, and checkpoints every completed block. Preprocessing and session setup
are excluded from the measured interval.
"""

from __future__ import annotations

import argparse
import csv
import gc
import glob
import json
import math
import os
import platform
import random
import re
import statistics
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

import numpy as np


FINAL_FORMATS = ["fp32", "fp16", "dyn", "spt", "spc", "spch"]

SUMMARY_FIELDS = [
    "run_id", "baseline_id", "trial", "model", "seed", "format", "artefact",
    "start_unix", "stop_unix", "seconds", "inferences", "throughput_fps",
    "power_samples", "battery_voltage_mean_v", "battery_current_mean_a",
    "battery_power_mean_w", "battery_power_sd_w", "battery_power_median_w",
    "battery_percent_start", "battery_percent_end", "capacity_start_mah",
    "capacity_end_mah", "energy_abs_j", "energy_abs_wh",
    "energy_abs_j_per_inference", "idle_power_w",
    "incremental_power_w", "energy_incremental_j",
    "energy_incremental_j_per_inference", "temp_before_c", "temp_after_c",
    "arm_hz_after", "throttled_before", "throttled_after",
    "pmic_rail_power_before_w", "pmic_rail_power_after_w",
]

RAW_FIELDS = [
    "run_id", "baseline_id", "trial", "model", "seed", "format", "artefact",
    "sample_unix", "relative_s", "battery_voltage_v", "battery_current_a",
    "battery_power_w", "battery_percent", "remaining_capacity_mah",
    "vbus_voltage_v", "vbus_current_a", "vbus_power_w",
    "cell1_v", "cell2_v", "cell3_v", "cell4_v",
]

IDLE_FIELDS = [
    "baseline_id", "trial", "start_unix", "stop_unix", "seconds",
    "power_samples", "battery_voltage_mean_v", "battery_current_mean_a",
    "battery_power_mean_w", "battery_power_sd_w", "battery_percent_start",
    "battery_percent_end", "remaining_capacity_start_mah",
    "remaining_capacity_end_mah", "temp_start_c", "temp_end_c",
    "throttled_start", "throttled_end",
]


def sh(args):
    try:
        return subprocess.run(
            args, capture_output=True, text=True, timeout=10, check=False
        ).stdout.strip()
    except Exception:
        return ""


def board_state():
    temp_raw = sh(["vcgencmd", "measure_temp"])
    mt = re.search(r"([-+]?\d+(?:\.\d+)?)", temp_raw)
    temp = float(mt.group(1)) if mt else float("nan")
    clock_raw = sh(["vcgencmd", "measure_clock", "arm"])
    throttled_raw = sh(["vcgencmd", "get_throttled"])
    return {
        "temp_c": temp,
        "arm_hz": clock_raw.split("=")[-1] if "=" in clock_raw else clock_raw,
        "throttled": throttled_raw.split("=")[-1] if "=" in throttled_raw else throttled_raw,
        "pmic_rail_power_w": pmic_rail_power(),
    }


def pmic_rail_power():
    text = sh(["vcgencmd", "pmic_read_adc"])
    amps, volts = {}, {}
    for line in text.splitlines():
        m = re.search(r"^\s*(\S+)_A\s+current\(\d+\)=([0-9.]+)A", line)
        if m:
            amps[m.group(1)] = float(m.group(2))
        m = re.search(r"^\s*(\S+)_V\s+volt\(\d+\)=([0-9.]+)V", line)
        if m:
            volts[m.group(1)] = float(m.group(2))
    common = amps.keys() & volts.keys()
    return float(sum(amps[k] * volts[k] for k in common)) if common else float("nan")


class UpsSampler:
    """Parse timestamped samples from Waveshare's official ups.py stdout."""

    def __init__(self, script):
        self.script = str(Path(script).expanduser().resolve())
        self.samples = []
        self.messages = []
        self.lock = threading.Lock()
        self.process = None
        self.thread = None

    def start(self):
        if not Path(self.script).is_file():
            raise FileNotFoundError(f"UPS script not found: {self.script}")
        self.process = subprocess.Popen(
            ["/usr/bin/python3", "-u", self.script],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def _reader(self):
        current = {}
        assert self.process is not None and self.process.stdout is not None
        for raw in self.process.stdout:
            line = raw.strip()
            if not line:
                self._finalize(current)
                current = {}
                continue
            self.messages.append((time.time(), line))
            patterns = [
                ("vbus_voltage_v", r"^VBUS Voltage\s+(-?\d+(?:\.\d+)?)mV$", 1e-3),
                ("vbus_current_a", r"^VBUS Current\s+(-?\d+(?:\.\d+)?)mA$", 1e-3),
                ("vbus_power_w", r"^VBUS Power\s+(-?\d+(?:\.\d+)?)mW$", 1e-3),
                ("battery_voltage_v", r"^Battery Voltage\s+(-?\d+(?:\.\d+)?)\s*mV$", 1e-3),
                ("battery_current_a", r"^Battery Current\s+(-?\d+(?:\.\d+)?)\s*mA$", 1e-3),
                ("battery_percent", r"^Battery Percent\s+(-?\d+(?:\.\d+)?)%$", 1.0),
                ("remaining_capacity_mah", r"^Remaining Capacity\s+(-?\d+(?:\.\d+)?)\s*mAh$", 1.0),
                ("cell1_v", r"^Cell Voltage1\s+(-?\d+(?:\.\d+)?)\s*mV$", 1e-3),
                ("cell2_v", r"^Cell Voltage2\s+(-?\d+(?:\.\d+)?)\s*mV$", 1e-3),
                ("cell3_v", r"^Cell Voltage3\s+(-?\d+(?:\.\d+)?)\s*mV$", 1e-3),
                ("cell4_v", r"^Cell Voltage4\s+(-?\d+(?:\.\d+)?)\s*mV$", 1e-3),
            ]
            for key, pattern, scale in patterns:
                m = re.match(pattern, line)
                if m:
                    current[key] = float(m.group(1)) * scale
                    break
        self._finalize(current)

    def _finalize(self, sample):
        if "battery_voltage_v" not in sample or "battery_current_a" not in sample:
            return
        sample = dict(sample)
        sample["timestamp"] = time.time()
        # Negative current is discharge according to Waveshare documentation.
        sample["battery_power_w"] = sample["battery_voltage_v"] * max(
            0.0, -sample["battery_current_a"]
        )
        with self.lock:
            self.samples.append(sample)

    def wait_ready(self, minimum=2, timeout=20):
        end = time.time() + timeout
        while time.time() < end:
            with self.lock:
                if len(self.samples) >= minimum:
                    return
            if self.process and self.process.poll() is not None:
                raise RuntimeError("Waveshare ups.py stopped before telemetry became ready")
            time.sleep(0.2)
        raise TimeoutError("Timed out waiting for UPS telemetry")

    def latest_timestamp(self):
        with self.lock:
            return self.samples[-1]["timestamp"] if self.samples else 0.0

    def wait_newer_than(self, timestamp, timeout=5):
        end = time.time() + timeout
        while time.time() < end:
            if self.latest_timestamp() > timestamp:
                return
            time.sleep(0.1)
        raise TimeoutError("No fresh UPS sample")

    def snapshot(self, start, stop):
        with self.lock:
            return [dict(s) for s in self.samples if start <= s["timestamp"] <= stop]

    def recent(self, n=3):
        with self.lock:
            return [dict(s) for s in self.samples[-n:]]

    def stop(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
        if self.thread:
            self.thread.join(timeout=2)


def append_rows(path, fieldnames, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            w.writeheader()
        w.writerows(rows)
        f.flush()
        os.fsync(f.fileno())


def read_rows(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def sample_stats(samples):
    if len(samples) < 2:
        raise RuntimeError(f"Too few UPS samples: {len(samples)}")
    powers = np.asarray([s["battery_power_w"] for s in samples], dtype=float)
    volts = np.asarray([s["battery_voltage_v"] for s in samples], dtype=float)
    currents = np.asarray([s["battery_current_a"] for s in samples], dtype=float)
    discharge_fraction = float(np.mean(currents < -0.02))
    if discharge_fraction < 0.90:
        raise RuntimeError(
            "Battery was not consistently discharging. Unplug the Type-C charging input."
        )
    return {
        "n": len(samples),
        "power_mean": float(powers.mean()),
        "power_sd": float(powers.std(ddof=1)),
        "power_median": float(np.median(powers)),
        "voltage_mean": float(volts.mean()),
        "current_mean": float(currents.mean()),
        "percent_start": samples[0].get("battery_percent", float("nan")),
        "percent_end": samples[-1].get("battery_percent", float("nan")),
        "capacity_start": samples[0].get("remaining_capacity_mah", float("nan")),
        "capacity_end": samples[-1].get("remaining_capacity_mah", float("nan")),
    }


def raw_rows_for(samples, meta, start):
    rows = []
    for s in samples:
        row = dict(meta)
        row.update({
            "sample_unix": f"{s['timestamp']:.6f}",
            "relative_s": f"{s['timestamp'] - start:.6f}",
            "battery_voltage_v": s.get("battery_voltage_v", ""),
            "battery_current_a": s.get("battery_current_a", ""),
            "battery_power_w": s.get("battery_power_w", ""),
            "battery_percent": s.get("battery_percent", ""),
            "remaining_capacity_mah": s.get("remaining_capacity_mah", ""),
            "vbus_voltage_v": s.get("vbus_voltage_v", ""),
            "vbus_current_a": s.get("vbus_current_a", ""),
            "vbus_power_w": s.get("vbus_power_w", ""),
            "cell1_v": s.get("cell1_v", ""),
            "cell2_v": s.get("cell2_v", ""),
            "cell3_v": s.get("cell3_v", ""),
            "cell4_v": s.get("cell4_v", ""),
        })
        rows.append(row)
    return rows


def wait_for_temperature(max_temp, max_wait=900):
    start = time.time()
    while True:
        state = board_state()
        if state["throttled"] not in ("", "0x0"):
            raise RuntimeError(f"Throttle/undervoltage flag detected: {state['throttled']}")
        if not np.isfinite(state["temp_c"]) or state["temp_c"] <= max_temp:
            return state
        if time.time() - start > max_wait:
            raise TimeoutError(f"Temperature did not fall below {max_temp} C")
        print(f"Cooling: {state['temp_c']:.1f} C > {max_temp:.1f} C", flush=True)
        time.sleep(10)


def write_aggregate(summary_path, aggregate_path):
    rows = read_rows(summary_path)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["model"], int(r["seed"]), r["format"], r["artefact"])].append(r)

    fields = [
        "model", "seed", "format", "artefact", "trials_completed",
        "battery_power_mean_w", "battery_power_ci_low", "battery_power_ci_high",
        "energy_abs_j_per_inference_mean", "energy_abs_j_per_inference_ci_low",
        "energy_abs_j_per_inference_ci_high",
        "energy_incremental_j_per_inference_mean",
        "energy_incremental_j_per_inference_ci_low",
        "energy_incremental_j_per_inference_ci_high", "throughput_fps_mean",
    ]

    def mean_ci(values):
        x = np.asarray(values, dtype=float)
        mean = float(x.mean())
        if len(x) < 2:
            return mean, float("nan"), float("nan")
        # Student-t 97.5th percentiles; formal run uses n=3 (df=2).
        table = {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706}
        tcrit = table.get(len(x) - 1, 1.96)
        half = tcrit * float(x.std(ddof=1)) / math.sqrt(len(x))
        return mean, mean - half, mean + half

    out = []
    for (model, seed, fmt, artefact), rs in sorted(groups.items()):
        p = mean_ci([float(r["battery_power_mean_w"]) for r in rs])
        ea = mean_ci([float(r["energy_abs_j_per_inference"]) for r in rs])
        ei = mean_ci([float(r["energy_incremental_j_per_inference"]) for r in rs])
        out.append({
            "model": model, "seed": seed, "format": fmt, "artefact": artefact,
            "trials_completed": len(rs),
            "battery_power_mean_w": p[0], "battery_power_ci_low": p[1],
            "battery_power_ci_high": p[2],
            "energy_abs_j_per_inference_mean": ea[0],
            "energy_abs_j_per_inference_ci_low": ea[1],
            "energy_abs_j_per_inference_ci_high": ea[2],
            "energy_incremental_j_per_inference_mean": ei[0],
            "energy_incremental_j_per_inference_ci_low": ei[1],
            "energy_incremental_j_per_inference_ci_high": ei[2],
            "throughput_fps_mean": statistics.mean(float(r["throughput_fps"]) for r in rs),
        })

    aggregate_path = Path(aggregate_path)
    aggregate_path.parent.mkdir(parents=True, exist_ok=True)
    with aggregate_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant-dir", default="model_bundle/models")
    ap.add_argument("--images", default="benchmark_data/peninsula_test/images")
    ap.add_argument("--score-dir", default="model_bundle/metadata")
    ap.add_argument("--ups-script", default="~/UPS_HAT_E_official/UPS_HAT_E/ups.py")
    ap.add_argument("--out-prefix", default="results_pi5/energy_pi5")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n", type=int, default=161)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--idle-seconds", type=float, default=30.0)
    ap.add_argument("--cooldown", type=float, default=5.0)
    ap.add_argument("--max-start-temp", type=float, default=75.0)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--formats", nargs="*", default=FINAL_FORMATS)
    ap.add_argument("--min-battery-percent", type=float, default=25.0)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.score_dir).resolve()))
    import score_all as S
    import onnxruntime as ort

    prefix = Path(args.out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    summary_path = Path(str(prefix) + "_summary.csv")
    raw_path = Path(str(prefix) + "_power_raw.csv")
    idle_path = Path(str(prefix) + "_idle.csv")
    aggregate_path = Path(str(prefix) + "_aggregate.csv")
    manifest_path = Path(str(prefix) + "_manifest.json")

    models = []
    for p in sorted(glob.glob(os.path.join(args.quant_dir, "*.onnx"))):
        if p.endswith("_pre.onnx"):
            continue
        model, seed, fmt = S.parse_tag(os.path.basename(p)[:-5])
        tag = f"{model}_s{seed}"
        if fmt in args.formats and (not args.models or tag in args.models):
            models.append((p, model, seed, fmt))
    if not models:
        raise SystemExit("No matching ONNX artefacts")

    image_paths = sorted(
        p for p in glob.glob(os.path.join(args.images, "*"))
        if os.path.splitext(p)[1].lower() in {".jpg", ".jpeg", ".png"}
    )[:args.n]
    if not image_paths:
        raise SystemExit("No benchmark images")
    print(f"Preprocessing {len(image_paths)} images once...", flush=True)
    xs32 = [S.letterbox(p)[0] for p in image_paths]
    xs16 = None

    completed = {
        (int(r["trial"]), r["model"], int(r["seed"]), r["format"])
        for r in read_rows(summary_path)
    }

    manifest = {
        "created_unix": time.time(), "platform": platform.platform(),
        "machine": platform.machine(), "python": platform.python_version(),
        "onnxruntime": ort.__version__, "providers": ort.get_available_providers(),
        "threads": args.threads, "images": len(image_paths), "warmup": args.warmup,
        "duration_seconds": args.duration, "trials": args.trials,
        "idle_seconds_per_trial": args.idle_seconds, "cooldown_seconds": args.cooldown,
        "seed": args.seed, "formats": args.formats, "artefacts": len(models),
        "energy_boundary": "Waveshare UPS HAT (E) battery side",
        "power_definition": "battery_voltage * abs(negative discharge current)",
        "preprocessing_excluded": True, "session_creation_excluded": True,
        "resume_completed_at_start": len(completed),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    sampler = UpsSampler(args.ups_script)
    sampler.start()
    try:
        sampler.wait_ready(minimum=2, timeout=20)
        recent = sampler.recent(2)
        initial = sample_stats(recent)
        if initial["percent_end"] < args.min_battery_percent:
            raise RuntimeError(
                f"Battery too low: {initial['percent_end']}% < {args.min_battery_percent}%"
            )
        max_vbus_input = max(s.get("vbus_current_a", 0.0) for s in recent)
        if max_vbus_input > 0.05:
            raise RuntimeError(
                f"Type-C input current detected ({max_vbus_input:.3f} A). Unplug charging input."
            )
        print(
            f"UPS ready: {initial['voltage_mean']:.3f} V, "
            f"{initial['current_mean']:.3f} A, {initial['power_mean']:.3f} W, "
            f"{initial['percent_end']:.0f}%",
            flush=True,
        )

        run_counter = len(completed)
        total_blocks = len(models) * args.trials
        for trial in range(args.trials):
            state0 = wait_for_temperature(args.max_start_temp)
            baseline_id = f"trial{trial}_{int(time.time())}"
            print(
                f"Trial {trial}: idle baseline for {args.idle_seconds:.0f} s...",
                flush=True,
            )
            last = sampler.latest_timestamp()
            sampler.wait_newer_than(last, timeout=5)
            idle_start = time.time()
            time.sleep(args.idle_seconds)
            idle_stop = time.time()
            idle_samples = sampler.snapshot(idle_start, idle_stop)
            idle_stats = sample_stats(idle_samples)
            state1 = board_state()
            append_rows(idle_path, IDLE_FIELDS, [{
                "baseline_id": baseline_id, "trial": trial,
                "start_unix": f"{idle_start:.6f}", "stop_unix": f"{idle_stop:.6f}",
                "seconds": f"{idle_stop-idle_start:.6f}",
                "power_samples": idle_stats["n"],
                "battery_voltage_mean_v": idle_stats["voltage_mean"],
                "battery_current_mean_a": idle_stats["current_mean"],
                "battery_power_mean_w": idle_stats["power_mean"],
                "battery_power_sd_w": idle_stats["power_sd"],
                "battery_percent_start": idle_stats["percent_start"],
                "battery_percent_end": idle_stats["percent_end"],
                "remaining_capacity_start_mah": idle_stats["capacity_start"],
                "remaining_capacity_end_mah": idle_stats["capacity_end"],
                "temp_start_c": state0["temp_c"], "temp_end_c": state1["temp_c"],
                "throttled_start": state0["throttled"],
                "throttled_end": state1["throttled"],
            }])
            print(f"Idle battery power: {idle_stats['power_mean']:.3f} W", flush=True)

            order = list(models)
            random.Random(args.seed + trial).shuffle(order)
            for p, model, seed, fmt in order:
                key = (trial, model, seed, fmt)
                if key in completed:
                    print(f"SKIP completed trial {trial} {model}_s{seed}_{fmt}", flush=True)
                    continue
                before = wait_for_temperature(args.max_start_temp)
                if args.cooldown > 0:
                    time.sleep(args.cooldown)

                sess = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
                inp = sess.get_inputs()[0]
                if "float16" in inp.type:
                    if xs16 is None:
                        xs16 = [x.astype(np.float16) for x in xs32]
                    xs = xs16
                else:
                    xs = xs32
                for x in xs[:args.warmup]:
                    sess.run(None, {inp.name: x})

                last = sampler.latest_timestamp()
                sampler.wait_newer_than(last, timeout=5)
                start_unix = time.time()
                start_mono = time.perf_counter()
                end_mono = start_mono + args.duration
                count = 0
                while time.perf_counter() < end_mono:
                    sess.run(None, {inp.name: xs[count % len(xs)]})
                    count += 1
                stop_unix = time.time()
                seconds = stop_unix - start_unix
                after = board_state()
                samples = sampler.snapshot(start_unix, stop_unix)
                stats = sample_stats(samples)
                if stats["percent_end"] < args.min_battery_percent:
                    raise RuntimeError(f"Battery fell below {args.min_battery_percent}%")
                if after["throttled"] not in ("", "0x0"):
                    raise RuntimeError(f"Throttle/undervoltage detected: {after['throttled']}")

                mean_power = stats["power_mean"]
                energy_j = mean_power * seconds
                incremental_power = max(0.0, mean_power - idle_stats["power_mean"])
                incremental_j = incremental_power * seconds
                run_id = f"t{trial}_{model}_s{seed}_{fmt}_{int(start_unix)}"
                meta = {
                    "run_id": run_id, "baseline_id": baseline_id, "trial": trial,
                    "model": model, "seed": seed, "format": fmt,
                    "artefact": os.path.basename(p),
                }
                append_rows(raw_path, RAW_FIELDS, raw_rows_for(samples, meta, start_unix))
                row = dict(meta)
                row.update({
                    "start_unix": f"{start_unix:.6f}", "stop_unix": f"{stop_unix:.6f}",
                    "seconds": f"{seconds:.6f}", "inferences": count,
                    "throughput_fps": count / seconds, "power_samples": stats["n"],
                    "battery_voltage_mean_v": stats["voltage_mean"],
                    "battery_current_mean_a": stats["current_mean"],
                    "battery_power_mean_w": mean_power,
                    "battery_power_sd_w": stats["power_sd"],
                    "battery_power_median_w": stats["power_median"],
                    "battery_percent_start": stats["percent_start"],
                    "battery_percent_end": stats["percent_end"],
                    "capacity_start_mah": stats["capacity_start"],
                    "capacity_end_mah": stats["capacity_end"],
                    "energy_abs_j": energy_j, "energy_abs_wh": energy_j / 3600,
                    "energy_abs_j_per_inference": energy_j / count,
                    "idle_power_w": idle_stats["power_mean"],
                    "incremental_power_w": incremental_power,
                    "energy_incremental_j": incremental_j,
                    "energy_incremental_j_per_inference": incremental_j / count,
                    "temp_before_c": before["temp_c"], "temp_after_c": after["temp_c"],
                    "arm_hz_after": after["arm_hz"],
                    "throttled_before": before["throttled"],
                    "throttled_after": after["throttled"],
                    "pmic_rail_power_before_w": before["pmic_rail_power_w"],
                    "pmic_rail_power_after_w": after["pmic_rail_power_w"],
                })
                append_rows(summary_path, SUMMARY_FIELDS, [row])
                completed.add(key)
                run_counter += 1
                write_aggregate(summary_path, aggregate_path)
                print(
                    f"[{run_counter}/{total_blocks}] trial {trial} {os.path.basename(p)} "
                    f"{count} inf, {count/seconds:.2f} fps, {mean_power:.3f} W, "
                    f"{energy_j/count:.4f} J/inf, {after['temp_c']:.1f} C",
                    flush=True,
                )
                del sess
                gc.collect()

        print("DONE", flush=True)
        print(f"written {summary_path}", flush=True)
        print(f"written {raw_path}", flush=True)
        print(f"written {idle_path}", flush=True)
        print(f"written {aggregate_path}", flush=True)
    finally:
        sampler.stop()


if __name__ == "__main__":
    main()
