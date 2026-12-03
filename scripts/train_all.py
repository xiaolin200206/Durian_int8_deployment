"""
train_all.py - train every detector x seed with one frozen recipe, then export FP32 ONNX.

Runs sequentially and can be restarted: a run whose final weights already exist
is skipped. For each run it keeps:
  runs/<model>_s<seed>/weights/last.pt   final-epoch weights (the ones analysed)
  runs/<model>_s<seed>/weights/best.pt   kept for reference only, never analysed
  runs/<model>_s<seed>/results.csv, args.yaml
  export/<model>_s<seed>_fp32.onnx
and writes manifest.json with SHA-256 of every .pt / .onnx and the environment.

Usage (on the rented GPU):
  pip install ultralytics==8.4.182 onnx onnxruntime
  python train_all.py --data /root/autodl-tmp/quant_v2_data/data.yaml
  python train_all.py --data ... --models yolo11n yolo11s --seeds 0 1 2   # subset
  python train_all.py --data ... --dry-run                                 # print plan only
"""
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time

RECIPE = dict(
    epochs=150, imgsz=640, batch=16, optimizer="AdamW", lr0=1e-3, lrf=0.01,
    momentum=0.9, weight_decay=5e-4, warmup_epochs=3, close_mosaic=10,
    patience=10_000,          # early stopping effectively off: every run completes
    deterministic=True, amp=True, workers=8, plots=False, val=True,
)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def env_info():
    info = {"python": sys.version, "platform": platform.platform()}
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception as e:
        info["torch_error"] = str(e)
    try:
        import ultralytics
        info["ultralytics"] = ultralytics.__version__
    except Exception as e:
        info["ultralytics_error"] = str(e)
    try:
        info["nvidia_smi"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        pass
    return info


def n_epochs_done(run_dir):
    p = os.path.join(run_dir, "results.csv")
    if not os.path.isfile(p):
        return 0
    with open(p) as f:
        return max(0, sum(1 for line in f if line.strip()) - 1)


def adopt_misplaced(project, name, epochs):
    """Ultralytics may nest runs under <cwd>/runs/detect/...; move a finished one home."""
    target = os.path.join(project, name)
    for root in (os.path.join(os.getcwd(), "runs", "detect"), os.path.join(project, "detect")):
        if not os.path.isdir(root):
            continue
        for dp, dn, fn in os.walk(root):
            if os.path.basename(dp) == name and os.path.isfile(os.path.join(dp, "weights", "last.pt")):
                if n_epochs_done(dp) >= epochs and not os.path.exists(target):
                    shutil.move(dp, target)
                    print(f"adopted finished run {dp} -> {target}")
                    return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="path to data.yaml")
    ap.add_argument("--models", nargs="+", default=["yolo11n", "yolo11s", "yolo11m"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--project", default="runs")
    ap.add_argument("--export-dir", default="export")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--epochs", type=int, default=None, help=argparse.SUPPRESS)  # testing only
    a = ap.parse_args()
    if a.epochs:
        RECIPE["epochs"] = a.epochs
    a.project = os.path.abspath(a.project)
    a.export_dir = os.path.abspath(a.export_dir)

    plan = [(m, s) for s in a.seeds for m in a.models]  # seed-major: a full set per seed first
    print("Recipe:", json.dumps(RECIPE))
    print("Plan:", ", ".join(f"{m}_s{s}" for m, s in plan))
    if a.dry_run:
        return
    if not os.path.isfile(a.data):
        sys.exit(f"data.yaml not found: {a.data}")

    from ultralytics import YOLO

    os.makedirs(a.export_dir, exist_ok=True)
    man_path = "manifest.json"
    manifest = json.load(open(man_path)) if os.path.exists(man_path) else {"runs": {}}
    manifest["env"] = env_info()
    manifest["recipe"] = RECIPE
    manifest["data_yaml"] = os.path.abspath(a.data)
    manifest["data_yaml_sha256"] = sha256(a.data)

    for m, s in plan:
        name = f"{m}_s{s}"
        run_dir = os.path.join(a.project, name)
        last = os.path.join(run_dir, "weights", "last.pt")
        onnx_out = os.path.join(a.export_dir, f"{name}_fp32.onnx")
        adopt_misplaced(a.project, name, RECIPE["epochs"])
        finished = os.path.exists(last) and n_epochs_done(run_dir) >= RECIPE["epochs"]
        if not finished:
            if os.path.exists(run_dir):
                shutil.rmtree(run_dir)  # incomplete run: start it again from scratch
            t0 = time.time()
            model = YOLO(f"{m}.pt")
            model.train(data=a.data, seed=s, project=a.project, name=name,
                        exist_ok=False, **RECIPE)
            save_dir = os.path.abspath(str(model.trainer.save_dir))
            if save_dir != run_dir:
                shutil.move(save_dir, run_dir)
                print(f"moved {save_dir} -> {run_dir}")
            manifest["runs"][name] = {"train_seconds": round(time.time() - t0)}
        if n_epochs_done(run_dir) < RECIPE["epochs"] or not os.path.exists(last):
            sys.exit(f"{name}: run did not complete {RECIPE['epochs']} epochs; stopping.")
        rec = manifest["runs"].setdefault(name, {})
        if not os.path.exists(onnx_out):
            YOLO(last).export(format="onnx", imgsz=640, opset=12, dynamic=False,
                              simplify=True, nms=False, half=False)
            produced = os.path.splitext(last)[0] + ".onnx"
            shutil.move(produced, onnx_out)
        rec["epochs_done"] = n_epochs_done(run_dir)
        rec.update({
            "last_pt": last, "last_pt_sha256": sha256(last),
            "fp32_onnx": onnx_out, "fp32_onnx_sha256": sha256(onnx_out),
            "complete": True,
        })
        json.dump(manifest, open(man_path, "w"), indent=1)
        print(f"done {name}")

    print("All runs complete. Copy back: runs/*/weights/last.pt, runs/*/results.csv, "
          "runs/*/args.yaml, export/, manifest.json")


if __name__ == "__main__":
    main()
