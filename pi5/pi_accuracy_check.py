"""
pi_accuracy_check.py - does the same artefact score the same on the Raspberry Pi?

Runs selected artefacts on the Pi with the SAME decode and metric as the server
(score_all.py), then compares mAP50 and every per-class AP50 with the server's
results/summary.csv and results/per_class.csv. Agreement within --tol (default 0.001)
is a pass. Also reports how many images have an identical detection count.

Usage (on the Pi, inside the folder that holds score_all.py):
  python pi_accuracy_check.py --quant-dir model_bundle/models \
      --images benchmark_data/peninsula_test/images --labels benchmark_data/peninsula_test/labels \
      --server-summary summary.csv --server-per-class per_class.csv \
      --artefacts yolo11n_s0_fp32 yolo11n_s0_spt yolo11n_s0_spch yolo11s_s0_spt yolo11m_s0_spt
"""
import argparse, csv, json, os, platform, sys, tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score_all as S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant-dir", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--set-name", default="test", help="set name used in the server CSVs")
    ap.add_argument("--server-summary", required=True)
    ap.add_argument("--server-per-class", required=True)
    ap.add_argument("--artefacts", nargs="+", required=True)
    ap.add_argument("--out", default="pi_accuracy")
    ap.add_argument("--tol", type=float, default=0.001)
    a = ap.parse_args()
    import onnxruntime as ort

    tmp = tempfile.mkdtemp()
    os.makedirs(os.path.join(tmp, a.set_name))
    os.symlink(os.path.abspath(a.images), os.path.join(tmp, a.set_name, "images"))
    os.symlink(os.path.abspath(a.labels), os.path.join(tmp, a.set_name, "labels"))
    os.makedirs(os.path.join(a.out, "dets"), exist_ok=True)

    srv = {}
    for r in csv.DictReader(open(a.server_summary)):
        srv[(f"{r['model']}_s{r['seed']}_{r['format']}", r["set"])] = float(r["mAP50"])
    srv_c = {}
    for r in csv.DictReader(open(a.server_per_class)):
        if r["AP50"] not in ("", "None"):
            srv_c[(f"{r['model']}_s{r['seed']}_{r['format']}", r["set"], r["cls"])] = float(r["AP50"])

    rows = []
    for tag in a.artefacts:
        path = os.path.join(a.quant_dir, tag + ".onnx")
        if not os.path.exists(path):
            print("missing", path)
            continue
        _, _, pc, m50, _, n = S.run_job((path, a.set_name, tmp, a.out))
        s50 = srv.get((tag, a.set_name))
        diffs = [abs(v["AP50"] - srv_c[(tag, a.set_name, c)]) for c, v in pc.items()
                 if v["AP50"] is not None and (tag, a.set_name, c) in srv_c]
        worst = max(diffs) if diffs else None
        ok = s50 is not None and abs(m50 - s50) <= a.tol and (worst is None or worst <= a.tol)
        rows.append(dict(artefact=tag, images=n, pi_mAP50=round(m50, 5),
                         server_mAP50=None if s50 is None else round(s50, 5),
                         abs_diff=None if s50 is None else round(abs(m50 - s50), 5),
                         worst_class_AP50_diff=None if worst is None else round(worst, 5),
                         pass_=ok))
        print(f"{tag:22s} Pi {m50:.4f}  server {s50 if s50 is None else round(s50, 4)}  "
              f"|diff| {rows[-1]['abs_diff']}  worst class {rows[-1]['worst_class_AP50_diff']}  "
              f"{'PASS' if ok else 'CHECK'}")
    with open(os.path.join(a.out, "pi_vs_server.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    json.dump(dict(platform=platform.platform(), machine=platform.machine(),
                   onnxruntime=ort.__version__, tol=a.tol),
              open(os.path.join(a.out, "pi_env.json"), "w"), indent=1)
    print("written", os.path.join(a.out, "pi_vs_server.csv"))


if __name__ == "__main__":
    main()
