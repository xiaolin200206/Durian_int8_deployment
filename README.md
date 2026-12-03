# Static INT8 deployment of YOLO11 durian lesion detectors on a Raspberry Pi 5

Code, manifests and complete results for the paper

> Lim Ding Shan. *Static INT8 deployment of YOLO11 lesion detectors on a Raspberry Pi 5 for
> durian orchard scouting.* Submitted to Computers and Electronics in Agriculture.

The study trains YOLO11n/s/m (3 seeds each) on 1,033 lesion-annotated durian leaf images from
Peninsular Malaysia, exports every model to six ONNX Runtime formats, and measures

* accuracy loss against FP32 of the **same seed** on a capture-group split and two external
  sites (Sabah, 13 trees; Bentong, 8 trees), with a two-level cluster bootstrap;
* latency and **battery-side energy** per inference on a Raspberry Pi 5 CPU;
* four mechanism experiments (content shrink, in-box contrast in quantisation steps,
  simulated per-channel activations, operator exclusion).

All conclusions are for **CPU inference with ONNX Runtime 1.32.0**.

## Headline numbers

| Model | FP32 latency (ms) | SPT latency (ms) | Speed-up | Energy saving | SPT mAP50 loss, Peninsula test (95% CI) |
|---|---|---|---|---|---|
| YOLO11n | 137.7 | 63.0 | 2.19x | 58% | 0.031 (0.019, 0.054) |
| YOLO11s | 348.5 | 126.1 | 2.76x | 67% | 0.025 (0.010, 0.037) |
| YOLO11m | 964.3 | 284.1 | 3.39x | 72% | 0.006 (-0.005, 0.024) |

Every number in the paper is regenerated from `results/` by `scripts/paper_tables.py`.

## Repository layout

```
data/       SHA-256 manifests of every image and label, split assignment, split statistics,
            calibration image list, quantisation and operator-exclusion manifests
scripts/    training, quantisation, scoring, statistics, mechanism experiments, paper tables, figures
pi5/        latency, battery-side energy and accuracy-check scripts run on the Raspberry Pi 5
results/    every result file used in the paper (see results/README below)
figures/    manuscript figures (PNG 300 dpi and PDF)
docs/       REPRODUCE.md (step by step), PROTOCOL_NOTES.md (deviations and checks)
```

### results/

| Path | Content |
|---|---|
| `summary.csv`, `per_class.csv` | mAP50, mAP50:95, per-class AP and image-level recall / false alarm at 0.25 for every model x seed x format x set |
| `step2/crosscheck_coco.csv` | our evaluator vs pycocotools (max difference 1e-16) |
| `step3/T*.csv` | digest tables: FP32 mAP, damage, per-class damage, operating point, shrink |
| `mechanism/levels_*.csv` | in-box levels and contrast per ground-truth box (79,821 rows) |
| `mechanism/simq_*.csv` | simulated W8 / W8A8 per-tensor / W8A8 per-channel |
| `step4/op_exclusion_summary.csv` | operator-exclusion variants and share of SPT loss recovered |
| `step4/cluster_bootstrap/` | two-level (seed x capture group / tree) bootstrap: damage CIs, site and model-size contrasts, raw draws |
| `inference/` | image-level hierarchical bootstrap, threshold sensitivity, activation-damage association |
| `pi5/` | Pi 5 latency (per trial and raw), battery-side energy (summary, raw power samples, idle baselines, manifest), Pi-vs-server accuracy |
| `paper/` | the tables and `numbers.json` quoted in the manuscript |
| `logs/` | console logs of quantisation, mechanism, operator exclusion, bootstrap and Pi runs |

## Quick start: regenerate the paper's numbers and figures

```bash
pip install -r requirements.txt
python scripts/paper_tables.py      # writes results/paper/*.csv and numbers.json
python scripts/make_figures.py      # writes figures/fig1..fig4
```

No GPU, image or model is needed for this step. Re-running the experiments themselves is
described in [docs/REPRODUCE.md](docs/REPRODUCE.md).

## Formats

| Name | Weights | Activations | Kept in float |
|---|---|---|---|
| fp32 | float32 | float32 | reference |
| fp16 | float16 | float16 | Resize + converter default block list |
| dyn | int8 per-channel | dynamic | non-matrix operators |
| spt | int8 per-tensor | uint8 per-tensor | decode tail |
| spc | int8 per-channel | uint8 per-tensor | decode tail |
| spch | int8 per-channel | uint8 per-tensor | whole detection head |
| spt_full (diagnostic) | int8 per-tensor | uint8 per-tensor | nothing: returns no detections |

## Data and models

Images, labels and the 9 trained models with their 54 ONNX files will be released on acceptance
at [archive DOI to be added]. Until then, `data/*manifest.csv` lists the SHA-256 of every image and
normalised label file so that the release can be verified byte for byte.

## Licence

Code: MIT (see `LICENSE`). Data and models: CC BY 4.0 on release.

## Citation

See `CITATION.cff`.
