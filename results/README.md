# Measurement data

> Licensed **CC BY 4.0** — reuse freely, cite the paper. (The code in this repository is AGPL-3.0; see `../NOTICE`.)

Every CSV the paper draws on. `python3 ../analysis/verify_claims.py`
recomputes all 79 quantitative claims from these files.

## litert/ — the main tables

**`results_AB.csv`** — 4 models × 4 formats. Latency, power, energy (each the
mean±std of three trials of 100 inferences with a 20 s cooldown), plus overall
and Psyllid/leafhopper accuracy. Source of Table IV.

**`perclass_all.csv`** — 4 models × 3 formats × 9 classes. AP50-95, AP50,
precision, recall. `evaluable=0` marks the two classes voided by the label
defect described in the paper. Source of Tables II and III.

**`p1b_workingpoints.csv`** — threshold-free quantities extracted from the
precision–recall curves for Psyllid and leafhopper:

| Column | Meaning |
|---|---|
| `maxf1_recall`, `maxf1_prec` | at the class's *own* max-F1 point |
| `recall_max` | recall as confidence → 0, i.e. the coverage ceiling |
| `prec_at_recall_max` | precision at that ceiling |
| `conf_for_bound`, `prec_at_bound` | highest threshold reaching recall 0.20, and its precision |

Note these differ from the framework's reported `recall`, which is taken at a
single threshold shared by all classes. See the README's measurement notes.

**`p1b_curves.json`** — the full curves. `px` is the confidence axis
(1000 points, 0→1); `recall` and `precision` are per-class values at IoU 0.5.

## ort/ — ONNX Runtime and cache

`mlsys_results_v4.csv` FP32, 6 models, 4 threads, with PMU counters.
`mlsys_results_quant2.csv` FP16 and INT8 for the same models.
`mlsys_results_quant.csv` earlier FP16 batch.
`mlsys_results_threads.csv` 1/2/4-thread ablation.
`mlsys_results_cache.csv` ORT vs LiteRT, FP32 vs INT8, with LLC counters.

Cache columns: `ll_cache_miss_rd` absolute misses per image;
`miss_rate_%` per-access rate. The paper reports both because they rank INT8
oppositely. `on_battery` flags one YOLO11s row logged on charger.

## thermal/ — sustained load

`thermal_profile.csv`, 7,556 samples at ~4 Hz over 1,800 s: `t_s`, `temp_c`,
`freq_mhz`, `lat_ms`, `power_w`. A second inference process ran concurrently
for t < 1662 s; latency steps from 233 ms to 116 ms at that boundary. CPU
frequency reads 2400 MHz at every sample.

## training/ — sanity check

`*_coco_results.csv` 100-epoch from-scratch COCO pre-training.
`*_finetune_results.csv` fine-tuning on the target domain. The final-epoch
mAP50-95 in the COCO files is what establishes that the backbones reach
90–92% of published reference accuracy.
