# One Class Dies: A Class-Selective Quantization Failure in Small-Target Edge Detection

Measurement artifacts, analysis code, and model definitions for the paper.

Post-training INT8 quantization is the default recommendation for edge
deployment. On a battery-powered Raspberry Pi 5 every hardware metric endorses
it: 2.9–4.2× lower latency than FP32, 74–82% less energy per image, 80–82%
fewer last-level cache misses. On a 9-class durian pest dataset it also
removes a capability, and does so in a way aggregate accuracy hides — six of
seven evaluable classes stay deployable and exactly one, the same one on every
backbone, falls below usability.

---

## Verify the paper without running anything

Every quantitative claim in the paper is recomputed from the released CSVs:

```bash
python3 analysis/verify_claims.py
```

```
  79 passed, 0 failed
```

No dataset, no weights, no hardware. Pure arithmetic over `results/`. If a
number in the paper cannot be reproduced from the released data, this script
says so and exits non-zero.

Regenerate the figures:

```bash
python3 analysis/make_figures.py     # -> fig_axes.pdf, fig_size.pdf
```

---

## What is and is not released

| | |
|---|---|
| ✅ All measurement CSVs | latency, power, PMU counters, per-class accuracy, PR working points, thermal trace |
| ✅ Model architecture definitions | `models/*.yaml`, `models/dwstack.py` |
| ✅ Every measurement and evaluation script | `scripts/` |
| ✅ Raw run logs | `logs/`, ANSI-stripped |
| ✅ Analysis and verification code | `analysis/` |
| ❌ The durian pest dataset | proprietary, commercial project |
| ❌ Fine-tuned weights | derived from the proprietary dataset |

The pipeline is fully runnable on any YOLO-format detection dataset. Point
`data.yaml` at your own data and every script works unchanged.

---

## Layout

```
models/       DurianDet architecture definitions + the DWStack block
scripts/      measurement and evaluation, in the order they were run
results/      every CSV the paper draws on
  litert/     accuracy + latency + power (the main tables)
  ort/        ONNX Runtime latency, cache counters, thread ablation
  thermal/    30-minute sustained-inference trace, 4 Hz
  training/   COCO pre-training and durian fine-tuning curves
analysis/     verify_claims.py, make_figures.py
logs/         raw stdout from every run
```

### Key result files

| File | Feeds |
|---|---|
| `results/litert/results_AB.csv` | Table IV — the activation-width ladder |
| `results/litert/perclass_all.csv` | Tables II, III — per-class accuracy, damage ranking |
| `results/litert/p1b_workingpoints.csv` | R_max and p@R<sub>0.2</sub> columns |
| `results/litert/p1b_curves.json` | full precision–recall curves, 1000 points per class |
| `results/ort/mlsys_results_v4.csv` | ORT FP32 latency + PMU counters |
| `results/ort/mlsys_results_quant2.csv` | ORT FP16/INT8 |
| `results/ort/mlsys_results_threads.csv` | 1/2/4-thread ablation |
| `results/thermal/thermal_profile.csv` | 7,556 samples of temp / freq / latency / power |

---

## Reproducing on your own data

### 1. Register the DWStack block with Ultralytics

The DurianDet variants use a depthwise-separable block that is not in stock
Ultralytics. Two steps:

```bash
cp models/dwstack.py  <site-packages>/ultralytics/nn/dwstack.py
```

then in `ultralytics/nn/tasks.py`, add the import and register `DWStack` in
the two module frozensets inside `parse_model`:

```python
from ultralytics.nn.dwstack import DWBlock, DWStack     # near the other imports

base_modules = frozenset({ ..., A2C2f, DWStack })       # ~line 1925
repeat_modules = frozenset({ ..., A2C2f, DWStack })     # ~line 1945
```

The YOLO11/YOLOv8 baselines need no patch.

### 2. Train

```bash
yolo train model=models/duriandet_s.yaml data=coco.yaml epochs=100 imgsz=640
yolo train model=runs/.../best.pt data=your_data.yaml epochs=50 imgsz=640
```

Our COCO pre-training reached 90–92% of published reference mAP50-95 for the
three off-the-shelf backbones (`results/training/*_coco_results.csv`), which
is the sanity check that the low target-domain baseline is a property of the
data and not of undertrained models.

### 3. Export the four numerical formats

FP32, w8a32 (INT8 weights / FP32 activations), w8a16 (INT8 weights / INT16
activations), and INT8 (full integer), all via the Ultralytics TFLite
exporter with a target-domain representative dataset.

### 4. Measure

Run on the target device, on battery, governor `performance`:

```bash
python3 scripts/bench_and_eval.py      # accuracy + latency + power, 3x100 inferences
python3 scripts/perclass_eval.py       # per-class AP50 / AP50-95 for all configs
python3 scripts/working_points.py      # R_max and p@R0.2 from the PR curves
python3 scripts/bench_ort_vs_litert.py # runtime comparison with PMU counters
python3 scripts/thermal_profile.py     # 30-minute sustained-load trace
python3 scripts/mpki_test.py           # cache-counter sanity check
```

`scripts/calibration_ablation.py` runs the min-max vs percentile vs entropy
comparison discussed in Section VII-A as an untested control; it is included
because it is the experiment most likely to qualify the paper's conclusion,
and we would rather ship it than describe it.

---

## Two measurement notes that cost us a claim

Both are documented in the paper; they are repeated here because both are
easy to hit with standard tooling.

**Per-class recall is reported at a single global operating point.** Common
detection evaluation code picks one confidence threshold — the argmax of the
smoothed *mean* F1 curve across all classes — and reports every class's
precision and recall there. A rare class's reported recall therefore says as
much about the other classes as about itself. An earlier version of this work
built a finding on such a number and had to withdraw it: at its own maximum-F1
point, the class in question never crosses any bound on any model.
`scripts/working_points.py` extracts the threshold-free quantities instead.

**The thermal trace is contaminated, in the safe direction.** A second
inference process ran concurrently for the first 1,662 s of the 1,800 s trace,
putting per-inference latency at 233 ms against 116 ms for the profiled
process alone. The SoC held 2400 MHz at every one of 7,556 samples regardless,
which makes the no-throttling conclusion conservative rather than invalid. We
report it as measured rather than trimming the trace.

---

## Environment

Raspberry Pi 5 (BCM2712, 4×Cortex-A76 @ 2.4 GHz, 2 MB shared L3, 8 GB
LPDDR4X), 72 Wh UPS HAT with I²C fuel gauge, charger disconnected.
LiteRT 2.1.6 with XNNPACK delegate; ONNX Runtime 1.27.0 CPUExecutionProvider;
Ultralytics 8.4.112. Training on a single RTX 4090, Ultralytics 8.4.102,
PyTorch 2.8.0 + CUDA 12.8.

```bash
pip install -r requirements.txt
```

`analysis/verify_claims.py` needs only the Python standard library.

---

## Citation

```bibtex
@inproceedings{lin2026oneclass,
  title     = {One Class Dies: A Class-Selective Quantization Failure
               in Small-Target Edge Detection},
  author    = {Lin, Ding Shan},
  booktitle = {Proc. IEEE Int. Conf. Parallel and Distributed Systems (ICPADS)},
  year      = {2026}
}
```

## License

**Code: AGPL-3.0.** You may use, modify and redistribute it, but if you
distribute a modified version — or run one as a network service — you must
release your source under the same license. This is deliberate: the work
supports an ongoing commercial deployment, and AGPL keeps derivative work
open. It is also the license Ultralytics uses, which `models/dwstack.py` is
built against.

**Measurement data (`results/`, `logs/`): CC BY 4.0.** Reuse freely, cite the
paper.

**Not licensed, not included:** the durian pest dataset and the weights
fine-tuned on it. `models/*.yaml` are architecture definitions only, no
learned parameters.

If AGPL does not suit your use, contact the author about alternative terms.

See `LICENSE` and `NOTICE`.
