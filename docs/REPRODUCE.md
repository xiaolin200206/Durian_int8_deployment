# Reproducing the study

Paths default to the training server layout (`/root/autodl-tmp/...`). Set `WORK` and `SEARCH`
to your own folders before running the shell scripts.

## 0. Environment

* Training / quantisation / scoring: Linux, one NVIDIA GPU, Python 3.10+, `ultralytics==8.4.182`,
  `onnx==1.23.2`, `onnxruntime==1.32.0` (installed into an isolated venv by `run_quant_v2.sh`).
* Device: Raspberry Pi 5, Raspberry Pi OS (Linux 6.18, aarch64), Python 3.13, `onnxruntime==1.32.0`,
  Waveshare UPS HAT (E) for battery-side energy.

## 1. Data audit and split

```bash
python scripts/make_audit_pack.py <dataset folder or zip> peninsula/      # manifest.csv with sha256 + pHash
python scripts/make_split.py peninsula/manifest.csv peninsula/labels_pack out_gap3 --gap 3 --phash 10 --seed 0
```

Produces `split_manifest.csv` and `split_stats.json` (copies in `data/`): 191 capture groups,
720 / 152 / 161 images, no group spans two subsets.

## 2. Build the dataset and train (step 1)

```bash
WORK=/path/work SEARCH=/path/images bash scripts/run_quant_v2.sh
```

`find_and_build.py` locates every image by SHA-256, verifies the label hash against
`data/data_manifest.csv`, and builds `quant_v2_data/{train,val,test,sabah}`. `train_all.py` trains
YOLO11n/s/m x seeds 0-2 with one frozen recipe (150 epochs, final-epoch weights) and exports FP32 ONNX.
Bentong is added with `add_external.py` (verified against `data/bentong_manifest.csv`).

## 3. Quantise and score (step 2)

```bash
bash scripts/run_step2.sh
```

`quantize_all.py` writes all formats (calibration: 200 training images, seed 0, list hashed in
`data/calibration_images.txt`) and checks every file on calibration images only. `score_all.py`
scores every file on val, test, Sabah and Bentong. `crosscheck_coco.py` compares with pycocotools.

## 4. Mechanism experiments and server latency (step 3)

```bash
bash scripts/run_step3.sh
```

Content shrink (`mechanism.py shrink`), scoring of the shrunk sets, in-box levels/contrast
(`mechanism.py levels`) and simulated quantisation (`mechanism.py simq`) for every run.

## 5. Operator exclusion and cluster bootstrap (step 4)

```bash
bash scripts/run_step4.sh
```

`op_exclusion.py` builds six SPT variants per n/s model, `op_summary.py` summarises them,
`cluster_bootstrap.py` runs the two-level bootstrap (1,000 draws).

## 6. Raspberry Pi 5

```bash
python pi5/measure_latency_pi5.py --quant-dir quant --images test/images --out latency_pi5.csv --threads 4 --warmup 20 --trials 3
python pi5/measure_energy_pi5.py ...        # see --help; 60 s blocks, 3 trials, idle baseline
python pi5/pi_accuracy_check.py ...          # scores selected files on the Pi and compares with the server
```

## 7. Inference statistics and paper tables

```bash
python scripts/stats_inference.py ...        # image-level bootstrap, threshold sensitivity, activation association
python scripts/paper_tables.py
python scripts/make_figures.py
```
