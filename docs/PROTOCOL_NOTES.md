# Protocol notes, checks and deviations

This file records every decision a reader might question, so it does not have to be inferred
from the code.

## Fixed settings (identical for every model, seed, format and site)

* Split rule: camera-counter gap 3, pHash distance 10, seed 0.
* Training recipe and the use of final-epoch weights (no checkpoint selection).
* Calibration: 200 training images, seed 0, min-max.
* Evaluation: confidence 0.001, class-aware NMS IoU 0.7, max 300 detections, COCO 101-point AP;
  operating point 0.25; classes with < 30 positive images not judged.
* Main tolerances: mAP50 loss <= 0.02, image-level recall drop <= 0.05, faster than FP32.

## Checks

* Every image and label verified by SHA-256 against `data/data_manifest.csv` before use.
* No capture group spans two subsets (`data/split_manifest.csv`).
* Calibration images come from the training split only; the script refuses other folders.
* Every quantised file is run on calibration images and its finite outputs, output shape and
  maximum class score are recorded (`data/quant_manifest.json`, field `check`); a maximum class
  score of 0 (as for `spt_full`) marks a broken export.
* Our AP implementation matches pycocotools to 1e-16 (`results/step2/crosscheck_coco.csv`).
* The same files scored on the Pi 5 and on the server differ by at most 0.0018 mAP50
  (`results/pi5/pi_vs_server.csv`).
* No Pi 5 measurement was thermally throttled (`throttled` flags all `0x0`; clock 2.4 GHz).

## Known pitfall turned into a check

Quantising the YOLO11 output concatenation (pixel box coordinates with 0-1 class scores) with one
scale sets every class score to zero. The diagnostic `spt_full` format reproduces this (mAP50 = 0
everywhere). All static formats exclude the 24-node decode tail.

## Deviations

* Energy run: after a resume, the per-block start-temperature threshold was lowered from 75 C to
  70 C. No block was throttled.
* UPS telemetry samples at about 0.5 Hz (29-30 samples per 60 s block), so energy is measured per
  block, not per inference.
* The server latency step of `run_step3.sh` did not complete; all reported latencies are from the
  Raspberry Pi 5.

## Interpretation limits

* With 8 Bentong trees, percentile bootstrap intervals are approximate.
* `share_draws_gt_0` in the bootstrap tables is a descriptive proportion, not a p-value.
* Under a looser counter gap of 10, 74% of validation and test images would share a group with
  training images; the Peninsula test set measures new capture bursts, not new orchards.
