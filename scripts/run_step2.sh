#!/usr/bin/env bash
# run_step2.sh - quantise every trained model and score every artefact.
# Safe to run repeatedly: finished artefacts and cached detections are reused,
# so it can be run after seed 0 finishes and again after all runs finish.
#   bash run_step2.sh            # all models exported so far
#   WORKERS=4 bash run_step2.sh  # fewer CPU workers while training is still running
set -euo pipefail
WORK=${WORK:-/root/autodl-tmp/quant_v2}
WORKERS=${WORKERS:-10}
SETS="val test sabah"
[ -d quant_v2_data/bentong ] && SETS="$SETS bentong"
cd "$WORK"
source /etc/network_turbo 2>/dev/null || true
venv/bin/pip install -q onnxconverter-common pycocotools

ls export/*_fp32.onnx >/dev/null 2>&1 || { echo "no exported models yet"; exit 1; }

echo "== quantising"
venv/bin/python -W ignore quantize_all.py --export-dir export \
  --calib-dir quant_v2_data/train/images --out quant \
  --formats fp32 fp16 dyn spt spc spch spt_full 2>&1 | grep -v "^WARNING:root" | tee -a quant.log

echo "== scoring ($SETS)"
venv/bin/python -W ignore score_all.py --quant-dir quant --data-dir quant_v2_data \
  --sets $SETS --out results --workers "$WORKERS" 2>&1 | tee -a score.log

echo "== cross-check against pycocotools (seed-0 models)"
TAGS=$(ls quant/*_s0_fp32.onnx quant/*_s0_spt.onnx quant/*_s0_spc.onnx 2>/dev/null \
       | xargs -n1 basename | sed 's/\.onnx$//' | tr '\n' ' ')
venv/bin/python -W ignore crosscheck_coco.py --results results --data-dir quant_v2_data \
  --sets $SETS --tags $TAGS | tee -a score.log

echo "done. Send back: quant/quant_manifest.json quant/calibration_images.txt results/*.csv results/*.json quant.log score.log"
