#!/usr/bin/env bash
# run_step4.sh - last server-side work: operator-exclusion ablation and the
# cluster (capture-group / tree) bootstrap.   bash run_step4.sh
set -euo pipefail
WORK=${WORK:-/root/autodl-tmp/quant_v2}
WORKERS=${WORKERS:-14}
cd "$WORK"
export PYTHONUNBUFFERED=1

echo "== 0/4 environment check (new machine)"
venv/bin/python -c "import torch, onnxruntime, ultralytics, onnx; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| ort', onnxruntime.__version__, '| ultralytics', ultralytics.__version__)"

NS="yolo11n_s0 yolo11n_s1 yolo11n_s2 yolo11s_s0 yolo11s_s1 yolo11s_s2"
echo "== 1/4 operator-exclusion variants (n and s, 3 seeds each)"
venv/bin/python -W ignore op_exclusion.py --export-dir export --calib-dir quant_v2_data/train/images \
  --out quant --models $NS 2>&1 | grep -v "^WARNING" | tee -a op.log

echo "== 2/4 scoring the variants"
venv/bin/python -W ignore score_all.py --quant-dir quant --data-dir quant_v2_data \
  --sets val test sabah bentong --formats x_convonly x_nosilu x_noattn x_noconcat x_nohead x_nostem \
  --out results --workers "$WORKERS" 2>&1 | tee -a op.log
venv/bin/python op_summary.py results | tee -a op.log

echo "== 3/4 cluster bootstrap (main formats, all models; variants for n and s)"
venv/bin/python -W ignore cluster_bootstrap.py --results results --data-dir quant_v2_data \
  --manifest data_manifest.csv --sets test sabah bentong --boot 1000 --workers "$WORKERS" \
  --formats fp16 dyn spt spc spch x_convonly x_nosilu x_noattn x_noconcat x_nohead x_nostem \
  2>&1 | tee -a cluster.log

echo "== 4/4 packing"
zip -r step4_results.zip results/summary.csv results/per_class.csv results/op_exclusion_summary.csv \
  results/cluster_bootstrap quant/op_manifest.json op.log cluster.log
echo "done. Send back step4_results.zip"
