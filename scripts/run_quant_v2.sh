#!/usr/bin/env bash
# run_quant_v2.sh - one command on the AutoDL instance:
#   1) build quant_v2_data from dataset_store (verified by SHA-256 and label content)
#   2) create an isolated venv (system torch reused; NC's packages untouched)
#   3) start training in a detached screen session
#
# Put this file, find_and_build.py, train_all.py and data_manifest.csv in
# /root/autodl-tmp/quant_v2, then:   bash run_quant_v2.sh
set -euo pipefail

WORK=${WORK:-/root/autodl-tmp/quant_v2}
SEARCH=${SEARCH:-/root/autodl-tmp/durian/dataset_store}
cd "$WORK"

echo "== 1/3 building dataset"
if [ ! -f quant_v2_data/data.yaml ]; then
  python find_and_build.py --manifest data_manifest.csv --search "$SEARCH" --out quant_v2_data
else
  echo "quant_v2_data already built, skipping"
fi

echo "== 2/3 isolated python environment"
if [ ! -d venv ]; then
  python -m venv --system-site-packages venv
  # shellcheck disable=SC1091
  source /etc/network_turbo 2>/dev/null || true
  venv/bin/pip install -q "ultralytics==8.4.182" onnx onnxruntime onnxslim
fi
venv/bin/python - <<'PY'
import torch, ultralytics
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
print("ultralytics", ultralytics.__version__)
PY

echo "== 3/3 starting training in screen session 'quant'"
if screen -list | grep -q "\.quant"; then
  echo "screen session 'quant' already running: attach with  screen -r quant"
else
  screen -dmS quant bash -c "source /etc/network_turbo 2>/dev/null || true; \
    cd $WORK && venv/bin/python train_all.py --data $WORK/quant_v2_data/data.yaml \
    2>&1 | tee -a train.log"
  echo "started. Watch with:  screen -r quant   (detach: Ctrl-A then D)"
  echo "or:  tail -f $WORK/train.log"
fi
