#!/usr/bin/env bash
# run_step3.sh - mechanism experiments and server-CPU latency (run after run_step2.sh).
#   bash run_step3.sh
set -euo pipefail
WORK=${WORK:-/root/autodl-tmp/quant_v2}
WORKERS=${WORKERS:-10}
cd "$WORK"
EXT="test sabah"; [ -d quant_v2_data/bentong ] && EXT="$EXT bentong"

echo "== 1/4 shrunk evaluation sets (content x0.5)"
venv/bin/python -W ignore mechanism.py shrink --data quant_v2_data --sets $EXT --scale 0.5
SHR=$(for s in $EXT; do printf "%s_s050 " "$s"; done)

echo "== 2/4 scoring every artefact on the shrunk sets"
venv/bin/python -W ignore score_all.py --quant-dir quant --data-dir quant_v2_data \
  --sets $SHR --formats fp32 fp16 dyn spt spc spch --out results --workers "$WORKERS" | tee -a score.log

echo "== 3/4 level occupancy and simulated quantisation (all trained models)"
for W in runs/*/weights/last.pt; do
  venv/bin/python -W ignore mechanism.py levels --weights "$W" --data quant_v2_data --sets $EXT --out mech \
    || echo "FAILED levels $W"
  venv/bin/python -W ignore mechanism.py simq   --weights "$W" --data quant_v2_data --sets $EXT $SHR --out mech \
    || echo "FAILED simq $W"
done 2>&1 | grep -v "^WARNING" | tee -a mech.log || true

echo "== 4/4 latency on this server CPU (4 threads, seed-0 models)"
venv/bin/python -W ignore measure_latency.py --quant-dir quant --images quant_v2_data/test/images \
  --out results/latency_server.csv --threads 4 \
  --models $(ls runs | grep _s0 | tr '\n' ' ') | tee -a latency.log

echo "done. Send back: results/ (csv/json, not dets/) mech/ mech.log latency.log"
