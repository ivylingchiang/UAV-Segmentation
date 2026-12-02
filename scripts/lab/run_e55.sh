#!/bin/bash
# E55 (v11) on the RTX 5090 host, dev/e11_implementation.md §6. Waits until the GPU is free, then
#   1. reproduction check: E54 fold 0 eval must give 0.7471 +- 0.002 (A5000 raw score), else stop;
#   2. smoke test: E55 --debug (2 epochs, 32 val images) with the GPU memory peak logged, else stop;
#   3. E55 training on the folds given as arguments.
# Usage (from ~/uav-seg): setsid nohup ./run_e55.sh 0 > logs/queue_e55.log 2>&1 < /dev/null &
# WAIT_PID=<pid> first waits for that process (e.g. another queue script) to exit: a queue starts its next
# run within a second, so polling for a free GPU alone could start E55 between two of its runs.
cd ~/uav-seg/code
S="data.root=../datasets/UAV_dataset data.cache_dir=../cache output_dir=../outputs data.num_workers=8"
PY=../.venv/bin/python
ts() { date "+%F %T"; }

if [ -n "$WAIT_PID" ]; then
  echo "$(ts) waiting for PID $WAIT_PID"
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
fi
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 60; done   # GPU free
echo "$(ts) GPU free (commit $(cat COMMIT))"

# 0. memmap cache: eval / train only read it (src/data/cache.py), so a new host needs build-cache first
if [ ! -f ../cache/manifest.json ]; then
  $PY main.py build-cache --config configs/base.yaml --set $S > ../logs/build_cache.log 2>&1 \
    || { echo "$(ts) build-cache failed"; exit 1; }
  echo "$(ts) cache built ($(du -sh ../cache | cut -f1))"
fi

# 1. reproduction check
$PY main.py eval --config configs/v9/e54_e50_hr15_ft10.yaml --ckpt ../outputs/e54_e50_hr15_ft10/fold0/best.pt \
    --fold 0 --set $S > ../logs/e54_f0_repro.log 2>&1 || { echo "$(ts) repro eval failed"; exit 1; }
score=$($PY -c "import json; print(json.load(open('../outputs/e54_e50_hr15_ft10/fold0/val_summary.json'))['val_official'])")
echo "$(ts) E54 fold 0 repro: $score (A5000 0.7471)"
$PY -c "import sys; sys.exit(abs($score - 0.7471) > 0.002)" || { echo "$(ts) repro off by > 0.002, stop"; exit 1; }

# 2. smoke test with memory peak
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 2 > ../logs/e55_smoke_mem.log &
MON=$!
$PY main.py train --config configs/v11/e55_e54_hr20_ft10.yaml --fold 0 --debug \
    --set $S output_dir=../outputs_smoke > ../logs/e55_smoke.log 2>&1
rc=$?
kill $MON
echo "$(ts) smoke exit $rc, GPU peak $(sort -n ../logs/e55_smoke_mem.log | tail -1) MiB"
[ $rc -eq 0 ] || { echo "$(ts) smoke failed, stop"; exit 1; }
rm -rf ../outputs_smoke

# 3. training
for k in "$@"; do
  name=e55_e54_hr20_ft10_f$k
  echo "$(ts) start $name"
  $PY main.py train --config configs/v11/e55_e54_hr20_ft10.yaml --fold $k --set $S > ../logs/$name.log 2>&1
  echo "$(ts) end $name exit $?"
done
