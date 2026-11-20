#!/bin/bash
# E54 fold 0 (E50 fine-tuned on x1.5 inputs), after run_queue3.sh (E52b folds 1-4) has finished.
# Runs from code_e54/ (a separate copy at the commit in COMMIT), so code/ stays unchanged for queue 3.
cd ~/uav-seg/code_e54
while kill -0 1142221 2>/dev/null; do sleep 60; done   # PID of run_queue3.sh
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 60; done   # GPU free
cfg=configs/v9/e54_e50_hr15_ft10.yaml; name=e54_e50_hr15_ft10_f0
echo "$(date "+%F %T") start $name (commit $(cat COMMIT))"
../.venv/bin/python main.py train --config $cfg --fold 0 \
    --set data.root=../datasets/UAV_dataset data.cache_dir=../cache output_dir=../outputs data.num_workers=8 \
    > ../logs/$name.log 2>&1
echo "$(date "+%F %T") end $name exit $?"
