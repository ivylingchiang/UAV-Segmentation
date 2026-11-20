#!/bin/bash
# E54 folds 1-4 (E50 fine-tuned on x1.5 inputs), same code and settings as fold 0 (run_queue4.sh).
cd ~/uav-seg/code_e54
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 60; done   # GPU free
cfg=configs/v9/e54_e50_hr15_ft10.yaml
for k in 1 2 3 4; do
  name=e54_e50_hr15_ft10_f$k
  echo "$(date "+%F %T") start $name (commit $(cat COMMIT))"
  ../.venv/bin/python main.py train --config $cfg --fold $k \
      --set data.root=../datasets/UAV_dataset data.cache_dir=../cache output_dir=../outputs data.num_workers=8 \
      > ../logs/$name.log 2>&1
  echo "$(date "+%F %T") end $name exit $?"
done
