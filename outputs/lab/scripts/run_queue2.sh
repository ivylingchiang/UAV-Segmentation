#!/bin/bash
# v9 stage 2: E50 (DPT + DINOv3 ViT-L) folds 1-4, after run_queue.sh (fold-0 E50/E51/E52) has finished.
cd ~/uav-seg/code
while kill -0 1126265 2>/dev/null; do sleep 60; done   # PID of run_queue.sh
for fold in 1 2 3 4; do
  cfg=configs/v9/e50_dpt_vitl_dinov3.yaml; name=e50_dpt_vitl_dinov3_f$fold
  echo "$(date "+%F %T") start $name (commit $(cat COMMIT))"
  ../.venv/bin/python main.py train --config $cfg --fold $fold \
      --set data.root=../datasets/UAV_dataset data.cache_dir=../cache output_dir=../outputs data.num_workers=8 \
      > ../logs/$name.log 2>&1
  echo "$(date "+%F %T") end $name exit $?"
done
