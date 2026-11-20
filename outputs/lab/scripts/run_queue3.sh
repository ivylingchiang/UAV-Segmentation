#!/bin/bash
# v9 stage 3: E52b (UNet + DINOv3 ConvNeXt-S, encoder LR x0.1, fp16) folds 1-4; fold 0 was trained on Kaggle (v9-c32).
# The config was rsynced on its own; it is not part of the commit in COMMIT.
cd ~/uav-seg/code
for fold in 1 2 3 4; do
  cfg=configs/v9/e52b_dinov3_small_enclr01.yaml; name=e52b_dinov3_small_enclr01_f$fold
  echo "$(date "+%F %T") start $name (commit $(cat COMMIT) + e52b config)"
  ../.venv/bin/python main.py train --config $cfg --fold $fold \
      --set data.root=../datasets/UAV_dataset data.cache_dir=../cache output_dir=../outputs data.num_workers=8 \
      > ../logs/$name.log 2>&1
  echo "$(date "+%F %T") end $name exit $?"
done
