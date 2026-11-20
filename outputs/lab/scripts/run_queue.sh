#!/bin/bash
# v9 fold-0 queue on the lab A5000 (dev/e09_implementation.md); one run at a time.
cd ~/uav-seg/code
for cfg in configs/v9/e50_dpt_vitl_dinov3.yaml configs/v9/e51_unet_convnext_large_dinov3.yaml configs/v9/e52_unet_convnext_small_dinov3.yaml; do
  name=$(basename $cfg .yaml)
  echo "$(date "+%F %T") start $name (commit $(cat COMMIT))"
  ../.venv/bin/python main.py train --config $cfg --fold 0 \
      --set data.root=../datasets/UAV_dataset data.cache_dir=../cache output_dir=../outputs data.num_workers=8 \
      > ../logs/$name.log 2>&1
  echo "$(date "+%F %T") end $name exit $?"
done
