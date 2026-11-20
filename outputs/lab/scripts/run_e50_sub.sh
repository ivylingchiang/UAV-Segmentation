#!/bin/bash
cd ~/uav-seg/code
CK=../outputs/e50_dpt_vitl_dinov3/fold0/best.pt
CFG=configs/v9/e50_dpt_vitl_dinov3.yaml
S="data.root=../datasets/UAV_dataset data.cache_dir=../cache output_dir=../outputs data.num_workers=6"
for p in none v4_f0_tta v7s2_ens; do
  if [ $p = none ]; then PA=""; else PA="--presence configs/presence/$p.json"; fi
  echo "=== eval $p $(date)"
  ../.venv/bin/python main.py eval --config $CFG --ckpt $CK --fold 0 --tta hflip $PA --set $S 2>&1 | grep -v Warning | tail -6
done
echo "=== done $(date)"
