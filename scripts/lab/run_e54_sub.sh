#!/bin/bash
# E54 fold 0 single-model check and test submission (same settings as S26: hflip TTA + v7s2_ens thresholds).
# Runs from code_e54/ because code/ has no input.scale.
set -e
cd ~/uav-seg/code_e54
EXP=e54_e50_hr15_ft10; TAG=e54_f0_tta_v7s2
CK=../outputs/$EXP/fold0/best.pt; CFG=configs/v9/$EXP.yaml
S="data.root=../datasets/UAV_dataset data.cache_dir=../cache output_dir=../outputs data.num_workers=4"
for p in none v7s2_ens; do
  if [ $p = none ]; then PA=""; else PA="--presence configs/presence/$p.json"; fi
  echo "=== eval $p $(date "+%F %T")"
  ../.venv/bin/python main.py eval --config $CFG --ckpt $CK --fold 0 --tta hflip $PA --set $S 2>&1 | grep -v Warning | tail -6
done
OUT=../submissions/$TAG
echo "=== predict $(date "+%F %T") (commit $(cat COMMIT))"
../.venv/bin/python main.py predict --config $CFG --ckpt $CK --out $OUT/masks --tta hflip --presence configs/presence/v7s2_ens.json --set $S 2>&1 | grep -v Warning | tail -4
../.venv/bin/python main.py submit --masks $OUT/masks --out ../submissions/$TAG.zip
ls -la ../submissions/$TAG.zip
echo "=== done $(date "+%F %T")"
