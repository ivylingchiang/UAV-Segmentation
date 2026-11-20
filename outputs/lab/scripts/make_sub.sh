#!/bin/bash
# Package one single-model test submission on the lab A5000 (dev/e09_lab_a5000.md).
# usage: ./make_sub.sh <exp> <fold> <presence: none|configs/presence/xxx.json> <tag>
set -e
EXP=$1; FOLD=$2; PRES=$3; TAG=$4
cd ~/uav-seg/code
CK=../outputs/$EXP/fold$FOLD/best.pt
CFG=$(ls configs/v9/$EXP.yaml)
S="data.root=../datasets/UAV_dataset data.cache_dir=../cache output_dir=../outputs data.num_workers=6"
PA=""; [ "$PRES" != none ] && PA="--presence $PRES"
OUT=../submissions/$TAG
echo "$(date "+%F %T") predict $EXP fold$FOLD presence=$PRES tta=hflip (commit $(cat COMMIT))"
../.venv/bin/python main.py predict --config $CFG --ckpt $CK --out $OUT/masks --tta hflip $PA --set $S
../.venv/bin/python main.py submit --masks $OUT/masks --out ../submissions/$TAG.zip
ls -la ../submissions/$TAG.zip
echo "$(date "+%F %T") done $TAG"
