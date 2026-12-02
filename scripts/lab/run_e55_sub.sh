#!/bin/bash
# E55 fold 0 single-model check and test submission, same settings as S31 (E54 fold 0: hflip TTA + v7s2_ens
# thresholds), so the public score is directly comparable with S31 (0.72145).
# WAIT_PID=<run_e55.sh pid>: waits for E55 fold 0 to finish. Start run_v11_next.sh with WAIT_PID=<this pid>,
# so fold 1 training does not share the GPU with this prediction (2x inputs; both together may not fit 32 GB).
cd ~/uav-seg/code
EXP=e55_e54_hr20_ft10; TAG=e55_f0_tta_v7s2
CK=../outputs/$EXP/fold0/best.pt; CFG=configs/v11/$EXP.yaml
S="data.root=../datasets/UAV_dataset data.cache_dir=../cache output_dir=../outputs data.num_workers=8"
PY=../.venv/bin/python
ts() { date "+%F %T"; }

if [ -n "$WAIT_PID" ]; then
  echo "$(ts) waiting for PID $WAIT_PID"
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
fi
[ -f ../outputs/$EXP/fold0/val_summary.json ] || { echo "$(ts) no E55 fold 0 result, stop"; exit 1; }
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 30; done   # GPU free

for p in none v7s2_ens; do
  if [ $p = none ]; then PA=""; else PA="--presence configs/presence/$p.json"; fi
  echo "=== $(ts) eval fold 0, hflip TTA, presence $p"
  $PY main.py eval --config $CFG --ckpt $CK --fold 0 --tta hflip $PA --set $S 2>&1 | grep -v Warning | tail -3
done
OUT=../submissions/$TAG
echo "=== $(ts) predict (commit $(cat COMMIT))"
$PY main.py predict --config $CFG --ckpt $CK --out $OUT/masks --tta hflip --presence configs/presence/v7s2_ens.json \
    --set $S 2>&1 | grep -v Warning | tail -3 || { echo "$(ts) predict failed"; exit 1; }
$PY main.py submit --masks $OUT/masks --out ../submissions/$TAG.zip || { echo "$(ts) submit failed"; exit 1; }
ls -la ../submissions/$TAG.zip
echo "=== $(ts) done"
