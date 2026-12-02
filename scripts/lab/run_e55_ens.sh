#!/bin/bash
# E55 five-fold ensemble (E55 x 5) right after E55 fold 4, before the rest of run_v12.sh (dev/e12_plan.md):
# OOF collect, weight / threshold selection, leave-one-fold-out check, test prediction (tuned and equal weights).
# Then starts run_v12.sh, which skips the finished folds and this ensemble.
# Usage (from ~/uav-seg): WAIT_PID=<E55 fold 4 training pid> setsid nohup ./run_e55_ens.sh > logs/queue_e55_ens.log 2>&1 < /dev/null &
cd ~/uav-seg/code
ts() { date "+%F %T"; }
if [ -n "$WAIT_PID" ]; then
  echo "$(ts) waiting for PID $WAIT_PID"
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
fi
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 30; done   # GPU free
for k in 0 1 2 3 4; do
  [ -f ../outputs/e55_e54_hr20_ft10/fold$k/best.pt ] || { echo "$(ts) E55 fold $k missing, stop"; exit 1; }
done
echo "$(ts) start ensemble v12e55"
bash scripts/lab/run_ens.sh configs/v12/ensemble_members_v12e55.json v12e55 5 > ../logs/ens_v12e55.log 2>&1
echo "$(ts) end ensemble v12e55 exit $?: $(grep -A1 '^exact' ../logs/ens_v12e55.log | tail -1)"
ls -la ../submissions/v12e55_* 2>/dev/null
cd ~/uav-seg
echo "$(ts) start run_v12.sh"
exec ./run_v12.sh > logs/queue_v12_part3.log 2>&1
