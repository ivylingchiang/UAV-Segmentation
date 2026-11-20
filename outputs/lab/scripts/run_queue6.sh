#!/bin/bash
# Ensembles with E54, after run_queue5.sh (E54 folds 1-4) has finished:
#   v9e54     E54 x5 folds alone, thresholds fitted on OOF (as S28 for E50)
#   v9e54add  E54 + E50 + E52b + ConvNeXt-T 60 + ConvNeXt-S 60, weights on a 0.2 grid and thresholds fitted on OOF
cd ~/uav-seg
while kill -0 1146820 2>/dev/null; do sleep 60; done   # PID of run_queue5.sh
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 60; done   # GPU free
for k in 0 1 2 3 4; do
  [ -f outputs/e54_e50_hr15_ft10/fold$k/best.pt ] || { echo "$(date "+%F %T") missing E54 fold $k, stop"; exit 1; }
done
./run_ens.sh configs/v9/ensemble_members_e54.json v9e54 10
echo "$(date "+%F %T") v9e54 exit $?"
./run_ens.sh configs/v9/ensemble_members_e54add.json v9e54add 5
echo "$(date "+%F %T") v9e54add exit $?"
