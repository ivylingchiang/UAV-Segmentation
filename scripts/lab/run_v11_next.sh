#!/bin/bash
# v11 follow-up queue on the RTX 5090 host (dev/e11_implementation.md §6.4). Waits for run_e55.sh (WAIT_PID),
# reads E55 fold 0 and picks the next runs by the rule of §2.2 (E54 fold 0 raw: 0.7471):
#   E55 - E54 >= 0.010          -> E55 folds 1-4, then E53 fold 0
#   0.003 <= E55 - E54 < 0.010  -> E55c fold 0; E55 - E55c >= 0.005 -> E55 folds 1-4, then E53 fold 0;
#                                  otherwise E53 fold 0
#   E55 - E54 < 0.003           -> E53 fold 0
# E53 (DPT + DINOv3 ViT-H+/16) first runs a --debug smoke test at batch 8; if that fails, at batch 4 with
# half the LR; if both fail the queue stops.
# Usage (from ~/uav-seg): WAIT_PID=<pid of run_e55.sh> setsid nohup ./run_v11_next.sh > logs/queue_v11_next.log 2>&1 < /dev/null &
cd ~/uav-seg/code
S="data.root=../datasets/UAV_dataset data.cache_dir=../cache output_dir=../outputs data.num_workers=8"
PY=../.venv/bin/python
E54=0.7471
ts() { date "+%F %T"; }
score() { $PY -c "import json; print(json.load(open('../outputs/$1/fold$2/val_summary.json'))['val_official'])" 2>/dev/null; }
ge() { $PY -c "import sys; sys.exit(not ($1 >= $2 + $3))"; }      # ge a b d: a >= b + d
train() {   # train <config> <fold> [extra --set ...]
  local cfg=$1 k=$2; shift 2
  local name=$(basename $cfg .yaml)_f$k
  echo "$(ts) start $name $*"
  $PY main.py train --config $cfg --fold $k --set $S "$@" > ../logs/$name.log 2>&1
  local rc=$?
  echo "$(ts) end $name exit $rc"
  return $rc
}
smoke() {   # smoke <config> <tag> [extra --set ...]: --debug run with the GPU memory peak logged
  local cfg=$1 tag=$2; shift 2
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 2 > ../logs/${tag}_mem.log &
  local mon=$!
  $PY main.py train --config $cfg --fold 0 --debug --set $S output_dir=../outputs_smoke "$@" > ../logs/$tag.log 2>&1
  local rc=$?
  kill $mon
  rm -rf ../outputs_smoke
  echo "$(ts) $tag exit $rc, GPU peak $(sort -n ../logs/${tag}_mem.log | tail -1) MiB"
  return $rc
}
e55_folds() { for k in 1 2 3 4; do train configs/v11/e55_e54_hr20_ft10.yaml $k; done; }
e53() {
  local cfg=configs/v9/e53_dpt_vithp_dinov3.yaml
  if smoke $cfg e53_smoke_b8; then
    train $cfg 0
  elif smoke $cfg e53_smoke_b4 train.batch_size=4 train.lr=1.5e-4; then
    train $cfg 0 train.batch_size=4 train.lr=1.5e-4
  else
    echo "$(ts) E53 does not fit, stop"; return 1
  fi
  echo "$(ts) E53 fold 0: $(score e53_dpt_vithp_dinov3 0) (E50 fold 0 0.7223)"
}

if [ -n "$WAIT_PID" ]; then
  echo "$(ts) waiting for PID $WAIT_PID"
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
fi
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 60; done   # GPU free
echo "$(ts) start (commit $(cat COMMIT))"

e55=$(score e55_e54_hr20_ft10 0)
[ -n "$e55" ] || { echo "$(ts) no E55 fold 0 result, stop"; exit 1; }
echo "$(ts) E55 fold 0: $e55 (E54 $E54)"

if ge $e55 $E54 0.010; then
  echo "$(ts) decision: E55 >= E54 + 0.010 -> E55 folds 1-4, then E53"
  e55_folds; e53
elif ge $e55 $E54 0.003; then
  echo "$(ts) decision: small gain -> E55c control"
  train configs/v11/e55c_e54_hr15_ft10more.yaml 0
  e55c=$(score e55c_e54_hr15_ft10more 0)
  echo "$(ts) E55c fold 0: $e55c"
  if [ -n "$e55c" ] && ge $e55 $e55c 0.005; then
    echo "$(ts) decision: E55 >= E55c + 0.005 -> E55 folds 1-4, then E53"
    e55_folds; e53
  else
    echo "$(ts) decision: gain is from the extra epochs -> E53"
    e53
  fi
else
  echo "$(ts) decision: no gain -> E53"
  e53
fi
echo "$(ts) queue done"
