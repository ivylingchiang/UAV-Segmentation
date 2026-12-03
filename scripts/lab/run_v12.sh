#!/bin/bash
# v12 queue on the RTX 5090 host (dev/e12_plan.md §3); replaces run_v11_next.sh. Waits for WAIT_PID (run_e55_sub.sh),
# then runs in order:
#   1. E55 folds 1-4 (x2 fine-tuning of E54; fold 0 gained +0.0188 over E54, above the +0.010 rule of v11)
#   2. E56 (E52b fine-tuned on x1.5 inputs): fold 0 at 10 epochs and at 60 epochs (E56L); folds 1-4 with E56L
#      only if E56L fold 0 >= E56 fold 0 + 0.005, otherwise with E56
#   3. E57 fold 0 (DINOv3 ConvNeXt-L, encoder LR x0.1); folds 1-4 only if fold 0 >= E52b fold 0 (0.7127)
#   4. OOF ensembles with leave-one-fold-out checks and test predictions (run_ens.sh, weight grid 0.2):
#      v12all / v12noe57 (E55, E55 at x1.5, E52b, E56 [, E57]) and v12e55 (E55 alone)
#   5. E53 fold 0 (DINOv3 ViT-H+/16), report only; smoke test at batch 8, else batch 4 with half the LR
# A fold whose val_summary.json exists is skipped, so the queue can be restarted after an interruption.
# Usage (from ~/uav-seg): WAIT_PID=<pid> setsid nohup ./run_v12.sh > logs/queue_v12.log 2>&1 < /dev/null &
cd ~/uav-seg/code
S="data.root=../datasets/UAV_dataset data.cache_dir=../cache output_dir=../outputs data.num_workers=8"
PY=../.venv/bin/python
E52B_F0=0.7127
ts() { date "+%F %T"; }
score() { $PY -c "import json; print(json.load(open('../outputs/$1/fold$2/val_summary.json'))['val_official'])" 2>/dev/null; }
ge() { $PY -c "import sys; sys.exit(not ($1 >= $2 + $3))"; }      # ge a b d: a >= b + d
train() {   # train <config> <fold> [extra --set ...]
  local cfg=$1 k=$2; shift 2
  local exp=$(basename $cfg .yaml) name=$(basename $cfg .yaml)_f$k
  if [ -f ../outputs/$exp/fold$k/val_summary.json ]; then echo "$(ts) skip $name (done: $(score $exp $k))"; return 0; fi
  echo "$(ts) start $name $*"
  $PY main.py train --config $cfg --fold $k --set $S "$@" > ../logs/$name.log 2>&1
  local rc=$?
  echo "$(ts) end $name exit $rc score $(score $exp $k)"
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
have_all() { for k in 0 1 2 3 4; do [ -f ../outputs/$1/fold$k/best.pt ] || return 1; done; }
ens() {     # ens <members json> <name>
  echo "$(ts) start ensemble $2 ($1)"
  bash scripts/lab/run_ens.sh $1 $2 5 > ../logs/ens_$2.log 2>&1
  local rc=$?
  echo "$(ts) end ensemble $2 exit $rc: $(grep -A1 '^exact' ../logs/ens_$2.log | tail -1)"
  return $rc
}

if [ -n "$WAIT_PID" ]; then
  echo "$(ts) waiting for PID $WAIT_PID"
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
fi
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 60; done   # GPU free
echo "$(ts) start (commit $(cat COMMIT))"
echo "$(ts) E55 fold 0: $(score e55_e54_hr20_ft10 0) (E54 0.7471)"

# 1. E55 folds 1-4
for k in 1 2 3 4; do train configs/v11/e55_e54_hr20_ft10.yaml $k; done

# 2. E56 fold 0 at 10 and at 60 epochs (E56L); folds 1-4 with E56L only if it is >= E56 + 0.005
E56=e56_e52b_hr15_ft10
if have_all e52b_dinov3_small_enclr01; then
  train configs/v12/e56_e52b_hr15_ft10.yaml 0
  train configs/v12/e56l_e52b_hr15_ft60.yaml 0
  a=$(score e56_e52b_hr15_ft10 0); b=$(score e56l_e52b_hr15_ft60 0)
  if [ -n "$a" ] && [ -n "$b" ] && ge $b $a 0.005; then
    E56=e56l_e52b_hr15_ft60
    echo "$(ts) decision: E56L fold 0 $b >= E56 fold 0 $a + 0.005 -> E56L folds 1-4"
  else
    echo "$(ts) decision: E56L fold 0 ${b:-missing} < E56 fold 0 ${a:-missing} + 0.005 -> E56 folds 1-4"
  fi
  for k in 1 2 3 4; do train configs/v12/$E56.yaml $k; done
else
  echo "$(ts) E52b checkpoints missing, skip E56"
fi
# ensemble member files for the chosen E56 variant (the templates list E56)
for f in v12all v12noe57; do
  sed "s/e56_e52b_hr15_ft10/$E56/g" configs/v12/ensemble_members_$f.json > configs/v12/ensemble_members_${f}_sel.json
done

# 3. E57 fold 0, gate, folds 1-4
train configs/v12/e57_dinov3_large_enclr01.yaml 0
e57=$(score e57_dinov3_large_enclr01 0)
if [ -n "$e57" ] && ge $e57 $E52B_F0 0; then
  echo "$(ts) decision: E57 fold 0 $e57 >= E52b fold 0 $E52B_F0 -> E57 folds 1-4"
  for k in 1 2 3 4; do train configs/v12/e57_dinov3_large_enclr01.yaml $k; done
else
  echo "$(ts) decision: E57 fold 0 ${e57:-missing} < E52b fold 0 $E52B_F0 -> stop E57"
fi

# 4. ensembles
if have_all e55_e54_hr20_ft10; then
  if have_all $E56 && have_all e57_dinov3_large_enclr01; then
    ens configs/v12/ensemble_members_v12all_sel.json v12all
  elif have_all $E56; then
    ens configs/v12/ensemble_members_v12noe57_sel.json v12noe57
  fi
  if [ -f ../outputs/ensemble_v12e55/exact.json ]; then echo "$(ts) skip ensemble v12e55 (done by run_e55_ens.sh)"
  else ens configs/v12/ensemble_members_v12e55.json v12e55; fi
else
  echo "$(ts) E55 incomplete, skip ensembles"
fi

# 5. E53 fold 0 (report only)
cfg=configs/v9/e53_dpt_vithp_dinov3.yaml
if smoke $cfg e53_smoke_b8; then
  train $cfg 0
elif smoke $cfg e53_smoke_b4 train.batch_size=4 train.lr=1.5e-4; then
  train $cfg 0 train.batch_size=4 train.lr=1.5e-4
else
  echo "$(ts) E53 does not fit, skip"
fi
echo "$(ts) E53 fold 0: $(score e53_dpt_vithp_dinov3 0) (E50 fold 0 0.7223)"
echo "$(ts) queue done"
