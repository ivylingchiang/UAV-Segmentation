#!/bin/bash
# OOF ensemble refit on the lab A5000 (dev/e09_lab_a5000.md §4.5); same steps as kaggle/run_experiment.py run_ensemble.
# usage: ./run_ens.sh <members json in configs/v9> <name> [steps]
set -e
MEMBERS=$1; NAME=$2; STEPS=${3:-10}
cd ~/uav-seg/code
PY=../.venv/bin/python
S="data.root=../datasets/UAV_dataset data.cache_dir=../cache output_dir=../outputs data.num_workers=6"
BASE=configs/presence/v4_f0_tta.json
OUT=../outputs/ensemble_$NAME; mkdir -p $OUT/oof
echo "$(date "+%F %T") start $NAME members=$MEMBERS steps=$STEPS (commit $(cat COMMIT))"
for f in 0 1 2 3 4; do
  $PY -m src.engine.ensemble_tune collect --members $MEMBERS --folds $f --steps $STEPS --out $OUT/oof --set $S
done
$PY -m src.engine.ensemble_tune select --dir $OUT/oof --baseline $BASE --out $OUT/${NAME}_ens.json
for f in 0 1 2 3 4; do
  $PY -m src.engine.ensemble_tune exact --members $MEMBERS --dir $OUT/oof --baseline $BASE --folds $f --out $OUT/exact_f$f.json --set $S
done
$PY - "$OUT" <<'PYEOF'
import json, sys
out = sys.argv[1]
scores = {f: json.load(open(f"{out}/exact_f{f}.json"))[str(f)] for f in range(5)}
mean = {k: sum(s[k] for s in scores.values()) / 5 for k in scores[0]}
json.dump({"folds": scores, "mean": mean}, open(f"{out}/exact.json", "w"), indent=1)
print("exact", scores, "\nmean", mean, flush=True)
PYEOF
# test prediction with the selected weights and thresholds, plus the equal-weight baseline
read -r -a CK <<< "$($PY -c "import json;s=json.load(open('$MEMBERS'));print(' '.join(v for f in s.values() for v in f.values()))")"
read -r -a WT <<< "$($PY -c "import json;w=json.load(open('$OUT/${NAME}_ens.json'))['meta']['weights'];print(' '.join(str(x/5) for x in w for _ in range(5)))")"
N=${#CK[@]}
for run in tuned equal; do
  if [ $run = tuned ]; then PR=$OUT/${NAME}_ens.json; W="${WT[*]}"; else PR=$BASE; W=$(printf '1.0 %.0s' $(seq $N)); fi
  $PY main.py ensemble --config configs/e08_effb4_lovasz_40ep.yaml --ckpts "${CK[@]}" --out $OUT/sub_$run \
      --presence $PR --tta hflip --weights $W --set $S
  $PY main.py submit --masks $OUT/sub_$run --out ../submissions/${NAME}_ens${N}_$run.zip
  rm -rf $OUT/sub_$run
done
echo "$(date "+%F %T") end $NAME"
