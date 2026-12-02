#!/bin/bash
# Two runs for the final report on the RTX 5090 host (after run_v12.sh):
#   1. out-of-fold error analysis of S41 (src/analysis/final_oof.py): leakage-free confusion matrix, per-class
#      IoU, presence errors and per-image scores of E55 x 0.6 + E56L x 0.4 and of E55 alone (S39)
#   2. E55c fold 0: E54 trained 10 more epochs at x1.5 with E55's settings, the control that separates the
#      effect of the x2 input from that of the 10 extra epochs (configs/v11/e55c_e54_hr15_ft10more.yaml)
# Usage (from ~/uav-seg): setsid nohup ./run_report_extra.sh > logs/queue_report_extra.log 2>&1 < /dev/null &
cd ~/uav-seg/code
S="data.root=../datasets/UAV_dataset data.cache_dir=../cache output_dir=../outputs data.num_workers=8"
PY=../.venv/bin/python
ts() { date "+%F %T"; }

echo "$(ts) start final_oof (commit $(cat COMMIT))"
$PY src/analysis/final_oof.py --members configs/v12/ensemble_members_v12all_sel.json \
    --select ../outputs/ensemble_v12all/oof/select.json --select-e55 ../outputs/ensemble_v12e55/oof/select.json \
    --out ../outputs/final_oof --set $S > ../logs/final_oof.log 2>&1
echo "$(ts) end final_oof exit $?"

cfg=configs/v11/e55c_e54_hr15_ft10more.yaml
echo "$(ts) start e55c_e54_hr15_ft10more_f0"
$PY main.py train --config $cfg --fold 0 --set $S > ../logs/e55c_e54_hr15_ft10more_f0.log 2>&1
echo "$(ts) end e55c_e54_hr15_ft10more_f0 exit $? score $($PY -c "import json; print(json.load(open('../outputs/e55c_e54_hr15_ft10more/fold0/val_summary.json'))['val_official'])" 2>/dev/null) (E54 fold 0 0.7471, E55 fold 0 0.7663)"
echo "$(ts) queue done"
