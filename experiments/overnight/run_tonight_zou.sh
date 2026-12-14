#!/bin/bash
# Tonight 2026-12-12: Zou ablation, one change at a time toward our setup (100 nets, 30k its, ~90 min each)
cd "/c/Home Directory/Uni/research/PINN-Thesis"
export KMP_DUPLICATE_LIB_OK=TRUE PYTHONIOENCODING=utf-8 MPLBACKEND=Agg
PY=/c/Users/navra/anaconda3/envs/ginn_o_311_gpu/python.exe; L=experiments/overnight/logs
for v in hardbc hardbc16 resample; do
  $PY experiments/zou_exact/run_zou.py --n 100 --variant $v --tag zou_n100_$v > $L/Z_$v.log 2>&1
  $PY experiments/zou_exact/eval_zou.py --tag zou_n100_$v > $L/Z_${v}_eval.log 2>&1
done
echo done > $L/tonight_done.txt
