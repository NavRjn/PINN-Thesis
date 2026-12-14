#!/bin/bash
# Verbatim GINN notebook, several seeds, one job at a time. Usage (repo root): bash experiments/ginn_exact/run_seeds.sh 0 9 2000 [lr]
export KMP_DUPLICATE_LIB_OK=TRUE PYTHONIOENCODING=utf-8
PY=/c/Users/navra/anaconda3/envs/ginn_o_311_gpu/python.exe
for s in $(seq $1 $2); do
  $PY experiments/ginn_exact/run_notebook.py --seed $s --iters ${3:-2000} --lr ${4:-1e-2} 2>&1 | grep -E '"(seed|final_obj|residual_median|contrast|relaxed_contrast|dom_k|stay_median|div_aligned|n_patterns_dense)"' | tr -d '\n'; echo
done
