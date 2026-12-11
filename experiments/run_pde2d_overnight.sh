#!/bin/bash
# Overnight 2D run at the published ensemble size (Zou et al.: 500 networks, 30k iterations), GPU, one job at a time.
# Truncation at +-2*std (--trunc_rel). ~2.3 h per run on the RTX 4050 (timed 2026-12-05), peak GPU memory ~4 GB.
# Usage (repo root): bash experiments/run_pde2d_overnight.sh
export KMP_DUPLICATE_LIB_OK=TRUE PYTHONIOENCODING=utf-8
PY=/c/Users/navra/anaconda3/envs/ginn_o_311_gpu/python.exe
LOG=experiments/results/pde2d_overnight.log
echo "start $(date)" >> $LOG
for s in 3 1; do
  $PY experiments/pde2d_validation.py --n 500 --std $s --trunc_rel --iters 30000 --n_domain 1000 --device cuda >> $LOG 2>&1
done
echo "OVERNIGHT_DONE $(date)" >> $LOG
