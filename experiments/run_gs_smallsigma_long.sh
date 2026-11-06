#!/bin/bash
# Is collapse at small latent spread only delayed? Resampled z (repo behaviour), lr 1e-3, grad norm /32, 20k its, models saved. Repo root.
export KMP_DUPLICATE_LIB_OK=TRUE
PY=/c/Users/navra/anaconda3/envs/ginn_o_311_gpu/python.exe
R="$PY -W ignore experiments/gs_notebook_replica.py --resample --lr 1e-3 --gnorm 32 --iters 20000 --eval_every 2000 --save_model"
$R --nz 3 --sigma 0.25 --tag long_nz3_s0.25 > experiments/results/gs_long_nz3_s0.25.log 2>&1 &
$R --nz 3 --sigma 0.5  --tag long_nz3_s0.5  > experiments/results/gs_long_nz3_s0.5.log 2>&1 &
$R --nz 1 --sigma 1    --tag long_nz1_s1    > experiments/results/gs_long_nz1_s1.log 2>&1 &
wait
echo LONG_DONE
