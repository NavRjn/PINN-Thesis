#!/bin/bash
# Gray-Scott workaround screen (GPU): which settings keep non-uniform, low-residual patterns for nz>1? Repo root.
export KMP_DUPLICATE_LIB_OK=TRUE
PY=/c/Users/navra/anaconda3/envs/ginn_o_311_gpu/python.exe
G="$PY experiments/gs_validation.py train --seed 0 --w_div 0 --lr 1e-3 --iters 4000 --eval_every 500 --device cuda"
$G --nz 3 --sigma 1   --w_grad 1e-4 --tag _s1_sig1
$G --nz 3 --sigma 0.5 --w_grad 1e-4 --tag _s2_sig0.5
$G --nz 3 --sigma 1   --w_grad 1e-3 --tag _s3_wg1e-3
$G --nz 8 --sigma 1   --w_grad 1e-3 --tag _s4_nz8_wg1e-3
$G --nz 8 --sigma 0.5 --w_grad 1e-3 --tag _s5_nz8_sig0.5_wg1e-3
echo SCREEN_DONE
