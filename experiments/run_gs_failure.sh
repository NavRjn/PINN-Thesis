#!/bin/bash
# Gray-Scott failure-mode study (GPU). Repo root.
export KMP_DUPLICATE_LIB_OK=TRUE
PY=/c/Users/navra/anaconda3/envs/ginn_o_311_gpu/python.exe
G="$PY experiments/gs_validation.py train --seed 0 --w_div 0 --device cuda"
$G --nz 1 --sigma 1 --lr 1e-2 --iters 3000 --eval_every 250 --tag _notebook
$G --nz 1 --sigma 1 --lr 1e-3 --iters 3000 --eval_every 250 --tag _lr1e-3
$G --nz 3 --sigma 2 --lr 1e-3 --iters 5000 --eval_every 500 --softclip --w_grad 1e-2 --tag _softclip
echo CHAIN1_DONE
