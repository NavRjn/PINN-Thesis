#!/bin/bash
export KMP_DUPLICATE_LIB_OK=TRUE
/c/Users/navra/anaconda3/envs/ginn_o_311_gpu/python.exe experiments/gs_validation.py train --nz 3 --sigma 2 --lr 1e-3 --w_div 0 --iters 20000 --eval_every 1000 --seed 0 --device cuda --tag _default
echo DEFAULT_DONE
