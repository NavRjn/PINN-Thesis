#!/bin/bash
export KMP_DUPLICATE_LIB_OK=TRUE
PY=/c/Users/navra/anaconda3/envs/ginn_o_311_gpu/python.exe
R="$PY experiments/gs_notebook_replica.py --iters 6000 --eval_every 500"
$R --tag nb_fixedz_lr1e-2                       # notebook exactly (but run past 1000 its)
$R --tag nb_resample_lr1e-2 --resample         # only change: new z each iteration (repo behaviour)
$R --tag fixedz_lr1e-3 --lr 1e-3
$R --tag fixedz_nz8_lr1e-3 --nz 8 --lr 1e-3
$R --tag resample_nz3_s2_lr1e-3 --nz 3 --sigma 2 --lr 1e-3 --resample --gnorm 32   # repo default-like
echo REPLICA_DONE
