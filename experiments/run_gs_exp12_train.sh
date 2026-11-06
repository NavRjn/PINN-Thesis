#!/bin/bash
# Training for experiments 1-2 (solution geometry): fixed latent codes, lr 1e-3, 3000 its, seed 0, models saved. Repo root.
export KMP_DUPLICATE_LIB_OK=TRUE
PY=/c/Users/navra/anaconda3/envs/ginn_o_311_gpu/python.exe
for nz in 1 3 8; do
  $PY experiments/gs_notebook_replica.py --nz $nz --lr 1e-3 --iters 3000 --eval_every 1500 --seed 0 --save_model --tag exp12_nz${nz}
done
echo TRAIN_DONE
