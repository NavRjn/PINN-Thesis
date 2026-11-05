#!/bin/bash
# Latent-dimension study with FIXED latent codes (as in the authors' notebook), lr 1e-3, 3000 its, 3 seeds. Repo root.
export KMP_DUPLICATE_LIB_OK=TRUE
PY=/c/Users/navra/anaconda3/envs/ginn_o_311_gpu/python.exe
for s in 0 1 2; do for nz in 1 3 8; do
  $PY experiments/gs_notebook_replica.py --nz $nz --lr 1e-3 --iters 3000 --eval_every 1500 --seed $s --tag fixedz_sweep_nz${nz}_s${s}
done; done
echo SWEEP_DONE
