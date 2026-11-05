#!/bin/bash
# Gray-Scott latent-dimension study on GPU: nz in {1,3,8}, 3 seeds, 3000 Adam iterations. Repo root.
export KMP_DUPLICATE_LIB_OK=TRUE
PY=/c/Users/navra/anaconda3/envs/ginn_o_311_gpu/python.exe
for s in 0 1 2; do $PY experiments/gs_validation.py train --nz 1 3 8 --iters 3000 --seed $s --sigma 1.0 --w_div 5e-4 --device cuda; done
echo GS_DONE
# Long-training check (is the non-steady-state result just under-training?). Run separately:
# $PY experiments/gs_validation.py train --nz 3 8 --iters 20000 --seed 0 --sigma 1.0 --w_div 5e-4 --device cuda
