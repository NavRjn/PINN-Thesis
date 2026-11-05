#!/bin/bash
# Batch of extra Bratu experiments (CPU). Run from the repo root.
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
R=experiments/results
# E2: 4 more seeds of the sigma sweep (5000 Adam its, M=50, lam=1)
for s in 1 2 3 4; do python experiments/bratu_validation.py --n 50 --stds 0.5 1 2 3 --iters 5000 --seed $s; done
# E3: longer training for the large-sigma settings (are failures just non-convergence?)
python experiments/bratu_validation.py --n 50 --stds 2 3 --iters 20000 --seed 0
# E4: lambda sweep towards the turning point (sigma=2)
for l in 0.5 2 3 3.4; do python experiments/bratu_validation.py --lam $l --n 50 --stds 2 --iters 5000 --seed 0; done
echo BATCH_DONE
