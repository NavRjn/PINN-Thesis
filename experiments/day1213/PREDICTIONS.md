# Day 2026-12-13 predictions (written 20:17, before any result; approved by the user)

## GPU queue (experiments/day1213/run_queue.py)
- P (paper schedule, notebook A) seeds 1-4: >= 4 of 5 seeds (incl. seed 0) give the patterned continuous family, no collapse.
- nz=2 seeds 1-4: >= 4/5 work. nz=3 seeds 2-4 (+0, 1 existing): mixed, 2-3 of 5 collapse. nz=8 seeds 1-4: 5/5 collapse.
- Zou hardbc_off16 (u = x(1-x)y(1-y)(NN + 15 NN_0), NN_0 frozen initial copy): if the initial amplitude is the cause, >= 10/100
  networks end outside refs 1 and 5; if the faster output movement of hardbc16 under Adam is the cause, ~0.

## Bratu amplitude (experiments/bratu_amplitude.py, CPU; ansatz sigma=1 baseline: 6.4% upper)
- M1 soft (penalty BC), sigma 1: upper >= 15%.
- M2 x4, sigma 1: upper >= 15%, similar to M1. (off4 sigma 1 added after the review: same prediction, >= 15%.)
- M3 x4 (and off4), sigma 0.5 (ansatz: 0%): upper > 0%.

## Combined amplitude figure (fixed now, before looking)
- x = median RMS of the initial output field / RMS of the far solution(s).
  Bratu: far = analytic upper branch (lambda = 1). 2D: far = mean RMS of the references other than 1 and 5.
- y = Bratu: fraction on the upper branch; 2D: fraction of networks ending outside refs 1 and 5.
- M4: within each problem y rises with x; both near 0 for x < 0.1 and rising around x ~ 0.3-1.
  Predicted: NO single quantitative curve across the two problems; claim at most "same direction, similar threshold".
