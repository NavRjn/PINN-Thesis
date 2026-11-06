# Experiment log

Convention: 🟢 good / works, 🔴 bad / failed, 🟡 caveat / inconclusive. All runs: seed and command given; results in `experiments/results/`; figures in `literature/overleaf-source/figures/`. Repo state when written: see `git log` (experiments 1-2 were run on top of commit `3507b50`).

## Index of earlier experiments (details in `literature/CHANGES-round2.md` and the report)
| Script | What | Result files |
|---|---|---|
| `bratu_validation.py`, `run_bratu_batch.sh` | Bratu, sigma sweep x5 seeds, 20k-it run, lambda sweep | `bratu_*.npz`, `summary_lam*` |
| `bratu_validation.py --n 400 ... --seed 11` | 400-member replication of the published 0.062 | `bratu_lam1.0_std1.0_it20000_seed11.*` |
| `pde2d_validation.py` | 2D PDE, 10 FD/Newton references, ensembles | `pde2d_*`, `summary_2d_n60_*` |
| `gs_validation.py`, `run_gs_gpu.sh` | GS nz study (resampled z + diversity term) | `gs_latentdim_*` |
| `gs_survey.py` | survey of all 35+ saved GS runs in `outputs/gray_scott/` | `gs_survey.json` |
| `gs_validation.py` + `run_gs_failure.sh/_screen.sh/_default.sh` | collapse dynamics, workaround screen | `gs_latentdim_*_s*`, logs |
| `gs_notebook_replica.py`, `run_gs_replica.sh`, `run_gs_fixedz_nzsweep.sh` | replica of the authors' notebook cell; fixed vs resampled z | `gs_replica_*` |

## EXP-1: Newton refinement and Jacobian spectrum of generated Gray-Scott patterns
- **Question.** Are the generated patterns close to exact discrete steady states, and is the solution set around them isolated up to translation (2 zero modes)? If yes, a continuous latent has no continuum of solutions to represent.
- **Method.** `gs_solution_geometry.py exp1 --ncodes 3`. Operator: 64x64 periodic, pixel units (same as the training residual). Refinement: damped Gauss-Newton (`lsmr`, damp 1e-6, backtracking, 40 its). Spectrum: 12 smallest singular values of the sparse Jacobian (shift-invert `eigsh` on J^T J). Inputs: fixed-code models `exp12_nz{1,3,8}` (seed 0, lr 1e-3, 3000 its, `run_gs_exp12_train.sh`), first 3 trained codes each. Controls: time-stepped Turing pattern (20k Euler steps), "uniform" start.
- **Results** (`results/gs_exp1.json`, `figures/gs_spectrum.png`).
  - 🔴 Refinement did not converge for any of the 9 PINN patterns: rms F 2e-3..3.6e-3 -> 1e-5..1.6e-4 (target <1e-10). Refined contrast 0.09-0.10 (PINN 0.13-0.16).
  - 🟡 Smallest singular values: dense continuum 1e-6..2e-4 for PINN patterns and for the time-stepped control; no gap isolating 2 modes. `n_zero` (threshold 1e-5) is 1-2 but not meaningful without a gap.
  - 🟡 The "uniform" control did not converge (see side finding), so its spectrum is not used.
- **Interpretation.** Test inconclusive: patterns have many soft directions (consistent with slow dynamics), but isolation is neither confirmed nor refuted. Weak spot: solver convergence (stiff, singular J). A Newton-Krylov or continuation solver would be needed.
- **Side finding (checked by hand).** Exact uniform steady states of the kinetics: (u,v)=(1,0) only. A state with u v = F+k requires F u (1-u) = (F+k)^2, but the maximum of the left side is F/4 = 0.0070 < 0.007225 (4(F+k)^2 - F = 9e-4 > 0: just past a saddle-node). The collapsed models sit at (u,v) ~ (0.46, 0.18) with rms residual 2.7e-4 (loss 7e-8): a near-solution whose loss is lower than any pattern's (1e-5). 🔴 This corrects the earlier statement that the uniform field is an exact solution.

## EXP-2: Interpolation between trained latent codes
- **Question.** Between two trained codes of a fixed-code generator, is the output still a solution?
- **Method.** `gs_solution_geometry.py exp2`. For each model, consecutive code pairs (nz=1: sorted along the line; nz>1: index order), 41 points on z(t) = (1-t) z_a + t z_b, residual mean(r_u^2 + r_v^2) on the 64x64 periodic grid.
- **Results** (`results/gs_exp2.json`, `figures/gs_interpolation.png`), medians over 9 pairs:

| model | residual at codes | max residual on path | barrier (max/endpoint) | path fraction < 1e-4 | rel. distance of endpoint patterns |
|---|---|---|---|---|---|
| nz=1 | 7e-6 | 8e-6 | 1.0 | 1.0 | 0.13 |
| nz=3 | 1.1e-5 | 8.2e-3 | 588 | 0.12 | 1.06 |
| nz=8 | 2.3e-5 | 4.4e-2 | 1698 | 0.10 | 1.20 |

- 🟢 nz=3, 8: interpolated outputs are not solutions; distinct patterns are isolated points in latent space (supports the "no continuum" reading).
- 🟡 nz=1: no barrier, but neighbouring codes give nearly the same pattern, so there is little diversity to interpolate.
- 🟡 One seed, 3000 its, straight lines only; nonlinear paths or longer training might lower the barrier. Not tested.

## Open
- Better solver for EXP-1 (Newton-Krylov / continuation), or drop it.
- Collapse phase diagram (collapse time vs sigma*sqrt(nz), several seeds): not run.
