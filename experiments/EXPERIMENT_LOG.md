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

## EXP-3: Static radial survey of all saved Gray-Scott generators (no training)
- **Question.** Is there a latent-radius "safe zone" outside which models collapse, and does it depend on the training sigma/nz/loss?
- **Method.** `gs_radial_survey.py --device cuda`: 12 random directions x radii {0..20}; contrast = std of v over pixels (reference 0.10; collapsed ~0.001), residual of the stationary equations. 36 saved runs (final/best checkpoint) plus checkpoint series of 4 runs (iteration dependence). Results: `results/gs_radial.json`, `figures/gs_radial.png`, `figures/gs_radial_iters.png`.
- **Results.**
  - 🔴 No radial boundary inside the trained region: models are either alive at all radii up to |z|=20 or dead at all radii. nz=3/8 without diversity term are dead at every sigma tried (1, 2, 10, 40); nz=1 is alive at every sigma (2, 10).
  - 🔴 In the CLI default run (nz=3, sigma=2, typical radius 3.5) collapse is global and starts in the trained region: at iteration 8000 contrast is 0.00 for r<=4 but still 0.01-0.03 at r=8-20, where the residual stays high (5e-4..1e-2). The non-collapsed region is untrained leftover, not a valid-solution region.
  - 🟡 Contrast alone misleads: models with high contrast outside the training range have residual 1e-2..5e-2 there (not solutions). Always read contrast with residual.
  - 🟢 With a diversity term (w_div >= 5e-5) nz=8 models are alive at all radii with residual ~1e-3 (patterns, not steady states).

## EXP-4: Small latent spread, long training (is collapse only delayed?)
- **Method.** `run_gs_smallsigma_long.sh`: resampled z (repo behaviour), lr 1e-3, grad-norm /32, 20k its, seed 0, no diversity term; nz=3 sigma 0.25 and 0.5; nz=1 sigma 1. Models in `results/models/long_*.pt`, dynamics `results/gs_replica_long_*.json`.
- **Results (final, fresh z ~ N(0, sigma^2)).**

| run | contrast | residual | diversity | rel. pattern distance at typical radius | residual < 1e-5 up to |z| |
|---|---|---|---|---|---|
| nz=3, sigma=0.25 | 0.087 | 1e-6 | 0.003 | 0.06 | ~1.0 (typical 0.43) |
| nz=3, sigma=0.5 | 0.092 | 8e-7 | 0.005 | 0.10 | ~2.0 (typical 0.87) |
| nz=1, sigma=1 | 0.086 | 3e-6 | 0.010 | 0.29 | ~2-3 (typical 1.0) |

- 🟢 No collapse to the uniform state after 20k its; residual 1e-6 is the best of any pattern so far (reference steady state 5e-9).
- 🟢 The valid region (residual < 1e-5) is approximately the region covered by training (about 2-3 x typical radius); outside it the networks output untrained patterns (residual 1e-2..5e-2, contrast 0.17).
- 🔴 Inside that region the patterns are nearly identical (diversity 0.003-0.01, relative distance 6-29%): the generator has converged to one pattern plus a small deformation. This is mode collapse to a single solution, not a continuum.
- 🟡 nz=3, sigma=0.5 first dipped (contrast 0.036 at it 4000) then recovered (0.095 at 6000): the boundary is not simply fixed; the iteration dependence is not monotone. Only one seed per setting.

## Open
- Collapse phase diagram with several seeds (sigma_c(nz) between 0.5 and 1 for nz=3 at 20k its; nz=8 not tested at small sigma).
- Better solver for EXP-1 (Newton-Krylov / continuation), or drop it.
- Collapse phase diagram (collapse time vs sigma*sqrt(nz), several seeds): not run.

## 2026-11-23: report audit before sending the draft

**2D initialization (bug found).** `2d_pde/models.py` uses `nn.init.trunc_normal_(w, 0, std)`, whose default cut is the ABSOLUTE interval [-2, 2]. Nominal std 3 / 1 therefore gave actual std 1.12 / 0.88 (checked numerically). Zou et al. App. B (verified in the PDF): truncated normal, std 3, 500 nets, 30k its, ten patterns found.
Rerun with cut at +-2*std (`pde2d_validation.py --trunc_rel`, actual std 2.6; n=60, 6k its, 1000 collocation points, seed 0; 35 min CPU):

| init | ref 1 | ref 5 | other refs | not converged | median error (converged) |
|---|---|---|---|---|---|
| nominal 3, cut +-2 (actual 1.12) | 55 | 5 | 0 | 0 | 2.8e-4 |
| nominal 1, cut +-2 (actual 0.88) | 58 | 2 | 0 | 0 | 2.4e-4 |
| 3, cut +-2*std (actual 2.6) | 32 | 2 | 0 | 26 | 1.0e-2 |

- 🔴 The earlier report claim "σ=3, the initialization scale of Zou et al." was wrong; now disclosed in Sec. 2D.
- 🟡 Correct spread does not find more references at 6k its; 43% of members have not converged (median loss 1.9e-2), like Bratu at σ=3. Paper-scale training (30k its, ~3 h CPU for 60 nets) untested.

**t-SNE figure regenerated** (`experiments/gs_tsne.py`) from `outputs/gray_scott/20260522_200342` (nz=8, sigma=1, w_div=5e-4, 20k its): 300 seeded samples, median residual 1.8e-3, contrast 0.48 (matches Table 4). The old `tsne_manifold.png` matched no saved run. The resolution render (`original-render.png`, `unified-render.png`) was untraceable and is no longer in the report; the "literature" panel was not a GINN figure.

## 2026-12-06: 2D problem at the published ensemble size (overnight, GPU)

Script: `experiments/run_pde2d_overnight.sh` (`pde2d_validation.py --n 500 --iters 30000 --n_domain 1000 --trunc_rel --device cuda`), ~2.2 h per run on the RTX 4050, peak GPU memory ~4 GB.

| sigma (trunc +-2 sigma) | ref 1 (negative) | ref 5 (central peak) | other 8 refs | failed | median rel. error | median loss |
|---|---|---|---|---|---|---|
| 3 | 291 | 208 | 0 | 1 | 5.9e-4 | 3.6e-5 |
| 1 | 479 | 21 | 0 | 0 | 2.1e-4 | 2.7e-7 |

- 🔴 At the published size (500 nets, 30k its) the ensemble still finds only 2 of 10 references. Ensemble size and training length are not the cause of the gap to Zou et al.
- 🟢 Refs 1 and 5 are exactly the two references with the full symmetry of the square (both mirror axes and the diagonal); each other reference lacks at least one symmetry.
- 🟢 Larger sigma shifts members from ref 1 to ref 5 (as on Bratu), but opens no new solutions.
- 🟡 Untested differences to Zou et al.: network details, FEM refinement, collocation sampling.

Also 2026-12-05 (reviewer pass): Bratu "27x error at equal loss" was a normalization artifact. At sigma=2, absolute RMS errors are 2.11e-4 (lower) vs 2.14e-4 (upper), p=0.31; the 27x equals the ratio of solution norms (2.76/0.10). Removed from the report.

### 2026-12-06 (later): second external review, checks
- 🟢 Reviewer claimed the 2D reference set is incomplete under the square's symmetries. Wrong: applying the 8 symmetries to each reference gives orbits {1}, {5}, {2,4,6,8}, {3,7,9,10}; every image is in the set (max diff ~1e-15).
- 🔴 Cause of the confusion was ours: on the 48x48 grid r[24,24] is off-centre, so mirror images had different "u(1/2,1/2)" labels. Figure now uses the mean of the 4 central points (-1.07, 2.06 x4, 1.37 x4, 3.08).
- 🟡 Text caveats added: lambda sweep confounded with first-layer bias spread; GS diversity not translation-invariant and contrast-dependent; theta clash fixed (network parameters now phi).
