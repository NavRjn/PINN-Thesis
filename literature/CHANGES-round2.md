# Round 2: what was added to `main-2.tex` (experiments + supervisor Part 1 / Part 2)

New structure: **Part 1** = comparison with the published paper (Zou et al. 2025); **Part 2** = open experiments (init scale, training length, lambda, latent dimension).

| Topic | New result |
|---|---|
| Bratu vs paper | Published fraction of upper-branch nets (sigma=1, 2x50): 0.062. Ours: 19/400 = 0.0475 [0.031,0.073] (20k its) and 16/250 = 0.064 (5 ensembles x 50, 5k its). Consistent. All 400 members accurate (median error 1.1e-3). |
| 2D vs paper | FD/Newton finds **10** reference solutions (paper: ten patterns). Our ensemble (60 nets, 6k its, sigma 3 or 1) finds only **2 of 10**. |
| Init scale, 5 seeds | Upper fraction 0 / 6.4 / 28 / 35 % for sigma 0.5 / 1 / 2 / 3. Failures 0 / 0 / 3.6 / 35 %. |
| Loss vs accuracy | At sigma=2: residuals within 2x, errors differ ~27x between branches (pooled over 5 ensembles). |
| Failures | At sigma=3, failures fall from 17/50 to 1/50 when training 5k -> 20k its: they are non-convergence. |
| lambda sweep | Members lie on the analytic curve up to lambda=3.4 (lambda_c=3.5138); no collapse of upper-branch recovery. |
| Gray-Scott latent dim | Diversity grows with n_z: 0.16 / 0.43 / 0.54 (n_z = 1 / 3 / 8, 3 seeds). **But** the patterns are not steady states: residual ~1e-3 (reference 5e-9), drift 100 % vs 4 % in 1000 time steps; longer training does not help; without the diversity term the model collapses to a uniform field. |

Corrections: the "patterns for sampled latent vectors" figure is really **one** latent sample at 4 grid resolutions; the saved 1000-member Bratu run could not be validated (config mismatch) and was replaced by a clean 400-member run; the hardware table is now consistent with how runs were executed (CPU for Bratu/2D, RTX 4050 for Gray-Scott).

Everything is reproducible: `experiments/*.py`, results in `experiments/results/`, figures via `experiments/make_report_assets.py`.
