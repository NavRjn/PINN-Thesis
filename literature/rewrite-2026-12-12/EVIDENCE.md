# EVIDENCE.md — single source of truth for the 2026-12-12 rewrite

Verified 2026-12-12 against the raw result files (JSON/NPZ/PNG), not against BRIEF.md. Paths are relative to the repo root.
All Gray-Scott numbers use the notebook's discrete residual (mean of r_u^2 + r_v^2 over 64x64; our evaluation = notebook formula, ratio 0.9999998–1.0000000 in all 8+ runs).

Strength labels: **ESTABLISHED** (many runs/members or deterministic check) · **SUPPORTED** (1–3 seeds; state the seed count) · **HYPOTHESIS** (interpretation, not directly tested) · **PENDING** (experiment prepared, not run).

Abbreviations: "GS-nb" = `gray_scott_PINN_withoutAD.ipynb` (ml-jku/GINNs @ 25a56faf, paper-linked; z resampled each iteration, nz = 1, SIREN w0 = 4, lr 1e-2, 2000 its). "GS-fix" = `gray_scott_PINN.ipynb` (10 fixed codes, w0 = 3, lr 1e-2, 1000 its). "P" = GS-nb verbatim except lr 1e-3 and 20,000 its (paper schedule). All `night/*` runs = P plus one textual change.

---

## 0. Discrepancies between BRIEF.md / logs and the files (files win)

| # | Brief/log says | Files say | Action for writer |
|---|---|---|---|
| D1 | Gap barrier seeds: 1040x / 335x / **17,700x** | Recomputed max(gap)/median(trained) from `night/F1_E1_seed2/summary.json` dense: **17,036x** (gap max 4.63e-2, trained median 2.72e-6) | Write "about 1.7×10^4" or "335–17,000x" |
| D2 | 2D: "same effective init (std 1.14) … our sigma 3 runs with the absolute cut had 1.12 and also found 2/10" → remaining differences only hard BC, resampling, LR decay | The abs-cut runs (actual std 1.12 / 0.88) were **60 nets x 6000 its** (`results/summary_2d_n60_std{3.0,1.0}_it6000_seed0.json`: 55/5 and 58/2 on refs 1/5). The **500-net, 30k-it** runs used the ±2σ cut: actual std **0.88 (σ=1) and 2.64 (σ=3)**. No run of ours matched both Zou's init (1.14) and Zou's length. Also our runs: 1000 resampled points vs 3000 fixed; 60 vs 100 members. | Say "init amplitude bracketed (0.88 and 2.64 at full length, 1.12 at 6000 its), all give refs 1 and 5 only". Do not claim an exact init match at full length. |
| D3 | nz = 3: valid radius r_b 3.25 | r_b criterion = first radius with median residual > 1e-4 **or** median contrast < 0.05. For G2_nz3 the trigger is the **contrast** criterion (stripes, contrast ≈ 0.054 at r=0, 0.0498 at r=3.25); residual-only radius would be 4.5. | Do not use nz=3's r_b as a validity radius; report the stripe mode instead. The "exposure law" fit (R² 0.38, 3 points) is weaker still. |
| D4 | nz = 3 seed 1 "collapses" | `night/F3_nz3_seed1/summary.json`: contrast 0.013 (< collapse threshold 0.02), residual 3.2e-6, **relaxed_contrast 0.098** (time stepping regrows labyrinths). nz=8: contrast 6e-4, relaxed_contrast **0.0** (goes to the uniform state). | Call nz=3 seed 1 "near-uniform, low-contrast (0.013)"; reserve "collapse to the uniform state" for nz = 8 and the lr 1e-2 runs. |
| D5 | Collapse mechanism: "gradient reward rises to its clip (1), loses its gradient, lr 1e-2 spike" | `ginn_exact/results/seeds_loss_grid.png`: in ~6 of 10 seeds (3, 5–9) the gradient term is near 1 before the spike; in seeds 0, 1, 2, 4 it sits at 0.1–0.2 when the residual spikes (spikes at it ≈ 690–1850 in all 10). | Mechanism = HYPOTHESIS, "in about half of the seeds". Robust facts: spike, then flat state, all 10 seeds. |
| D6 | "With the PAPER's schedule (lr 1e-3, 20,000 its) it WORKS" | Also: `ginn_exact/results/exact_seed0_it2000_lr1e-3/summary.json` (lr 1e-3, only 2000 its, seed 0) **works**: contrast 0.13, residual 1.4e-5–1.0e-4 over z ∈ [-3,3], relaxed contrast 0.098. A seed-1 run of this was started but is empty (`exact_seed1_it2000_lr1e-3/`, `seeds_it2000_lr1e-3.txt` 0 bytes). | The decisive change is the **learning rate** (1 seed each); 20k its lowers the residual further (5e-6). |
| D7 | "Only one continuous run had 0.73" | Shift-aligned corr(v(-1.05), v(1.05)) recomputed from `dense_fields.npz`: E2 0.73, **W0_3 0.64** (continuous, w0 = 3), P 0.37, F2 0.38; gap runs E1 0.36, F1s1 0.27, F1s2 0.28. | "Continuous runs 0.37–0.73, gap runs 0.27–0.36": the gap does not create extra diversity beyond run-to-run variation. |
| D8 | E2 z-correlation 0.96 / 0.88 / 0.73 at dz 0.5/1/2 | Recomputed (z grid step 0.25): 0.97 / 0.89 / 0.71; dz = 0.1: 1.00 | Either set is fine; cite as ≈0.97/0.89/0.71. |
| D9 | — | `zou_exact/runs/zou_n100_it1000/eval.json` (smoke run: Zou script, 100 nets, **1000 its**): raw 0/100 within 5%, but Newton from these nets reaches **all 10 refs** (5/10/1/5/39/8/6/11/3/1, 11 Newton failures). | Optional supporting fact: early-training Zou nets already lie in the basins of all 10 solutions. |
| D10 | Fixed-code notebook loss "1.7e-5 vs 1.05e-5" | Verbatim GS-fix: final_obj 1.73e-5 (`PINN_exact_seed0_it1000/summary.json`). The current report's 1.5e-5 (line 245) comes from our earlier *replica* (`gs_notebook_replica.py`), a different run. | Both true; cite the verbatim one. |
| D11 | Old report "continuing the same run to 3000 iterations also collapses" (fixed codes, lr 1e-2) | Rests only on our replica (`results/gs_replica_nb_fixedz_lr1e-2.json`), not on the verbatim notebook. | Keep only with "in our replica". |

No discrepancies found in: Zou verbatim counts (4/6/1/5/68/5/1/7/1/0 = 98/100), Newton 2000-start search (10, closed under symmetry), init-basin numbers, nz=0 numbers, G2 r_b for nz 1/2, w0=3, relaxation (37/41), 10/10 notebook collapse, residual range 4.3e-6–2.1e-5 for P. Bratu numbers in main-2.tex match `experiments/results/report_numbers.json`.

---

## 1. Claims tables

### 1A. 2D problem (Zou et al.)

| ID | Proposed wording | Numbers | Source | Runs | Strength |
|---|---|---|---|---|---|
| Z1 | Our FD/Newton reference set (10 solutions) is complete at this discretization: a 2000-start Newton search (random smooth modes up to 5×5) finds exactly the same ten and no others; the set is closed under the square's symmetry group. | 2000 starts, n_found 10, n_new 0 | `experiments/results/pde2d_fd_search2000.json` (+ `pde2d_fd_references_search2000.npz`) | 1 search | ESTABLISHED |
| Z2 | Symmetry orbits: {1}, {5}, {2,4,6,8}, {3,7,9,10}; centre values −1.07 … 3.08. | — | CLAUDE.md (checked 2026-12-06); `results/report_numbers.json` → `pde2d.fd_umid` | — | ESTABLISHED |
| Z3 | Our ensembles (hard BC u = x(1−x)y(1−y)NN, 1000 resampled points, Adam 1e-3 no decay, 30k its) reach only refs 1 and 5. | σ=1 (±2σ cut, actual std 0.88): 479/21; σ=3 (actual 2.64): 291/208, 1 failure; median error 2.1e-4 / 5.9e-4 | `results/summary_2d_n500_std{1.0,3.0}_rel_it30000_seed0.json` | 2 × 500 nets | ESTABLISHED |
| Z3b | Earlier runs with PyTorch's absolute ±2 cut (actual std 1.12 / 0.88; 60 nets, 6000 its) also reach only refs 1 and 5. | σ=3: 55/5; σ=1: 58/2 | `results/summary_2d_n60_std{3.0,1.0}_it6000_seed0.json` | 2 × 60 nets | ESTABLISHED (for that length) |
| Z4 | The authors' released script, run verbatim (only change: 500 → 100 networks), recovers 9 of the 10 references without any refinement: 98 of 100 networks are within 5% of a reference. | per ref 1–10: 4/6/1/5/68/5/1/7/1/0; 2 unconverged; median nearest error 1.2e-2; boundary max |u| median 0.016 | `experiments/zou_exact/runs/zou_n100/eval.json`, `run_info.json` (88 min GPU) | 100 nets, 1 run | ESTABLISHED (1 run of 100 nets) |
| Z5 | The missing reference 10 is a symmetry image of refs 3, 7, 9 (its orbit received 3 networks in total), so the ensemble covers all four symmetry classes. | orbit {3,7,9,10}: 1+1+1+0 | Z2, Z4 | — | ESTABLISHED |
| Z6 | Newton polishing of the converged networks changes no assignment; the 2 unconverged networks go to refs 2 and 8. | after Newton 4/7/1/5/68/5/1/8/1/0, 0 failures, 0 new solutions | `zou_n100/eval.json` | 100 | ESTABLISHED |
| Z7 | The paper's description is not sufficient to reproduce this; released code differs in init (nominal std 5, absolute ±2 cut, actual 1.14 vs "std 3" in paper), soft boundary penalty (400 points), 3000 fixed collocation points, LR ×0.1 at 20k. | truncnorm std(5, ±2) = 1.142 | `experiments/zou_exact/main_2d_case6_high.py` lines 66–76, 112; `models.py` line 45 | — | ESTABLISHED |
| Z8 | Leading hypothesis for our 2/10: the hard-BC factor (≤ 1/16) shrinks every initial field about 30-fold (median RMS 6.19 → 0.20), so all members start near u = 0, in the basins of the two small symmetric solutions. Basin proxy (Newton started from the initial network fields, 100 inits): raw init → refs 1,3,5,8,9 (38/1/4/1/1, 55 failures); hard-BC init → refs 1 and 5 only (91/9); hard-BC ×16 → refs 1,4,5,6,8,10 (44/2/13/6/1/1, 33 failures). | as left | `experiments/zou_exact/runs/init_basins.json`; script `experiments/zou_exact/init_basins.py` | 100 inits × 3 | HYPOTHESIS (CPU proxy, no training) |
| Z9 | Ablation (Zou script, one change at a time: hardbc / hardbc16 / resample, 100 nets × 30k each) — **result placeholder**. Pre-registered predictions: hardbc → only refs 1,5 (80%); hardbc16 → ≥5 refs (60%); resample → ≥7 refs (70%). | — | to appear: `experiments/zou_exact/runs/zou_n100_{hardbc,hardbc16,resample}/eval.json`; predictions in `experiments/overnight/FOLLOWUP.md` | 0 | **PENDING** (not run; only 300-it, 10-net smoke tests exist in `runs/smoke_*` — not evidence) |
| Z10 | Ensemble size and training length are not the cause of our gap (500 nets × 30k its, matched to the paper). | Z3 | Z3 | — | ESTABLISHED |
| Z11 | (optional) Networks of the released script after only 1000 its already lie in the basins of all 10 solutions (Newton from them reaches all ten). | 5/10/1/5/39/8/6/11/3/1, 11 failures | `zou_exact/runs/zou_n100_it1000/eval.json` | 100 (smoke run) | SUPPORTED |

### 1B. Gray-Scott: reproduction of GINN App. B.1

| ID | Proposed wording | Numbers | Source | Runs | Strength |
|---|---|---|---|---|---|
| G1 | The GINN repository contains no Gray-Scott weights; we ran the authors' two notebooks verbatim (code cells executed unchanged; only device and, where stated, lr/iterations substituted; missing `toy_tasks` imports aliased). | commit 25a56faf | `experiments/ginn_exact/run_notebook.py`, `shim/`, summary `source`/`substitutions` fields | — | ESTABLISHED |
| G2 | Our residual equals the notebook's residual formula exactly. | ratio 0.9999998–1.0000000 in 13 runs | `night/*/summary.json` → `c0_residual_ratio_notebook_over_ours` | 13 | ESTABLISHED |
| G3 | GS-nb with its own settings (lr 1e-2, 2000 its) collapses to an almost uniform field in 10 of 10 seeds, after a residual spike between iterations ≈ 700 and 1850. Time stepping sends every collapsed field to the uniform state. | contrast 0.0003–0.014 (authors' own logged run had patterns); final residual 3.0e-6–8.7e-6; relaxed contrast 0.0 in all 10 | `ginn_exact/results/exact_seed{0..9}_it2000/summary.json`, `seeds_it2000.txt`, `seeds_loss_grid.png` | 10 seeds | ESTABLISHED |
| G3b | The collapsed state has a *lower* residual (3–9e-6) than the authors' logged patterned run (8e-6), so the residual loss alone does not prefer patterns. | — | G3; authors' value from notebook output (EXPERIMENT_LOG 2026-12-12) | 10 | SUPPORTED |
| G3c | Mechanism: the clipped gradient reward saturates and loses its gradient, then a lr 1e-2 step throws the model into the flat state. | seen in ~6/10 seeds (D5) | `seeds_loss_grid.png` | 10 | HYPOTHESIS |
| G4 | With the paper's schedule (lr 1e-3, 20,000 its; no other change) GS-nb works: patterned fields with residual 4.3e-6–2.1e-5 at all 121 z in [−3, 3], contrast 0.10–0.12 (reference 0.10), dominant wavenumber 5.8 (time-stepped reference ≈ 7), patterns change smoothly with z (RMS change per Δz = 0.05 step: median 0.0056, max 0.0067). | final obj 5.0e-6; median residual 5.1e-6; 25 distinct patterns along the dense sweep | `ginn_exact/results/paper_seed0_it20000_lr1e-3/summary.json`, `z_sweep.png`, `z_sweep_u.png`, `samples_u.png` | **1 seed** | SUPPORTED (1 seed) |
| G4b | Lowering only the lr (1e-3, still 2000 its) already avoids the collapse (contrast 0.13, residual 1.4e-5–1.0e-4); the learning rate, not the iteration count, decides. | — | `exact_seed0_it2000_lr1e-3/summary.json` | 1 seed | SUPPORTED (1 seed) |
| G5 | The fixed-code notebook GS-fix, run verbatim, reproduces the authors' logged loss order (1.73e-5 vs 1.05e-5 logged); patterns at trained codes (contrast 0.13, k 4.3); between codes the residual rises (to ~1e-3), beyond |z| > 2 to 1e-2 (max 4.9e-2 over [−3,3]). | as left | `ginn_exact/results/PINN_exact_seed0_it1000/summary.json`, `z_sweep.png` | 1 seed | SUPPORTED |
| G6 | The paper's ω0 = 3 also works (notebook uses 4), with coarser patterns. | k 4.63 vs 5.78; contrast 0.122; residual 8.9e-6; r_b 3.25 | `night/W0_3/summary.json` | 1 seed | SUPPORTED |
| G7 | Our earlier negative results (collapse with resampled z unless a diversity term is added) came from the repository's own configuration (nz 3, σ 2, ω0 3, gradient reward on u only, /32, SIREN+posenc), not from the method. | old table numbers unchanged (see 1F) | CLAUDE.md; `experiments/gs_validation.py` vs `ginn_exact/` | — | ESTABLISHED (as a statement about configurations) |
| G8 | Generated fields are not steady states: after 5000 explicit steps the shift-aligned correlation with the start ("stay") is 0.23 for P vs 0.89–0.96 for time-stepped references; time stepping turns them into labyrinths of similar contrast (relaxed contrast 0.098). | stay 0.23 | `paper_seed0_it20000_lr1e-3/summary.json`; references in `results/gs_gallery/gallery.json` | 1 seed | SUPPORTED |
| G9 | A single network without latent (nz = 0, repo setup) gives real labyrinth patterns. | contrast 0.104 / 0.102 (ref 0.10); residual 6.3e-7 / 1.7e-6; k 5.4 | `experiments/results/gs_gallery/gallery.json` runs 20260521_151343, 20260609_015828 | 2 runs | SUPPORTED |
| G10 | Diversity-term runs (repo config, w_div 5e-4) produce large blobs that die to the uniform state under the true dynamics (relaxed contrast 0.000): they are not Gray-Scott patterns. | contrast 0.48, k 1.7 | `results/gs_gallery/gallery.json`, EXPERIMENT_LOG 2026-12-11 | several saved runs | SUPPORTED |

### 1C. Latent dimension (P with nz changed, normal z, seed 0 unless stated)

| ID | Proposed wording | Numbers | Source | Runs | Strength |
|---|---|---|---|---|---|
| L1 | nz = 1 and nz = 2 work: patterned, low residual over a large latent ball. | nz1: residual 5.1e-6, contrast 0.12, k 5.8, r_b 4.25; nz2: residual 2.4e-6, contrast 0.123, k 5.1, r_b 4.75 | `night/P_reeval/summary.json`, `night/G2_nz2/summary.json`, `radial.png` | 1 seed each | SUPPORTED (1 seed) |
| L2 | nz = 3 is at the edge: seed 0 avoids collapse but switches to a straight-stripe mode (k = 2, contrast 0.054; under time stepping 8/10 sampled fields become labyrinths, 2/10 decay to uniform); seed 1 is near-uniform (contrast 0.013). | stay 0.013; F3: residual 3.2e-6, relaxed contrast 0.098 | `night/G2_nz3/summary.json`, `samples_u.png`; `night/F3_nz3_seed1/summary.json` | 2 seeds | SUPPORTED |
| L3 | nz = 8 collapses to the uniform state (contrast 6e-4, residual 9e-8 — lower than any patterned run). | relaxed contrast 0.0 | `night/G2_nz8/summary.json` | 1 seed | SUPPORTED (1 seed) |
| L4 | A simple "exposure law" (r_b² linear in nz) is not supported. | fit r_b² = 24.6 − 3.75 nz, R² 0.38, 3 points; nz3 r_b set by contrast (D3) | `experiments/overnight/REPORT.md` (G2 section) | 3 | SUPPORTED (as negative) |
| L5 | The latent variation is mostly not translation: the share of ∂v/∂z explained by the two translation modes is 3% (nz 2) and 10% (nz 3); effective dimension (participation ratio) 1.5 of 2 and 2.4 of 3. | translation share 0.033 / 0.103; PR 1.54 / 2.42 | `night/G2_nz{2,3}/summary.json` → `eff_*` | 1 seed each | SUPPORTED |
| L6 | Within the trained ball, validity extends roughly to the region the training samples cover (nz1 P: residual < 1e-4 up to |z| ≈ 4; E2 trained on U[−2,2]: up to |z| ≈ 2.5). | r_b 4.25 vs 2.75 | `P_reeval`, `E2_full_m2_2` summaries | 2 | SUPPORTED |

### 1D. Collocation topology in z (nz = 1, P with sampler changed)

| ID | Proposed wording | Numbers | Source | Runs | Strength |
|---|---|---|---|---|---|
| T1 | Continuous training on U[−2,2] is valid on the whole interval. | trained median residual 2.6e-6, max 3.5e-6; contrast 0.118–0.122 | `night/E2_full_m2_2/summary.json` (dense) | 1 seed | SUPPORTED |
| T2 | Training z only on [−2,−1] ∪ [1,2] (gap of width 2) leaves the gap invalid in all three seeds: residual barrier (max in gap / median in trained z) 1040x, 335x, ≈1.7×10^4x; fields at z = 0 are unpatterned (visual), even though their contrast stays ≥ 0.086. | trained medians 1.2e-5 / 1.2e-5 / 2.7e-6; gap max 1.3e-2 / 4.0e-3 / 4.6e-2 | `night/E1_gap1`, `night/F1_E1_seed1`, `night/F1_E1_seed2` (summary dense, `z_sweep.png`, `z_sweep_u.png`) | 3 seeds | SUPPORTED (3 seeds) — strongest GS result |
| T3 | A wider gap (training on 3 < |z| < 4) gives the same, barrier 2693x. | gap max 4.3e-2 | `night/E3_gap3/summary.json` | 1 | SUPPORTED |
| T4 | A gap of width 0.5 (|z| < 0.25 excluded) is bridged: ratio 2 (gap max 6.7e-6). | trained median 4.0e-6 | `night/F2_gap025/summary.json` | 1 seed | SUPPORTED (1 seed) |
| T5 | For the wide gap the residual inside the gap follows the one-sided extrapolation curve outside the trained set (no interpolation bonus); for the narrow gap there is one (7e-6 at 0.25 from the edge vs ~1e-4 when extrapolating). | E1 gap vs outside at distance 0.1/0.25/0.5/1.0: 1.6e-5/1.6e-5, 9.9e-5/5.5e-5, 1.6e-3/5.7e-4, 1.2e-2/1.4e-2 | `night/followup_analysis.json` → `A1_*` | 1 seed | SUPPORTED |
| T6 | Validity extends only a short "validity length" beyond the sampled set (between ≈0.25 and 1 in z), much shorter than the distance over which the pattern stays recognisable (E2 aligned correlation 0.97 / 0.89 / 0.71 at Δz = 0.5 / 1 / 2). | — | T4, T2, T5; recomputed from `night/E2_full_m2_2/dense_fields.npz` | 1–3 | HYPOTHESIS-level summary of SUPPORTED facts |
| T7 | The gap does not create diversity: correlation between the fields at z = −1.05 and +1.05 is 0.27–0.36 in gap runs and 0.37–0.73 in continuous runs (P 0.37, F2 0.38, W0_3 0.64, E2 0.73). The earlier "two islands hold different patterns" (E1 vs E2 corr 0.30) compared two different networks and is withdrawn. | — | recomputed from `night/*/dense_fields.npz` with `gs_gallery.shift_corr`; `overnight/FOLLOWUP.md` correction | 7 runs | SUPPORTED |
| T8 | Validity is set by where collocation samples are placed (fixed codes: valid only at the codes; gaps: invalid gaps; continuous: valid interval), not by network smoothness. | G5, T1–T4, fixed-code table in report (residual at new codes 3.5e-3 / 3.9e-2 / 9.6e-2) | as cited | — | SUPPORTED |

### 1E. Relaxation / tolerance picture

| ID | Proposed wording | Numbers | Source | Runs | Strength |
|---|---|---|---|---|---|
| R1 | Time-stepping the continuous generator's fields at 41 z in [−2, 2] (Δz = 0.1) for 20,000 explicit Euler steps gives true steady states (median residual 1.1e-8, all patterned, contrast ≥ 0.097) — 37 different ones (modulo translation, shift-distance < 0.025). | neighbour end-state correlation median 0.67; 31 of 40 neighbour pairs < 0.9 | `night/followup_analysis.json` → `A2`; `night/A2_relaxed.npz`; script `ginn_exact/analyze_followup.py` | 1 model (E2) | SUPPORTED (1 model) |
| R2 | So the generator's outputs (residual ~1e-6) are slowly evolving near-solutions spanning many basins of attraction, not a continuous family of exact steady states. | R1, G8 | — | — | SUPPORTED |
| R3 | Interpretation: at tolerance ~1e-5 the set of acceptable fields is connected (slow manifold), at ~1e-8 the steady states are isolated and numerous; a continuous latent is possible only because the generator's residual floor lies above that transition. Open: does continuity break if the residual is pushed toward 1e-8? | — | — | — | HYPOTHESIS |
| R4 | Earlier Newton/Jacobian test (repo generators): refinement did not converge (RMS 3e-3 → 1e-4), dense spectrum of small singular values 1e-6..2e-4, inconclusive. | — | `results/gs_exp1.json`, EXPERIMENT_LOG Exp 1 | 1 | SUPPORTED (inconclusive) |

### 1F. Old Gray-Scott material (repo configuration) — still numerically correct, must be labelled as repo configuration

| ID | Content | Source | Status |
|---|---|---|---|
| O1 | Table tab:gs (diversity term, nz 1/3/8, 3 seeds, residual ~1e-3, diversity 0.16/0.43/0.54) | `results/gs_latentdim_nz*_it3000_seed*.json`, `report_numbers.json` → `gray_scott` (spot-checked nz1: 1.31/1.11/1.21e-3 → 1.2e-3 ± 1e-4) | numbers correct; patterns are not GS patterns (G10) → demote to appendix or one sentence |
| O2 | Table tab:gsfail (repo config, one seed each) | `results/gs_latentdim_nz3_it4000_*`, `gs_replica_*`, logs | numbers correct; label "repository configuration" |
| O3 | Near-uniform state (u,v) ≈ (0.46, 0.18), residual 2.7e-4, loss 7e-8; 4(F+k)²−F = 9e-4 | CLAUDE.md correction 2026-11-06; nz=8 collapse residual 9e-8 consistent (`G2_nz8`) | correct |
| O4 | Fixed codes (replica, lr 1e-3, 3 seeds): residual new codes 3.5e-3 / 3.9e-2 / 9.6e-2 | `results/gs_replica_fixedz_sweep_nz*_s*.json` (spot-check nz8 s0: fresh 9.8e-2) | correct; consistent with G5 and T8 |
| O5 | Interpolation barriers 600x / 1700x between fixed codes | `results/gs_exp2.json` | correct for fixed codes only |

### 1G. Bratu (unchanged; spot-checked against `experiments/results/report_numbers.json`)

| ID | Claim in main-2.tex | Check | Strength |
|---|---|---|---|
| B1 | 19/400 = 0.0475 [0.031, 0.073], all within 5%, median error 1.1e-3 (l. 84, tab. 1) | `bratu_big`: 19, ci [0.0306, 0.0730], failed 0, median_err 1.108e-3 ✔ | ESTABLISHED |
| B2 | 16/250 = 0.064 [0.040, 0.101] | `bratu_seeds.1.0` ✔ | ESTABLISHED |
| B3 | Table tab:bratu (σ sweep) | `bratu_seeds` ✔ all cells | ESTABLISHED |
| B4 | Mann–Whitney p < 0.01 | 0.0071 ✔ | ESTABLISHED |
| B5 | Spearman 0.77 | 0.770 ✔ (0.90 absolute not in JSON; from earlier session) | ESTABLISHED |
| B6 | σ=2: 171 / 70, 2.1e-3 vs 7.8e-5 (factor 27 = norm ratio, absolute RMS equal) | `sigma2_branch_compare` ✔ | ESTABLISHED |
| B7 | Long runs 17→1 failures, 25/24 split, 8.7e-4; σ=2 2→0 | `bratu_long` ✔ | SUPPORTED (1 ensemble) |
| B8 | λ sweep upper 12/14/24/23/17, ≤3 failed | `bratu_lambda_sigma2` ✔ | SUPPORTED (1 ensemble each) |

---

## 2. Figure inventory

### New figures made (script `experiments/make_rewrite_figures.py`, CPU, reads JSON/NPZ only; output `literature/overleaf-source/figures/`)

| File | Content | Data |
|---|---|---|
| `gs_zsweep_gap.png` | Three stacked panels: residual vs z ∈ [−3,3] (log) for continuous U[−2,2] (E2), gap of width 2 (E1, seed 0), gap of width 0.5 (F2), training ranges shaded; below, u fields at z = −1.5, −0.5, 0, 0.5, 1.5 for continuous (top row) and gap 2 (bottom row: unpatterned in the gap). | `night/{E2_full_m2_2,E1_gap1,F2_gap025}/summary.json` (dense), `night/{E2_full_m2_2,E1_gap1}/dense_fields.npz` |
| `gs_latentdim_radial.png` | Left: median residual vs latent radius (log; dashed 1e-4). Right: median contrast vs radius (dashed 0.05). Lines nz = 1, 2, 3, 8 (seed 0). | `night/{P_reeval,G2_nz2,G2_nz3,G2_nz8}/summary.json` → `radii`, `radial_median_*` |
| `pde2d_found_counts.png` | Grouped bars: % of members within 5% per reference 1–10, counts printed; ours σ=1 (500), ours σ=3 (500), Zou released script (100). | `results/summary_2d_n500_std{1.0,3.0}_rel_it30000_seed0.json`, `zou_exact/runs/zou_n100/eval.json` |

Suggested captions: (i) "Gray–Scott generator (n_z = 1, paper schedule, seed 0): stationary residual along z when training codes are drawn from the shaded set. Below: u at five z." (ii) "Radial median residual and contrast over 30 latent samples per radius, n_z = 1, 2, 3, 8 (one seed each)." (iii) "2D problem: share of members within 5% of each reference."

### Existing PNGs suitable as report figures

| File | Use | Note |
|---|---|---|
| `literature/overleaf-source/figures/pde2d_branches.png` | 10 references (keep) | caption counts are for our runs; add Zou counts in text or use new bar chart |
| `literature/overleaf-source/figures/bratu_{big_hist,seeds,lambda}.png` | keep | unchanged |
| `experiments/ginn_exact/results/paper_seed0_it20000_lr1e-3/z_sweep_u.png` | strip of 12 u fields along z ∈ [−3,3], working reproduction (smooth morphing) | good for Part 1 GS; tiny titles, copy to figures/ |
| `experiments/ginn_exact/results/seeds_loss_grid.png` | 10 loss curves of verbatim notebook at lr 1e-2 (spike + collapse) | appendix; legend lists an empty "diversity" line; no seed labels |
| `experiments/ginn_exact/results/night/G2_nz3/samples_u.png` | stripe mode at nz = 3 and its relaxation | optional, small |
| `experiments/ginn_exact/results/night/*/z_sweep.png`, `radial.png` | per-run diagnostics | superseded by the two new GS figures |
| `literature/overleaf-source/figures/gs_latentdim.png`, `gs_interpolation.png` | old repo-config figures (tab:gs, fixed-code interpolation) | drop or move to appendix; they show repo configuration |

Not yet made (optional): relaxation figure from `night/A2_relaxed.npz` (41 end-state v fields along z with label changes) — would illustrate R1; not made to stay within 3 figures.

---

## 3. Statements in current `main-2.tex` that are wrong, obsolete or need reframing

| Line(s) | Current statement | Problem | Replacement fact |
|---|---|---|---|
| 16 | Title "Recovering Multiple Solutions … Ensembles and Latent Variables" | Not wrong; agreed framing differs | Agreed: "Reproducing multi-solution PINNs: hidden settings, their mechanisms, and what a latent generator really learns" (student decides) |
| 32 | "even at the published ensemble size … every converged member reaches one of the same two" | True for our setup only; omits main new result | Add Z4: released script verbatim finds 9/10 (98/100 nets); Z8 leading hypothesis; Z9 pending |
| 32 | "The authors' released code differs … we list these differences." | Obsolete: we ran it | Z4, Z7 |
| 32 | "For a stationary Gray–Scott generator, latent codes resampled in every iteration collapse … unless an explicit diversity term is added, which … keeps the residual high (10^-3)" | **Wrong as a general statement** — holds only for repo config | G3/G4: verbatim notebook collapses at its own lr 1e-2 (10/10), works at the paper's lr 1e-3 (residual ≤ 2.1e-5 over z ∈ [−3,3], 1 seed) without any diversity term |
| 32 | "Training on ten fixed latent codes … only at the trained codes …" | True but now a sub-case of T8 | Reframe: validity follows sampling (fixed codes, gap experiments) |
| 32 | "In our setups, the latent variable thus represents a few isolated patterns rather than a continuous family of solutions." | **Wrong** for the working configuration | nz ≤ 2 gives a continuous family of near-solutions (residual ~1e-6–1e-5) that are not steady states; relaxation gives 37 distinct steady states from 41 z (R1–R3) |
| 33 | Keywords | — | consider adding "reproducibility", "latent generator" |
| 41 | Research question | Still OK; could add "and which undocumented settings matter" | — |
| 43 | Parts description: Part 2 "effect of the latent dimension n_z in a Gray–Scott generator" | Incomplete | Part 1 also includes GS reproduction; Part 2 adds collocation topology and relaxation |
| 77 | "two SIREN networks (… ω0 = 3) … The paper does not state the latent dimension." | Incomplete | Paper-linked notebook: nz = 1, ω0 = 4, z resampled, lr 1e-2, 2000 its, gradient reward on u and v /64, clipped at 1; fixed-code notebook: 10 codes, ω0 = 3, lr 1e-2, 1000 its |
| 77 | "Section gs examines whether our generators, built after this description, behave the same way." | Obsolete | We now run the authors' notebooks verbatim |
| 98 (tab:p1) | 2D row: "ensemble finds 2" | Incomplete | Add row/entry: released script (100 nets): 9 of 10 (98/100 within 5%) |
| 113 | "So in our setup ensemble size and training length are not the reason for the gap to Zou" | Still true; must now continue with Z4/Z8 | — |
| 113 | Init description "truncated at ±2σ, so that the spread is close to the stated σ, as the paper's description suggests" | True, but D2: actual std 0.88 / 2.64; Zou's actual is 1.14 | state actual stds |
| 115 | "We have not run the released code, so we cannot say which of these differences matters." | **False now** | Z4–Z6; which difference matters = Z8 hypothesis, Z9 pending |
| 115 | "Anyone reproducing this example should start from the code rather than the paper." | Now backed by evidence | keep, cite Z4 |
| 117–135 (tab:zoucode) | Table OK; add "Result" row | — | Paper: 10 patterns; released code (ours, verbatim, 100 nets): 9/10 raw; ours: 2/10. Init row "Ours": add actual stds 0.88/2.64 (first runs 1.12/0.88) |
| 140 (fig:2d caption) | counts for σ=3/σ=1 only | Incomplete | add Zou counts or use `pde2d_found_counts.png` |
| 188–189 | GS setup: "SIREN with positional encoding, σ = 1, diversity weight 5e-4, 3000 its, batch 10, nz ∈ {1,3,8}" as *the* GS experiment | Repo configuration, not GINN's | Main GS experiment = verbatim notebook (G1–G4); repo config → short paragraph/appendix |
| 191–210 (tab:gs) | Diversity-term generators | Patterns die to uniform under dynamics (G10); repo config | demote / label |
| 215 (fig:gsdim) | same | same | replace by `gs_latentdim_radial.png` + `gs_zsweep_gap.png` |
| 219 (i) | "diversity increases with latent dimension 0.16→0.54" | Repo config with diversity term; in the working config nz ≥ 3 degrades (L2, L3) | replace by L1–L3 |
| 219 (ii) | "None of the generators solves the stationary equations accurately: residuals about 1e-3" | **Wrong in general**: working config reaches 2–5e-6 | G4, L1 (still not steady states, G8) |
| 219 (ii) | "without the latter (nz=3, σ=2) the generator collapses" | repo config only | label |
| 219 (iii) | "patterns much coarser than reference (k 1–2 vs 7)" | Repo config; working config k 5.1–5.8 | G4, L1 |
| 221 | "Why do patterns disappear? Training dynamics." whole paragraph | Mechanism (near-uniform state with lower loss, capped gradient reward, lr 1e-2 spike) still valid and now confirmed in the verbatim notebook (G3, 10/10); flattening with nz=3 σ=2 is repo config | Keep the mechanism, attach to G3; delete "Only the diversity term gives high contrast and diversity together" (**wrong**: G4 gives contrast 0.12 with no diversity term) |
| 223–243 (tab:gsfail) | repo config | — | label "repository configuration", or appendix |
| 245 | "We replicated its training cell with our own code … 1.5e-5 … continuing to 3000 iterations also collapses. Resampling … collapses in the same way." | Now superseded by verbatim runs (D10, D11); "resampling collapses" true only at lr 1e-2 | G3, G4, G5 |
| 245 | "Fixed codes with nz = 8 therefore give diverse patterns at the trained codes only." | true; reframe under T8 | — |
| 263 | "So, in our generators, distinct patterns are not connected by a continuous path of solutions." | **Wrong** for resampled-z nz=1/2 (residual ≤ 2e-5 along the whole z line, G4/T1) | true only for fixed codes / across gaps (T2) |
| 263 | "This does not contradict the continuously morphing patterns reported in [GINN], whose trained model is not public and whose training details may differ" | Obsolete: we reproduced the morphing with their notebook | G4; and R1: the morphing family consists of near-solutions that relax to many distinct steady states |
| 263 | Newton/Jacobian "inconclusive" | still true (R4); now complemented by R1 | keep briefly |
| 273 (ii) | "the released code … we have not run it, so the 2-of-10 result describes our setup, not the method" | **False now** | released code 9/10; our 2/10 is due to our setup (Z8 hypothesis, Z9 pending) |
| 273 (iv) | "Our generators are not steady states, and it is open whether a different loss weighting would fix this." | Partially obsolete | R1–R3; add: most GS points rest on 1–3 seeds (G4, L1–L3, T1–T5, R1) |
| 273 | Limitations missing | — | add: single seed for the working GS reproduction and for each latent dimension; Zou ablation pending; one Zou run of 100 nets (not 500) |
| 276 | "The authors' released code differs … running it is the next step to locate the gap." | **Obsolete** | Z4, Z8, Z9 |
| 276 | "For Gray–Scott, a generator with resampled latent codes collapses … unless a diversity term …; with fixed codes … patterns are not accurate steady states." | **Wrong** (repo config) | G3/G4, L1–L3, T2/T4, R1 |
| 278 | "For Gray–Scott, the trained patterns behaved like isolated points separated by non-solutions" | Only fixed codes/gaps; working generator is continuous at tolerance 1e-5 | R3 tolerance picture |
| 278 | "Which latent dimensions a residual-trained generator can use … is the question we plan to address next." | Partly answered now | L1–L3 (2 ok, 3 edge, 8 collapse, seed 0/1) |
| 287–303 (appendix table) | GS column: "SIREN + positional enc., 3000/20,000, latent σ=1, Seeds 3" | Describes repo config | add column/rows for verbatim notebook runs (Section 4 below); 2D: add Zou-script row (100 nets, 30k, std 5 abs cut, soft BC, 3000 fixed points, LR decay) |
| 304 | Software line | Correct (base env torch 2.10.0+cpu confirmed; GPU env 2.2.2) | add wall-clock: GS 20k-it run ≈ 10–12 min GPU; Zou 100 nets × 30k ≈ 88 min GPU; 2000-start Newton search ≈ 11 min |

---

## 4. Reproducibility pointers (for an appendix table)

All from repo root; GPU env `C:\Users\navra\anaconda3\envs\ginn_o_311_gpu\python.exe` (torch 2.2.2 + CUDA), env `KMP_DUPLICATE_LIB_OK=TRUE`. Source notebooks pinned at ml-jku/GINNs @ 25a56faf (`experiments/ginn_exact/*.ipynb`); Zou script from ZongrenZou/PINNs_multiple_solutions `2d_pde/main_2d_case6_high.py` (`experiments/zou_exact/`).

| Experiment | Command | Output |
|---|---|---|
| GS-nb verbatim, 10 seeds (lr 1e-2, 2000 its) | `bash experiments/ginn_exact/run_seeds.sh 0 9 2000` (→ `run_notebook.py --seed s --iters 2000 --lr 1e-2`) | `experiments/ginn_exact/results/exact_seed{0..9}_it2000/`, `seeds_it2000.txt`, `seeds_loss_grid.png` |
| GS-nb, lr 1e-3, 2000 its | `python experiments/ginn_exact/run_notebook.py --seed 0 --iters 2000 --lr 1e-3` | `results/exact_seed0_it2000_lr1e-3/` |
| GS-nb, paper schedule (P) | `python experiments/ginn_exact/run_notebook.py --seed 0 --iters 20000 --lr 1e-3 --tag paper` | `results/paper_seed0_it20000_lr1e-3/` (model.pt, summary.json, z_sweep*.png) |
| GS-fix verbatim | `python experiments/ginn_exact/run_notebook.py --nb PINN --seed 0` (notebook defaults: lr 1e-2, 1000 its; output dir prefix `PINN_`) | `results/PINN_exact_seed0_it1000/` |
| P re-evaluation (radial survey) | `python experiments/ginn_exact/run_night.py --tag P_reeval --iters 0 --load experiments/ginn_exact/results/paper_seed0_it20000_lr1e-3/model.pt` | `results/night/P_reeval/` |
| Latent dim nz = 2, 3, 8 (seed 0) | `python experiments/ginn_exact/run_night.py --tag G2_nz{2,3,8} --nz {2,3,8}` | `results/night/G2_nz*/` |
| nz = 3 seed 1 | `... run_night.py --tag F3_nz3_seed1 --nz 3 --seed 1` | `results/night/F3_nz3_seed1/` |
| ω0 = 3 | `... run_night.py --tag W0_3 --w0 3.0` | `results/night/W0_3/` |
| Continuous U[−2,2] | `... run_night.py --tag E2_full_m2_2 --zsample uniform:-2:2:0` | `results/night/E2_full_m2_2/` |
| Gap 2 (seeds 0,1,2) | `... run_night.py --tag E1_gap1 --zsample uniform:-2:2:1 [--seed 1/2, tags F1_E1_seed1/2]` | `results/night/E1_gap1/`, `F1_E1_seed{1,2}/` |
| Wide gap | `... run_night.py --tag E3_gap3 --zsample uniform:-4:4:3` | `results/night/E3_gap3/` |
| Gap 0.5 | `... run_night.py --tag F2_gap025 --zsample uniform:-2:2:0.25` | `results/night/F2_gap025/` |
| A1 gap-vs-extrapolation, A2 relaxation (CPU) | `python experiments/ginn_exact/analyze_followup.py` | `results/night/followup_analysis.json`, `A2_relaxed.npz` |
| Queues (exact order/timeouts) | `python experiments/overnight/run_queue.py` (night); `bash experiments/overnight/run_day.sh` (day) | `experiments/overnight/logs/`, `REPORT.md`, `FOLLOWUP.md`, `status.json` |
| 2D Newton search, 2000 starts | `python experiments/pde2d_newton.py --search 2000` | `experiments/results/pde2d_fd_search2000.json`, `pde2d_fd_references_search2000.npz` |
| Zou released script, verbatim, 100 nets | `python experiments/zou_exact/run_zou.py --n 100 --tag zou_n100` (30k its, 88 min) | `experiments/zou_exact/runs/zou_n100/` |
| Evaluation vs FD references + Newton polish | `python experiments/zou_exact/eval_zou.py --tag zou_n100` | `runs/zou_n100/eval.json`, `eval_fields.npz` |
| Init-basin proxy (CPU) | `python experiments/zou_exact/init_basins.py` | `runs/init_basins.json` |
| Zou ablation (**PENDING**) | `bash experiments/overnight/run_tonight_zou.sh` (variants hardbc / hardbc16 / resample, 100 nets × 30k, ≈4.5 h) | `runs/zou_n100_{hardbc,hardbc16,resample}/eval.json` |
| Our 2D ensembles | `python experiments/pde2d_validation.py --n 500 --std {1,3} --iters 30000 --trunc_rel --n_domain 1000 --device cuda` | `experiments/results/summary_2d_n500_std*_rel_it30000_seed0.json` |
| nz = 0 / repo-config GS gallery | `python experiments/gs_gallery.py` | `experiments/results/gs_gallery/` |
| Rewrite figures (CPU) | `python experiments/make_rewrite_figures.py` | `literature/overleaf-source/figures/{gs_zsweep_gap,gs_latentdim_radial,pde2d_found_counts}.png` |

Output-folder naming (checked, `run_notebook.py` l. 41): `[PINN_]<tag>_seed<s>_it<iters>[_lr<lr> if lr != 1e-2]`.
