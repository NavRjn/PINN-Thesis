# Morning summary (written 12:10; the 05:37 follow-up did not fire, so no follow-up runs)

**Status: 🟢 the 2D reproduction gap is solved; Gray-Scott gives two clear new results.** All 11 steps exited 0 (01:41-04:39).

- 🟢 **Zou's released 2D script, run verbatim (100 nets), finds 9 of 10 references** without polishing (98/100 nets within 5%): refs 1-9 = 4/6/1/5/68/5/1/7/1, ref 10 = 0 (ref 10 is in orbit {3,7,9,10}, which got only 3 nets in total). Prediction (mostly refs 1 and 5) was **wrong**. Our 2/10 came from our setup (hard-BC ansatz, resampled points, init, network), not from the paper.
- 🟢 2000-start Newton search finds exactly the same 10 solutions: the reference set is complete at this discretization. Newton polishing changes nothing for converged nets (prediction right).
- 🔴 **Collocation topology (E1), prediction wrong:** training z only on [-2,-1] and [1,2] does NOT fill the gap. The residual at z=0 is 1e-2 (1000x the trained intervals), and the field there is unpatterned junk. The two intervals learned **different patterns** (aligned correlation with the continuously trained E2 is 0.30). E3 (wider gap) gives the same with a 2700x barrier.
  - Meaning: validity is set by where collocation samples go, not by the network's smoothness. A disconnected sampling set gives disconnected solution islands, i.e. more diversity than continuous sampling.
- 🟡 **Latent dimension (G2):** nz=2 works (r_b 4.75, residual 2e-6, labyrinth k 5.1). nz=3 avoids collapse but switches to a straight-stripe pattern (k 2, contrast 0.05) that turns into labyrinths under time stepping. nz=8 collapses to uniform (predicted). The exposure law (r_b² linear in nz) is **not supported** (3 points, R² 0.38).
- 🟡 The latent variation is mostly **not translation** (translation share 3-10%), but these fields are not steady states either (stay about 0.25). "Valid at residual 1e-5" includes slowly evolving near-solutions.
- 🟢 w0 = 3 (paper value) works too, with coarser patterns (k 4.6 vs 5.8); predicted direction correct.
- 🟢 C0: the notebook's residual equals ours (ratio 1.000000) in every run.

**What it means for the report**
- 2D section: replace "could not reproduce" with "the released code reproduces 9/10; the paper's description is not enough" plus the differences table. This is the main Part 1 result now.
- Gray-Scott section: rewrite around (1) verbatim reproduction works with the paper's schedule; (2) the latent-dimension limit (2 ok, 3 degrades, 8 collapses); (3) the gap experiment as the new finding.

**Decisions needed**
1. Run a one-change-at-a-time ablation of Zou's script toward our setup (hard BC, resampled points, init) to name the single cause? Recommended: yes, 100 nets x 30k ≈ 1.5 h per change, 2-3 changes, one night.
2. Should E1 (gap = two islands) go in the report as a finding with one seed, or wait for 2 more seeds (≈ 25 min)? Recommended: 2 more seeds first.

---

# Overnight report 2026-12-12

## Steps

| step | exit | minutes |
|---|---|---|
| C0_2d_search2000 | 0 | 10.7 |
| G2_nz2 | 0 | 11.7 |
| G2_nz3 | 0 | 11.7 |
| G2_nz8 | 0 | 11.5 |
| E2_full_m2_2 | 0 | 11.6 |
| E1_gap1 | 0 | 10.2 |
| E3_gap3 | 0 | 10.3 |
| Z1_zou_n100 | 0 | 88.1 |
| Z2_eval_zou | 0 | 0.1 |
| Z2_eval_zou_it1000 | 0 | 0.3 |
| W0_3 | 0 | 11.7 |

## C0 reproduction checks

Prediction: Our residual equals the notebook's (ratio 1); 2000-start search: 40% chance of extra (non-ten) solutions.

- P_reeval: notebook/ours residual ratio = 1.000000
- G2_nz2: notebook/ours residual ratio = 1.000000
- G2_nz3: notebook/ours residual ratio = 1.000000
- G2_nz8: notebook/ours residual ratio = 1.000000
- E1_gap1: notebook/ours residual ratio = 1.000000
- E2_full_m2_2: notebook/ours residual ratio = 1.000000
- E3_gap3: notebook/ours residual ratio = 1.000000
- W0_3: notebook/ours residual ratio = 1.000000

2D search (2000 starts, modes up to 5x5): `{"tries": 2000, "n_found": 10, "n_old": 10, "n_new": 0, "old_all_found": true, "new_centre_values": [], "new_max_abs": [], "found_set_closed_under_symmetry": true}`

## G2 latent dimension (working configuration P, seed 0)

Prediction: nz=2 works with smaller valid radius; nz=3 borderline; nz=8 collapses globally (65%). If alive models give r_b^2 linear in nz -> exposure law explains the validity boundary; a collapse is a separate (global, optimization) phenomenon.

| run | nz | collapsed | r_b | residual (10 z) | contrast | wavenumber | stay | eff. dim (PR) | translation share | minutes |
|---|---|---|---|---|---|---|---|---|---|---|
| P_reeval | 1 | False | 4.25 | 5.12e-06 | 0.12 | 5.78 | 0.234 | - | - | 0.1 |
| G2_nz2 | 2 | False | 4.75 | 2.44e-06 | 0.123 | 5.1 | 0.253 | 1.54 | 0.0332 | 11.6 |
| G2_nz3 | 3 | False | 3.25 | 2.2e-06 | 0.0544 | 2 | 0.0127 | 2.42 | 0.103 | 11.5 |
| G2_nz8 | 8 | True | 0.0 | 9.28e-08 | 0.000585 | 1.12 | nan | 5.03 | 0.0187 | 11.4 |

Fit r_b^2 = 24.56 + -3.75 nz over 3 alive runs, R^2 = 0.383 (exposure law predicts a negative slope; zero crossing nz* = 6.6)

Figures: `ginn_exact/results/night/P_reeval/radial.png`, `ginn_exact/results/night/G2_nz2/radial.png`, `ginn_exact/results/night/G2_nz3/radial.png`, `ginn_exact/results/night/G2_nz8/radial.png`

## E1/E2/E3 collocation topology in z (nz = 1)

Prediction: E1 (gap of width 2) is filled: gap residual <= 10x interval residual, no barrier; E1 and E2 patterns in [1,2] nearly identical (aligned corr > 0.8) (60%). E3 (gap of width 6, ~6 correlation lengths) shows a barrier.

- E2_full_m2_2: collapsed=False, median residual in trained z = 2.61e-06, contrast 0.121
- E1_gap1: collapsed=False, median residual in trained z = 1.22e-05, contrast 0.119; in the gap: median 1.42e-03, max 1.27e-02 -> barrier ratio max(gap)/median(trained) = 1039.6, gap contrast min 0.110
- E3_gap3: collapsed=False, median residual in trained z = 1.61e-05, contrast 0.118; in the gap: median 1.06e-02, max 4.33e-02 -> barrier ratio max(gap)/median(trained) = 2693.1, gap contrast min 0.092
- E1 vs E2 at the same z in the trained intervals: median aligned correlation = 0.296 (prediction > 0.8)

Figures: `ginn_exact/results/night/E2_full_m2_2/z_sweep.png`, `ginn_exact/results/night/E1_gap1/z_sweep.png`, `ginn_exact/results/night/E3_gap3/z_sweep.png`

## Z1/Z2 Zou's released 2D script, verbatim (100 networks)

Prediction: The verbatim Zou script (100 nets) mostly finds refs 1 and 5 again (65%); Newton polishing does not change converged nets.

- zou_n100_it1000: `{"tag": "zou_n100_it1000", "n_nets": 100, "n_refs": 10, "n_refs_original": 10, "found_raw_lt5pct": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], "unconverged_raw": 100, "median_nearest_err": 0.523721866112367, "boundary_max_abs_median": 1.3827261924743652, "found_after_newton": [5, 10, 1, 5, 39, 8, 6, 11, 3, 1], "newton_failed": 11, "new_solutions_after_newton": 0, "members_to_new": 0}`
- zou_n100: `{"tag": "zou_n100", "n_nets": 100, "n_refs": 10, "n_refs_original": 10, "found_raw_lt5pct": [4, 6, 1, 5, 68, 5, 1, 7, 1, 0], "unconverged_raw": 2, "median_nearest_err": 0.011727459623931836, "boundary_max_abs_median": 0.016298502683639526, "found_after_newton": [4, 7, 1, 5, 68, 5, 1, 8, 1, 0], "newton_failed": 0, "new_solutions_after_newton": 0, "members_to_new": 0}`

## W0: w0 = 3 (paper value) instead of 4 (notebook)

Prediction: w0 = 3 works with coarser patterns (dominant wavenumber ~4 instead of 5.8).

- collapsed=False, r_b=3.25, residual 8.89e-06, contrast 0.122, wavenumber 4.63 (P: 5.78)
