# Shared brief for the 2026-12-12 report rewrite (all agents read this first)

## The project
- Bachelor's practical work (JKU Linz) on PINNs for PDEs with non-unique solutions. Report source: `literature/overleaf-source/main-2.tex` (LNCS, 15 pages now, compiles locally: in `literature/overleaf-source/` run `pdflatex main-2 && bibtex main-2 && pdflatex main-2 && pdflatex main-2`).
- Supervisor scope (see `literature/.supervisor-remarks.md`, `literature/tasks.md`, `literature/to-do.md`): Part 1 = compare with published results (Zou et al. 2025 for Bratu and a 2D PDE; GINN, Berzins et al. 2024, App. B.1, for Gray-Scott). Part 2 = open experiments, in particular different latent dimensions. The supervisor's latest note: "just finish it already". The supervisor group includes a GINN author (Brandstetter group, JKU); the direct supervisor is a PhD student. The front matter still has "Supervisor: [TODO: supervisor name]" (leave it; the student fills it in).
- The student rewrites the final text in their own words; the goal now is a correct, complete, well-structured draft that reflects ALL current evidence.
- Project rules: `CLAUDE.md` (repo root) — read its findings blocks. No `rm` in shell. Do not run GPU training. Do not push to Overleaf or commit to git. Findings to the user are bullets starting with 🟢 / 🔴 / 🟡.

## What changed (the report does NOT yet contain any of this; the Gray-Scott section's conclusions are now WRONG)
Evidence files: `experiments/overnight/REPORT.md` (overnight queue, with pre-registered predictions), `experiments/overnight/FOLLOWUP.md` (daytime follow-up, predictions + outcomes), `experiments/EXPERIMENT_LOG.md` (sections dated 2026-12-11 and 2026-12-12), result folders `experiments/ginn_exact/results/` (and `.../night/<tag>/summary.json`, `radial.png`, `z_sweep.png`, `samples_u.png`), `experiments/zou_exact/runs/zou_n100/eval.json`, `experiments/zou_exact/runs/init_basins.json`, `experiments/results/pde2d_fd_search2000.json`, `experiments/ginn_exact/results/night/followup_analysis.json`.

### 2D problem (Zou et al.)
- Our 500-net ensembles (hard BC ansatz u = x(1-x)y(1-y)·NN, resampled points, no LR decay) found only refs 1 and 5 of 10.
- Zou's released script run VERBATIM (`experiments/zou_exact/`, only change n = 500 -> 100) finds 9 of 10 references raw (98/100 nets within 5%; counts per ref 4/6/1/5/68/5/1/7/1/0; ref 10 is a symmetry image of refs 3/7/9). Newton polishing changes nothing.
- A 2000-start Newton search finds exactly the same 10 solutions (the reference set is complete at this discretization).
- Same network (2x50 tanh) and same effective init (std 5 with absolute +-2 cut = actual 1.14; our sigma 3 runs with the absolute cut had 1.12 and also found 2/10). Remaining differences: hard BC, resampled points, LR decay.
- Leading explanation (CPU pre-check, not yet confirmed by training): the hard-BC factor (<= 1/16) shrinks every initial field ~30x (RMS 6.2 -> 0.20); Newton from the shrunken initial fields reaches only refs 1 and 5 (91/9); from 16x-scaled ones refs 1,4,5,6,8,10. An ablation (hardbc / hardbc16 / resample, 100 nets each) is prepared but NOT run yet (the student decides when). The report must present this as "leading hypothesis, ablation pending" with a clearly marked placeholder for the result.

### Gray-Scott (GINN)
- The authors' paper-linked notebook (`gray_scott_PINN_withoutAD.ipynb`: z resampled every iteration, nz = 1, SIREN w0 = 4) run VERBATIM with its own settings (lr 1e-2, 2000 its) collapses to the uniform field in 10/10 seeds (loss spike after the clipped gradient reward saturates). With the PAPER's schedule (lr 1e-3, 20,000 its) it WORKS: residual 4e-6..2e-5 over z in [-3,3], smooth morphing, contrast 0.12. The second notebook (`gray_scott_PINN.ipynb`, 10 fixed codes) run verbatim reproduces its logged loss (1.7e-5 vs 1.05e-5). Our residual equals the notebook's formula exactly (ratio 1.000000).
- Earlier "the continuous latent fails" conclusions came from the repo's own configuration (nz 3, sigma 2, w0 3, u-only gradient term), not from the method.
- Latent dimension (seed 0, paper schedule): nz = 1 and 2 work (valid radius r_b 4.25 / 4.75), nz = 3 is the edge (seed 0 straight stripes k~2 contrast 0.05, seed 1 collapse), nz = 8 collapses. w0 = 3 also works (coarser, k 4.6 vs 5.8). The "exposure law" (r_b^2 linear in nz) is NOT supported.
- Latent variation is mostly not translation (3-10% of dv/dz).
- Collocation topology in z (nz = 1): training z only on [-2,-1] U [1,2] leaves the gap invalid (barriers 1040x / 335x / 17,700x over 3 seeds; fields in the gap are unpatterned); a gap of width 0.5 is bridged (ratio 2). Validity follows the sampled set within a short "validity length" (between ~0.25 and 1 in z), much shorter than the length over which the pattern stays recognisable (~2-3). The gap does NOT create diversity (continuous controls decorrelate as much: corr 0.37/0.38 vs gap runs 0.27-0.36; only one continuous run had 0.73).
- What the generator outputs are: residual ~1e-6 fields that are NOT steady states; time-stepping 41 fields from z in [-2,2] for 20k steps reaches true steady states (residual 1e-8) — 37 DIFFERENT ones; neighbours dz = 0.1 apart mostly end in different labyrinths. Interpretation: at tolerance ~1e-5 the set of acceptable fields is connected (slowly evolving states), at ~1e-8 the solutions are isolated and very numerous; continuity of the latent is possible only because the generator's floor sits above that transition. (Hypothesis-level; the open question is whether continuity breaks if the residual is pushed toward 1e-8.)
- nz = 0 (single network) gives real labyrinth patterns (contrast 0.10, residual 6e-7).
- Most Gray-Scott points rest on 1-3 seeds: must be stated.

### Framing agreed with the student
"Reproducing multi-solution PINNs: hidden settings, their mechanisms, and what a latent generator really learns."
- Part 1: reproduction (Bratu as before; 2D: released code reproduces 9/10, paper description insufficient, leading cause init amplitude under hard BC, pending; Gray-Scott: verbatim notebook works with the paper schedule, fails with the notebook's own lr).
- Part 2: latent dimension limit (2 ok, 3 edge, 8 collapse); validity follows the sampling (gap experiments); generator outputs are transient near-solutions, tolerance-dependent connectivity.
- Old content that is now wrong or obsolete must be removed or reframed (e.g. "continuous latent fails", "patterns disappear because...", fixed-code and interpolation paragraphs should be re-read in light of the new evidence; keep what is still true, mark what came from the repo configuration).
- Bratu content (Part 1 and Part 2 sigma/lambda/long runs) stays unless the evidence agent finds an error.

## Workflow and files (all in `literature/rewrite-2026-12-12/`)
1. `EVIDENCE.md` (evidence agent): every claim the report may make, with exact numbers, source file, seed count, and allowed wording strength; plus a list of claims in the current main-2.tex that are now wrong.
2. `SUPERVISOR_REQUIREMENTS.md` (supervisor agent): scope, structure, length, logistics, must-haves, what a GINN author will check.
3. Writer edits `main-2.tex` (backup first to `main-2.bak-20261212.tex`), keeps it compiling, writes `WRITER_NOTES.md` (what changed, open placeholders).
4. `REVIEW.md` (reviewer) and `SUPERVISOR_REVIEW.md` (supervisor) on the new draft.
5. Writer revises.
