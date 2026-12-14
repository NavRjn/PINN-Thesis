# STATUS (updated 2026-12-14 06:10, all day runs done)

**Overall: 🟢** All experiments done. User rewriting on Overleaf; next: pull + merge results (RESULTS.md), final panel review, push. Submission 2026-12-14 evening.

## 2026-12-14 morning (details: experiments/day1213/RESULTS.md, ready-to-paste LaTeX)
- 🟢 All day runs done (queue 3 finished 04:02). Only main-2.tex edits left: fill markers from RESULTS.md at the merge.
- 🟢 Paper schedule seeds 0-4: 5/5 patterned continuous families (max residual over |z|<=3 up to 6e-5, not 2e-5 as for seed 0).
- 🟢 2D frozen copy (off16, rerun with precomputed offset after the first run spilled GPU memory and was killed): 30/100 outside refs 1&5 [21.9, 39.6]%, all 10 refs found, 45 unconverged. Amplitude, not Adam speed, is the cause. Amplitude figure regenerated.
- 🔴 nz=2: 1/3 seeds work (prediction >=4/5 failed). Report claim "nz=1 and 2 work" must become "only nz=1 reliable". nz=3 3/5 avoid collapse, nz=8 0/3.

## 2026-12-14 13:45 merge
- 🟢 Pulled (1 user edit, l.117), merged, pushed (remote unchanged between pull and push). 15 pp, 0 errors/undefined refs. Filled: 2D frozen copy, paper-schedule 5/5 seeds, amplitude fig with off16, limitations.
- 🟡 User decision: nz seeds 1-4 (nz=2 1/3, nz=3 3/5, nz=8 0/3) held back from the report until the supervisor is consulted; report now says "one seed per setting" for nz. Results in experiments/day1213/RESULTS.md.

## 2026-12-13 evening
- 🟢 Merged the user's Overleaf edits (supervisor name, 3 reworded paragraphs), applied reviewer cuts: 18 -> 15 pp (13 main incl. refs + 1 app.). Appendices B-D gone, commands table moved to README "Reproducing the report". Pushed to Overleaf 22:2x.
- 🟢 Bratu amplitude (5 ensembles each): x4 and frozen-copy off4 both 26.8% upper at sigma 1 (ansatz 6.4%); 11.6/13.6% at sigma 0.5 (ansatz 0%). 🔴 penalty BC: 5% upper, 35% unconverged (prediction failed).
- 🟡 GPU queue (run_queue2.py) running: P seeds 3-4, Zou hardbc_off16, nz3 s2-4, nz2/nz8 s1-2; ETA ~01:20. Pending markers in report: abstract seeds, 2D frozen-copy result, limitations seeds, commit hash, AI-use check.

## 2026-12-13 night (details: experiments/night1213/MORNING.md, RESULTS.md)
- 🟢 Zou ablation: hard BC alone -> refs 1/5 only (90/10, 0 elsewhere); hard BC x16 (initial amplitude restored) -> 40 outside refs 1&5, 8 refs. Cause of our 2/10 = shrunken initial output field, not the BC treatment.
- 🟢 Zou resample variant: 21 outside refs 1&5, 7 refs, 6 unconverged (≈ verbatim 26 / 9): point sampling is not the cause.
- 🟢 Notebook A with its own commented-out Adam restart (lr 1e-3 at it 1000): 10/10 seeds keep patterns, including the 3 that spiked before 1000.
- 🟢 Night findings written into main-2.tex (abstract, 2D l.110, notebook lr, relaxation, limitations, conclusion, App. A rows + toolkit sentence); 18 pp (14 main + 4 app.), 0 undefined refs. Backup: main-2.pre-night-20261213.tex.
- 🟡 Fine z relaxation (E2, 201 z): 57 end states, median plateau 0.01; noise control flips 4/20 -> end state only weakly determined by the generated field.
- 🔴 Open for submission: placeholders (supervisor name, commit hash, l.110 now filled), own-voice rewrite, Overleaf push, GitHub commit.

## 2026-12-12 overnight results (queue finished 04:39; see experiments/overnight/REPORT.md)
- 🟢 Zou's released 2D script verbatim (100 nets): 9 of 10 references. Our 2/10 is caused by our setup, not the paper.
- 🔴 Gray-Scott gap experiment: the generator does not fill untrained z gaps (1000x barrier); two intervals give two different patterns.
- 🟡 Gray-Scott latent dimension: nz 2 works, nz 3 degrades to stripes, nz 8 collapses.
- 🟡 Daytime follow-up done (FOLLOWUP.md): gap barrier robust (3 seeds), small gaps fill, nz=3 is the edge, generator outputs relax to many different steady states.
- 🟡 Tonight: `bash experiments/overnight/run_tonight_zou.sh` (Zou ablation: hardbc, hardbc16, resample; ~4.5 h).

## 2026-12-12 overnight queue (launch notes)
- 🟢 Gray-Scott reproduced: the authors' paper-linked notebook run verbatim works with the paper schedule (lr 1e-3, 20k its); with the notebook's lr 1e-2 / 2000 its it collapses in 10/10 seeds. Report's GS section must be rewritten.
- 🟢 2D text: paper vs released code table added (paper std 3, code std 5 cut at +-2 = actual 1.1; soft BC; fixed points). Not yet pushed to Overleaf.
- 🟡 Queue `experiments/overnight/run_queue.py`: C0 checks, G2 latent dimension (nz 2/3/8), E1-E3 collocation topology in z, Zou verbatim 2D (100 nets) + Newton polish, w0=3. Results -> `experiments/overnight/REPORT.md` (written automatically, predictions registered beforehand).

## 2026-12-11 final format pass
- 🟢 Second review checked: 2D reference set is complete under the square's symmetries (orbits {1},{5},{2,4,6,8},{3,7,9,10}); off-centre label fixed; caveats added (lambda sweep, GS diversity); theta clash fixed.
- 🟢 Format: supervisor line added (placeholder, name needed), institute line cleaned, URL as footnote, margin overflows fixed, ragged table columns, Fig. 2 titles readable, raggedbottom. 14 pages, no undefined refs.
- 🔴 Overleaf push blocked: session cookie in `literature/.overleaf-cookie` expired. Push with `python literature/ol.py push` after refreshing it.

## 2026-12-05/06 reviewer pass
- 🔴→🟢 Bratu "27x error at similar loss" was a normalization artifact (absolute errors equal, 2.1e-4); removed and replaced by a paragraph on error normalization.
- 🟢 Abstract leads with 4.75% [3.1, 7.3] ("consistent with" 6.2%); Gray-Scott summary corrected; intro and outlook frame ensembles (discrete) vs latent variables (continuous); title broadened.
- 🟢 Revision traces and t-SNE removed; GINN contrast softened; lambda input and Xavier justified; units defined; Table 6 fixed; repo URL added.
- 🟢 4 references added and verified (Farrell 2015, Allgower & Georg 2003, HomPINNs 2022, Lakshminarayanan 2017).
- 🔴 2D at the published size (500 nets, 30k its, GPU, sigma 3 and 1): still only refs 1 and 5, the two fully symmetric solutions. Size and length ruled out as the cause.
- 🔴 Remaining (author): own-voice rewrite; push repo (URL is in the report); upload `main-2.tex`, `refs.bib`, `figures/pde2d_branches.png` to Overleaf; send.

## 2026-11-23 audit
- 🟢 All 8 references verified (Crossref/arXiv) with DOIs; Zou et al. now cited as Proc. R. Soc. A 481 (2025) 20250205.
- 🟢 Zou App. B and GINN App. B.1 details verified in the PDFs; no TODO markers left in `main-2.tex`.
- 🔴→🟢 2D init used PyTorch's absolute truncation (actual std 1.12 for nominal 3); disclosed, corrected rerun reported (still 2/10 references, 26/60 not converged at 6k its).
- 🔴→🟢 Untraceable figures: resolution render removed; t-SNE regenerated from a documented run.
- 🟢 Last CLI mention removed; "trivial uniform solution" wording corrected; 2D multiplicity sentence added.
- 🔴 Remaining: author rewrite in own voice; upload `main-2.tex`, `refs.bib`, `figures/tsne_manifold.png` to Overleaf.



## Objectives
1. Practical-work report (supervisor steer: PINNs for 1D/2D PDEs with non-unique solutions; Part 1 compare with published, Part 2 open experiments; no CLI/API/LOC).
2. Understand the Gray-Scott collapse (own research thread, optional).

## Done
- 🟢 Report `literature/overleaf-source/main-2.tex` (definitive), pushed to Overleaf; Bratu reproduces the paper (0.064 vs 0.062).
- 🟢 Gray-Scott failure mode characterised (two collapse modes; fixed vs resampled latent codes; interpolation barrier). See `experiments/EXPERIMENT_LOG.md`.
- 🟡 Newton/Jacobian isolation test inconclusive.

## Pending decisions (user)
| # | Decision | Recommendation | Cost |
|---|---|---|---|
| D1 | Promote the Gray-Scott failure analysis to a headline claim, or keep it as one section | Keep as one section; raise with the supervisor on the call | 0 h |
| D2 | More compute on Gray-Scott (collapse phase diagram, better steady-state solver) | Phase diagram only; skip the solver | ~1-3 h |
| D3 | ~~Run the 2D ensemble at paper scale~~ | Done 2026-12-06 | - |

## Risks
- 🔴 The report is still AI-voiced; the supervisor asked for original work: rewrite in your own words (`literature/REVIEW-main-2.md`, section e).
- 🟡 Details of both source papers were read via web summaries; verify in the PDFs (`literature/SOURCES.md`).
- 🟡 Novelty of the Gray-Scott observation is unchecked (4 quick searches only).

## Decision log
- 2026-11-05: `main-2.tex` is the definitive report; `ol.py` made non-destructive.
- 2026-11-05: use GPU env `ginn_o_311_gpu` for GPU-friendly runs.
- 2026-11-06: Experiments 1-2 time-boxed; no further Gray-Scott experiments without a go from the user.
- 2026-11-06: User approved EXP-3 (static radial survey) and a follow-up; EXP-4 (small-sigma long runs) done. Next step needs a user decision (D2).
