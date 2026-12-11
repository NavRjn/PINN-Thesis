# STATUS (updated 2026-12-06, reviewer pass + 2D at paper scale)

**Overall: 🟢** Draft revised after an external review and the overnight 2D run. Ready for the author's own-voice rewrite, then push the repo and send.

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
