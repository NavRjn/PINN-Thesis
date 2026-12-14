# WRITER_NOTES — revision 2 of `main-2.tex` (2026-12-12)

Backups:
- `main-2.bak-20261212.tex`: before the rewrite.
- `main-2.draft1-20261212.tex`: draft 1, the version the two reviews looked at.

## Build and length
- The build is clean: pdflatex / bibtex / pdflatex ×2 gives no errors and no undefined references or citations. The two largest overfull boxes are 1.3 pt and 2.0 pt, below the 5 pt limit.
- **Total 16 pages:**
  - **main text including references: 13 pages** (pp. 1–13; the references end on p. 13);
  - **appendix: 3 pages** (pp. 14–16).
- Main-text figures: 4 (2D counts, paper-schedule z-sweep, radial, gap). The appendix has 4 figures in two side-by-side rows: 2D references, Bratu histogram, λ, σ sweep.
- Abstract: about 195 words; a script count gives 203 because it counts each math token as a word.
- `refs.bib` is unchanged. Packages added: `float` (for `[H]` placement in the appendix) and a `\UrlBreaks` setting, so that long notebook filenames can break across lines.

## Placeholders (exactly three, all in bold)
1. `Supervisor: [TODO: supervisor name]` in the front matter.
2. `[TODO: commit hash]` in App. A.
3. `[PENDING: Zou ablation result — …]`, in **one place only**: Sec. 4.2, end of "Which difference matters?". The placeholder text itself gives both possible replacements.
   - The abstract, Limitations (ii) and the Conclusion are worded so they need no change either way. They say "a CPU pre-check suggests our exact boundary ansatz as one cause" and "ablation status: Section 4.2".
   - The Table 5 row is now neutral: "2D, ablation (one change at a time)".
   - Optional minimal edits once the result is known:
     - If the ablation confirms the hypothesis, the abstract and Conclusion may say "an ablation supports …".
     - If it was not run, delete the Table 5 ablation row.

## How each review item was handled

### REVIEW.md
| Item | Handling |
|---|---|
| B1 placeholders / uncommitted code | Partly. Reduced to three placeholders, and no text outside the placeholder depends on the ablation. Committing the code, filling in the hash and checking licences are student actions (see the list at the end). |
| M1 narrow-gap bonus | Fixed. Replaced with a within-model comparison (6.7e-6 vs 1.3–1.6e-5 at \|z\|=2.25). The validity length is now "0.25–0.5". |
| M2 correlation chance baseline | Fixed. Sec. 3 defines a chance level of about 0.3 (median 0.28 over 42 pairs). The gap runs are described as "at chance", two continuous runs as near chance, and the text says that 3 vs 4 runs cannot decide. The recognizability sentence with E2's 0.97/0.89/0.71 was cut for length, so the overclaim is gone. |
| M3 uniform vs near-uniform | Fixed. Sec. 2.4 defines the uniform state (1,0) and the near-uniform field (0.46,0.18) with mean squared residual 7e-8. Sec. 3 defines collapse as contrast < 0.02. "Near-uniform" and "decays to (1,0)" are used consistently (abstract, 4.3, 5.2, Table 4 with ‡, App. C). |
| M4 "init not the cause" | Fixed. The text now says "none of these alone explains the gap" and adds that the amplitude of the initial output field may matter rather than the weight std. Initial-field RMS for our σ=1/3 ensembles is not available in REVIEW or EVIDENCE, so it is omitted. |
| M5 basin proxy | Fixed. The text states that the proxy favours ref 1 (38/45) while training ends mostly in ref 5 (68/100), and calls the hypothesis "weakly supported". The abstract says "suggests … as one cause". |
| M6 commented-out lr drop and stored output | Fixed. 4.3 mentions the commented-out lr 1e-3 switch and its remark, and the stored patterned run (last logged training residual 8.2e-6, gradient term 0.985). Heading softened to "our runs collapse"; closing sentence as suggested. |
| M7 mechanism | Fixed. Dropped. The text keeps only the 6/4 split, adds that the stored run sat at the clip, and says "we have no mechanism". |
| M8 residual scale | Fixed. Sec. 3 says the reaction terms are about 1e-2, so 1e-4 is an RMS imbalance as large as the terms and 5e-6 about 20%. It also says the thresholds were fixed beforehand and mark clear non-solutions. A relative-residual column was not added (space). |
| M9 smoothness overclaim | Fixed, with the reviewer's wording. |
| M10 one-seed positive result, no figure | Fixed. The heading says "qualitative result (one seed)". "One seed" is added in the abstract, the intro and the Conclusion. New Fig. 2 (`gs_paper_schedule_zsweep_u.png`) is added, and the text notes the patterns are about 20% coarser (k 5.8 vs 7). |
| M11 abstract overclaims | Fixed: "reference or time-stepped solutions", "candidate settings", "(one seed per setting, no tuning)", "near-uniform field", "(one run)". "One model" for the relaxation was not added to the abstract, for length; it is stated in 5.4 and Limitations. |
| M12 one deforming labyrinth; generator recovers none directly | Fixed in 4.3, in 5.4, and in the Conclusion, which now answers the research question for both approaches. |
| M13 relaxation control | Partly. Caveat added (no perturbation test; fields stored in half precision), plus robustness to the threshold choice (31–40 states). The control run itself was not done, because no new experiments were allowed. |
| m1 median 6.3e-6 | Fixed. |
| m2 Table 4 caption, means vs medians | Fixed. |
| m3 Notebook B ran on CPU | Fixed. |
| m4 Part 2 substitutions | Fixed: one sentence in 4.3. |
| m5 Limitations seed counts | Fixed: gap 2 has three seeds; the wider gap and gap 0.5 have one each. |
| m6 Notebook B vs replica, confounding | Fixed. 5.3 says Notebook B is confounded with lr and length, and cites the lr 1e-3 replica numbers. |
| m7 batch size in gap runs | Fixed: "about half as many codes per iteration". |
| m8 √nz shell | Fixed: parenthetical in 5.2. |
| m9 stripes have lower residual | Fixed: "in both cases the loss reaches a lower value with a simpler state". |
| m10 nz=0 is not a baseline | Fixed. Now "for orientation"; the table footnote says "different code" and notes its ten-times lower residual. |
| m11 Seeds row of Table 2 | Fixed. |
| m12 notebook details | Fixed: "Other" row (grid shift), plus sigmoid output, periodic positional encoding and batch mean in the Networks and Gradient-reward rows. Sigmoid was verified for Notebook A only, so it is not claimed for B. |
| m13 "last logged training residual" | Fixed. |
| m14 licences | Declined in the text; student action (see list). |
| m15 reference initial conditions | Fixed in Sec. 3. |
| m16 3e-7, "every run" | Fixed. |
| m17 Spearman 0.90 / decades | Fixed: both removed. Only ρ = 0.77 remains, which is in `report_numbers.json`. |
| m18 "probably partly" | Fixed. |
| m19 success rule for 2D | Fixed. The rule now covers Bratu and 2D, evaluated at the 48×48 interior FD nodes (as in `eval_zou.py`). |
| m20 "consistent with" | Fixed. |
| m21 Conclusion answers RQ; Bratu "one ensemble" | Fixed. The RQ is answered. "(one ensemble)" is in the 5.1 heading and not repeated in the Conclusion. |
| m22 length | Fixed: 13 pages. |
| m23 Fig. 6 readability | Partly. Width is 0.66\textwidth (the supervisor said ≥ 0.55 is fine). No colour bar, because the colour range is not known without regenerating the figure. |
| m24 Bratu flags | Fixed. Four Bratu rows with flags and seeds, from `bratu_validation.py` argparse and the result filenames (σ sweep seeds 0–4, 400 nets seed 11, long runs seed 0, λ sweep seed 0). |
| m25 Limitations additions | Fixed: thresholds, visual judgement, chance level, CUDA reproducibility. |
| n1 figure order | Fixed. Main-text figures 1–4 appear in citation order; appendix figures are 5–8. |
| n2 exact p = 0.008 | Fixed. |
| n3 epochs | Fixed: "(one batch per epoch, so we call them iterations)". |
| n4 10–12 min | Fixed. |
| n5 jargon | Fixed: the smoke-run sentence was deleted; "Newton polishing" became "refining each network output with Newton's method". |
| n6 Fig. 2 seed 0 | Fixed (2D figures now say seed 0). |
| n7 peer-reviewed GINN | Declined: not verifiable without fetching the source, and no unverified reference may be added. Student to check. |
| n8 e-mail / institute | Student action. |
| n9 credit notebook for bifurcation number | Fixed: "as computed in the authors' notebook". |

### SUPERVISOR_REVIEW.md
| Item | Handling |
|---|---|
| P1-1a Fig. 1 (Bratu histogram) to appendix | Fixed (App. D). |
| P1-1b Fig. 4 (σ sweep) to appendix | Fixed (App. D). |
| P1-1c smoke-run sentence | Fixed (deleted). |
| P1-1d shorten Newton proxy, drop predictions | Fixed. The predictions are no longer in the main text; they remain in `FOLLOWUP.md`. |
| P1-1e Fig. 2 (references) smaller, counts caption | Moved further than asked: to App. D for length, side by side with the histogram. The caption says the counts are ours and points to the bar chart. |
| P1-1f λ in one sentence | Fixed. |
| P1-1g participation ratio / exposure law | Fixed. Both cut; only "3% and 10% translation" remains. |
| P1-1h correlation list, extrapolation | Fixed. |
| P1-1i Conclusion shorter | Fixed (about 7 lines). |
| P1-1j / k / l small tightening | Fixed. The uncertainty parenthetical is shortened. The mechanism is removed entirely (stronger than l, following REVIEW M7). |
| P1-2 new GS figure | Fixed. Fig. 2, at 0.88\textwidth in 4.3; the caption says field u, seed 0, one run. The pointer to Fig. 6 was removed. |
| P1-3 "(60 networks, 6000 iterations)" | Fixed. |
| P1-4 soften two sentences | Fixed: "In these runs …" and "In this run, …". |
| P1-5 quotation, "qualitatively", folder check | Quotation marks removed (now a paraphrase). "Qualitatively" added, with "we did not compare residual values". I could not verify whether App. B.1 reports residuals, so the text does not say it does not. Checking the folder at the commit is a student action. |
| P1-6 ablation placeholder | Done: one placeholder, predictions removed from the main text. The run-or-not decision is the student's. |
| P2 abstract "(one run)" and qualifier | Fixed. |
| P2 intro "(one seed)" | The findings bullets were removed for length; the intro paragraph no longer makes that claim, and the abstract, 4.3 and the Conclusion carry "one seed". |
| P2 "provides code but no weights" | Fixed. |
| P2 nz=0 "different code" | Fixed. |
| P2 "lower residual than any patterned run" | Fixed (no longer says "preferring"). |
| P2 Fig. 6 width ≥ 0.55 | Kept at 0.66. |

## Other changes in this revision
- The intro findings bullets were removed for length; the abstract and Conclusion carry the findings.
- The gap results are now prose, not a bullet list.
- Limitations are condensed into five items.
- The appendix uses `[H]` placement so that the floats stay in order.

## Open decisions and student actions (unchanged from before, plus new ones)
1. Supervisor line, e-mail, institute name, date, and declaration / AI-use statement: ask the PhD student.
2. Run the Zou ablation (about 4.5 h overnight), or write "untested". Replace the single placeholder either way.
3. Commit and push the experiment folders (`ginn_exact/`, `zou_exact/`, `overnight/`, `gs_gallery.py`, `pde2d_newton.py`, `make_rewrite_figures.py`, result JSONs). Then fill in the commit hash, and check the licences of the copied notebooks and script.
4. Open the GINN repository at `25a56faf` and confirm that `notebooks/PINN/gray_scott` exists. Check whether App. B.1 reports residual values. Check whether a peer-reviewed GINN version exists (n7).
5. Tell the PhD student about the Notebook A learning-rate finding before submission.
6. Rewrite the abstract, introduction and conclusion in your own words without changing the numbers.
7. Optional, if a reviewer insists: the M13 perturbation control (CPU, minutes) and the initial-field RMS for our σ=1/3 ensembles (M4).
