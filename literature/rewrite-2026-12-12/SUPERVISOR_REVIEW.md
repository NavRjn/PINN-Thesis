# Supervisor review of the 2026-12-12 draft (`main-2.tex`, 17 pp.)

Reviewed against `SUPERVISOR_REQUIREMENTS.md`, `EVIDENCE.md` and `WRITER_NOTES.md`. The old version `main-2.bak-20261212.tex` was used for comparison. Line numbers refer to the current `main-2.tex`.

## Verdict: AMBER, close to GREEN

The story is now right, and so is the tone towards both groups. I would let this go out after the P1 changes below and the student's personal logistics items. Nothing here needs a new experiment. The hard-BC ablation is optional, see P1-6.

- 🟢 The scope matches what I asked for. Part 1 is the reproduction (Bratu, 2D with the released code, the GINN notebooks). Part 2 covers Bratu init scale, latent dimension, gaps and relaxation. There is no CLI/API content.
- 🟢 Every wrong old claim is gone. That includes "continuous latent fails", "isolated patterns", "we have not run the released code", and the diversity-term and fixed-code material in the main text. The retraction (l. 161) is one sentence and points to App. C, which is exactly right.
- 🟢 The tone towards the GINN authors passes my check. The positive result comes first (l. 155). The collapse is reported factually (l. 157), including "we cannot exclude that the stored run, on other hardware, avoided the spike". The closing advice is constructive (l. 161). A grep finds no "hidden", "wrong", "misleading" or "broken".
- 🟢 The Zou section is fair. It reads "the paper's description alone was not sufficient for us; the released code is" (l. 124). The difference table has a Result row, and the inconvenient 1.12-vs-1.14 point is stated openly.
- 🟢 Seed counts are given for GS claims, and the Limitations list (l. 255) is complete.
- 🔴 The length is 14 pp. of main text (13 of text plus 1 of references) and 3 pp. of appendix. That is within the ceiling but 2 pp. over the 12-page target. The cuts are listed in P1-1.
- 🟡 A few sentences overclaim slightly (P1-3 to P1-5), and the Part 1 GS result has no figure. The new figure fixes that (P1-2).

---

## P1: must change before submission

### P1-1. Cut about 1.8 pages to reach 12 pages (13 is acceptable if floats refuse)
These are listed in order of value lost per space saved, cheapest first. Together they save about 1.9 pp. Adding the new GS figure (P1-2) costs back about 0.2 pp.

| # | Where | Change | Saves |
|---|---|---|---|
| a | l. 75-80, Fig. 1 `bratu_big_hist` | Move to the appendix (next to the λ figure). The text in l. 73 already carries 19/400, the interval and the median error. Change "(Fig. 1)" to "(Fig. X in App. D)". | ~0.35 |
| b | l. 183-188, Fig. 4 `bratu_seeds` | Move to the appendix. Table 3 carries the σ sweep; the "loss is not accuracy" paragraph (l. 192) gives its numbers in the text and can say "(App. D, Fig. Y)". | ~0.45 |
| c | l. 94, last sentence (smoke run at 1000 iterations) | Delete. It is optional supporting evidence (Z11) and invites questions. | ~0.07 |
| d | l. 124, init-basin proxy | Keep the 30-fold shrink. Shorten the Newton proxy to one sentence: "Newton's method started from the raw initial fields of the released script reaches five references, from the same fields times the boundary factor only references 1 and 5 (91/9), and from these scaled by 16 six references." Move the full counts to App. B or drop them. Delete "Our predictions, made before running it: …" from the main text (see P1-6). | ~0.15 |
| e | l. 85-90, Fig. 2 `pde2d_branches` | Reduce the width from 0.75 to 0.6 `\textwidth`. Delete the "found" counts from the caption, because Fig. 3 now shows all counts. If the counts are drawn inside the image, regenerate it without them, or keep them and drop the caption sentence only. | ~0.1 |
| f | l. 196, λ paragraph | Reduce to one sentence: "A λ sweep (one ensemble per λ ∈ {0.5,…,3.4}) recovered both branches up to λ = 3.4 (App. D); it is confounded with the initialization scale because λ is an input." | ~0.08 |
| g | l. 230, last part | Delete the translation-share/participation-ratio sentence and the exposure-law sentence ("A scaling we had hypothesized …"). Neither is needed for the story; the exposure law was our own hypothesis. Keep the last two sentences (no per-nz tuning; the paper does not state nz). Optionally keep "the variation with z is mostly not translation (3% and 10% for nz = 2, 3)" as half a sentence. | ~0.12 |
| h | l. 247 | Cut the parenthetical list of four correlations to "(0.27-0.36 in the three gap runs vs 0.37-0.73 in four continuous runs)". Shorten the wide-vs-narrow extrapolation comparison to one clause with one number pair per case. | ~0.12 |
| i | l. 258 Conclusion | Shorten to about 6 lines: one sentence per problem. It currently repeats the intro bullets almost word for word. | ~0.12 |
| j | l. 69 Section 3 | Merge the reference-pattern sentence into the time-stepping sentence and drop "(0 for a uniform field)". Minor tightening. | ~0.05 |
| k | l. 39 | Delete the parenthetical on uncertainty ensembles, or shorten it to one clause. | ~0.03 |
| l | l. 157 | Shorten the mechanism to one sentence: "A possible mechanism (hypothesis, consistent with about 6 of 10 seeds): the gradient reward saturates at its clip and a large step moves the model to the flat state." | ~0.05 |

Do **not** cut Table 1 (paper/code/ours for Zou) or Table 2 (GS settings). Those two tables are what a reader from either group will look for first.

### P1-2. Use the new figure `gs_paper_schedule_zsweep_u.png`: yes, in Section 4.3
- 🟢 It is the visual evidence for the central Part 1 GS claim: the paper schedule reproduces the morphing family. At the moment l. 155 points readers to the top row of Fig. 6, which shows a *different* model (trained on U[-2,2]). Replace that pointer.
- 🔴 It is not printable as it is. Twelve panels in one row at `\textwidth` gives panels of about 0.9 cm and z labels of about 3 pt. Regenerate it as 2 × 6 or 1 × 8 panels, with titles of at least 7 pt at print size, and say in the figure or caption that the field is u. Its height at `\textwidth` will be about 0.2 page.
- Suggested caption: "Notebook A with the paper's schedule (lr 10⁻³, 20,000 iterations, seed 0): u at latent values z ∈ [-3, 3]. The residual is between 4.3×10⁻⁶ and 2.1×10⁻⁵ at all 121 tested z."
- Optional: once this figure exists, the "continuous" u-row of Fig. 6 (`gs_zsweep_gap.png`) is partly redundant. If space is tight, keep only the gap-2 row (saves about 0.1 p). Keeping both rows is also fine, since the contrast is instructive.

### P1-3. Precision on the 2D initialization argument (l. 124)
"Our first runs had almost the script's effective initialization (1.12 vs 1.14) and still found 2 references". Add "(60 networks, 6000 iterations)". EVIDENCE D2 says that no run of ours matched both the script's init and its training length. Without the qualifier, a careful reader at Zou's group would object, rightly.

### P1-4. Soften two generalizing sentences in Part 2
- l. 247, last sentence: "In all cases validity is set by where latent codes are sampled, not by the smoothness of the network." This rests on 1-3 seeds plus a hypothesis-level summary (T6/T8). Change it to: "In these runs, validity appears to be set by where latent codes are sampled rather than by the smoothness of the network."
- l. 250: "So the generator represents a continuous family of slowly evolving near-solutions …". Prefix it with "In this run," because it is one model (R1, R2).

### P1-5. Quotation and comparison with the GINN paper
- l. 149, Table 2: ``rewards non-zero gradients'' is printed as a quotation. The old draft used this as a paraphrase. Check it word for word against App. B.1 of arXiv 2402.14009. If it is not verbatim, remove the quotation marks. A GINN author will check quotes of their own paper.
- l. 155: "This is the continuously morphing family described in [2]." Add "qualitatively". Also check whether App. B.1 reports a residual value; if it reports none, say "the paper reports no residual values to compare with". This avoids implying a numerical match that we did not make.
- l. 127, footnote: the repository path and commit come from our `ginn_exact/` files. Before submission, the student should open the URL once and check that the folder `notebooks/PINN/gray_scott` exists at `25a56faf`.

### P1-6. The ablation placeholder and its predictions (l. 124)
- 🟡 Correction to my own requirements: EVIDENCE §4 gives about 4.5 h for the three variants (88 min per 100 networks), not 0.5-1 h each. That is still a single overnight run, so I still recommend running it.
- If it is run: replace the placeholder with the three results (one sentence plus one row in Table 1 or the counts in Fig. 3). Keep the predictions as one short clause ("as predicted / contrary to our prediction"), and keep the full pre-registration in `FOLLOWUP.md`.
- If it is not run: replace the placeholder with "An ablation separating these factors was not run; the hypothesis remains untested". Delete the predictions sentence, because predictions without a result only raise questions. Then make the follow-up edits listed in WRITER_NOTES (abstract wording is fine; Limitations (ii); Conclusion "the ablation is pending"; Table 5 row).
- Either way, **no bold placeholder may remain in the submitted PDF.**

---

## P2: should change (small, no length cost)

- l. 32, abstract: after "finds nine", add "(one run)". After "8 collapses", also cover the next sentence with the same qualifier, e.g. "In our runs, … ; the generator is valid only near the sampled codes …", so that it does not read as a general law.
- l. 47, intro bullet: add "(one seed)" after "with the paper's schedule".
- l. 127: "The GINN repository contains no trained Gray–Scott weights." Rephrase as the reason for what we did: "Since the repository provides code but no trained Gray–Scott weights, we ran its two notebooks …". The content is the same, but it no longer sounds like a complaint.
- l. 199 and Table 4: the nz = 0 row uses our own code and configuration, while the caption says "Notebook A …". The footnote ($^*$) handles it, but also add "different code" in the footnote, so that nobody compares residuals across rows too literally.
- l. 230: "again the loss preferring the near-uniform state". Write "again with a lower residual than any patterned run". "Preferring" implies a statement about the total loss including the reward, which we did not show for nz = 8.
- Fig. 6 (`gs_zsweep_gap.png`): it is readable. Panel labels are fine at 0.62 width. If you shrink it, do not go below 0.55.

---

## Check against my definition of done

| # | Criterion | Status |
|---|---|---|
| 1 | Compiles, no undefined refs, backup exists | 🟢 (per WRITER_NOTES; backup present) |
| 2 | No contradiction with EVIDENCE.md; no "GINN latent fails", no "Zou code not run" | 🟢 apart from the precision issues P1-3 to P1-5 |
| 3 | n (seeds/nets) given for every GS and 2D number | 🟢 mostly; P2 adds two missing ones |
| 4 | Only placeholders: supervisor name, (optionally) ablation | 🟡 also `[TODO: commit hash]` (App. A, l. 268). This is acceptable as a student item, but it must be filled before submission |
| 5 | ≤ 12-14 pp. main + ≤ 3 appendix; ≤ 7 figures; no obsolete figure | 🟡 14 + 3 (ceiling, not target); 6 main figures; no obsolete figure referenced |
| 6 | Appendix: script + seed + hardware per experiment | 🟢 Table 5 is good |
| 7 | Tone check | 🟢 |
| 8 | WRITER_NOTES lists cuts, moves and open decisions | 🟢 |

## Logistics: still open (student, personally)

1. Supervisor line (l. 26): ask the PhD student whether to list the PhD student, Prof. Brandstetter or both.
2. Email (l. 27): personal or JKU student address? Ask.
3. Affiliation: add "Institute for Machine Learning" if the supervisor agrees. Add the submission date to the institute block.
4. Declaration and/or AI-use statement: **check with the supervisor**. I do not know the rule for practical works.
5. Page limit: confirm whether one exists. The draft is planned for 12-13 pp.
6. Commit and push `experiments/ginn_exact/`, `zou_exact/`, `overnight/`, `gs_gallery.py`, `pde2d_newton.py`, `make_rewrite_figures.py` and the result JSONs. Make sure the repository is accessible, then fill in the commit hash (l. 268).
7. Check the licences of the copied third-party notebook and script before pushing them. If redistribution is not allowed, keep only our wrappers plus the URL and commit.
8. Tell the PhD student about the Notebook A learning-rate finding before submitting.
9. Decide on the ablation (P1-6).
10. Rewrite the abstract, introduction and conclusion in your own words without changing any number. Submit the PDF compiled from `main-2.tex`, and do not run `ol.py pull` without a backup.

## What I will look for in the next round
- 12 pp. of main text (13 accepted), with the regenerated GS figure in 4.3.
- No bold placeholders apart from those the student fills in at the end.
- P1-3, P1-4 and P1-5 fixed verbatim.
