# Supervisor requirements for the 2026-12-12 rewrite

Written from the supervisor's side (JKU Institute for Machine Learning, Brandstetter group; direct supervisor a PhD student; the group co-authored GINN, Berzins et al. 2024). Inputs read: `BRIEF.md`, `.supervisor-remarks.md`, `tasks.md`, `to-do.md`, `main-2.tex` (current, 15 pages), `CLAUDE.md`.

My standing position: **this is a bachelor's practical work and it should be finished.** The new evidence is good. It turns the Gray-Scott section from "the method does not work" into "the method works with the paper's schedule; here is where it stops working". That is a better and shorter story. Do not use the rewrite to add more experiments. One exception is the hard-BC ablation (see 3.3), which is cheap and closes an open question.

---

## 1. Scope verdict

### 1.1 What the report is about (one sentence, put it in the intro)
> We reproduce two published ways of finding multiple PINN solutions: random-initialization ensembles (Zou et al.) and a latent-variable generator (GINN, App. B.1). We check every output against reference solutions, identify which training settings the reproductions depend on, and then test how far the latent generator can be pushed in latent dimension and what its outputs actually are.

Part 1 is the comparison with published results. Part 2 is the open experiments, centred on the **latent dimension**. Everything else is supporting material or goes to the appendix.

### 1.2 Must contain
- A research question that covers both parts. Suggested wording: *How reliably do ensembles and latent generators recover the solutions of PDEs with several solutions, which settings does this depend on, and how does the latent dimension limit a generator?*
- Short background: PINNs, why one PINN gives one solution, Bratu, the 2D problem, and **stationary** Gray-Scott with the GINN generator (latent z, gradient reward). Keep the existing text, but shorten it.
- Evaluation measures defined once, in one place: relative L2 error with the 5% success rule; GS residual, contrast, diversity (and the warning that it is not translation-invariant); valid radius r_b; and the time-stepping check.
- Part 1:
  - Bratu as it stands.
  - 2D: our ensembles find 2/10; the released code run verbatim finds 9/10; the paper/code/ours difference table; the hard-BC hypothesis, with the ablation result or a clearly marked pending statement.
  - GS: the notebook run verbatim works with the paper schedule and collapses with its own lr; one settings table (paper / notebook A / notebook B / ours).
- Part 2:
  - Bratu sigma sweep plus the longer-training check (compressed).
  - GS latent dimension (nz = 0, 1, 2, 3, 8).
  - Validity follows the sampled latent set (gap experiments).
  - What the generator outputs are (near-solutions; time-stepping gives 37 distinct steady states).
- A limitations paragraph that states the seed counts.
- Code availability and a reproducibility appendix.

### 1.3 Must be cut or moved (these no longer serve the story or are now wrong)

| Current content | Verdict | Reason |
|---|---|---|
| Abstract and conclusion sentences "resampled codes collapse unless a diversity term…", "the latent variable represents a few isolated patterns rather than a continuous family" | **Cut, rewrite** | Wrong for GINN's method: the notebook with the paper schedule gives a continuous family at residual ~1e-5. |
| Table `tab:gs` (diversity-term runs, nz 1/3/8, 3000 its) and Fig. `gs_latentdim` | **Cut** (or at most one appendix line) | These come from the repo's own configuration with a diversity term. The new latent-dimension result replaces them. |
| "Why do patterns disappear?" paragraph and Table `tab:gsfail` | **Appendix, condensed to about 1/3 page**, titled "Our initial configuration" | Still true, but only for nz 3, sigma 2, w0 3 and a u-only gradient term. It must not read as a property of GINN. Keep the corrected saddle-node near-solution fact in one sentence. |
| "Fixed latent codes" paragraph and Table `tab:gsfixed` | **Appendix, one short paragraph** | Notebook B (10 fixed codes) reproduces its logged loss: keep that one sentence in Part 1. The generalization numbers at new codes are a side result. |
| Interpolation figure and paragraph, plus the Newton/Jacobian spectrum test | **Cut the Jacobian test entirely** (inconclusive). **Cut the interpolation** or keep one appendix sentence | The gap experiments make the same point (validity follows sampling) more cleanly. |
| "We have not run the released code…" (Sec. 2D, Limitations ii, Conclusion) | **Cut** | Now false. |
| "Hidden settings" (agreed working title) | **Do not use** | It reads as accusatory to the authors. Use "training settings" or "undocumented settings". |
| Bratu lambda sweep | **Keep at most 3 sentences** in Part 2; figure to the appendix | It is confounded with init scale (the text already says so) and is not central. |
| Bratu "residual vs error / normalization" paragraph | **Keep, shorten to about 5 lines** | The supervisor explicitly asked for "loss is not accuracy". The normalization point must stay correct: equal absolute errors. |

### 1.4 Target length and outline (LNCS)

**Target: 12 pages of main text including references, plus an appendix of at most 3 pages. Hard ceiling 14 + appendix.** The current 15 pages are too long for what remains true. I do not know of an official page limit for JKU practical-work reports; the student should confirm it with the PhD student.

| # | Section | Pages | Content |
|---|---|---|---|
| – | Title, abstract (150-200 words, currently ~300), keywords | 0.5 | |
| 1 | Introduction: question, two parts, 3-4 contribution bullets | 1.0 | |
| 2 | Background: PINNs and multiplicity, ensembles, Bratu, 2D problem, stationary GS and the GINN generator | 1.5 | |
| 3 | Setup and evaluation measures (all metrics defined here) | 0.75 | |
| 4 | Part 1: comparison with published results | 3.75 | |
| 4.1 | Bratu upper-branch fraction (table + histogram) | 0.75 | |
| 4.2 | 2D: references, our ensembles 2/10, released code 9/10, difference table, hard-BC hypothesis or ablation | 1.75 | |
| 4.3 | Gray-Scott: notebook verbatim, notebook lr vs paper schedule, settings table, one sample figure | 1.25 | |
| 5 | Part 2: open experiments | 3.5 | |
| 5.1 | Bratu init scale + training length (table, short; lambda in 3 sentences) | 1.0 | |
| 5.2 | GS latent dimension nz 0/1/2/3/8 (table with r_b, contrast, seeds; one figure) | 1.0 | |
| 5.3 | GS validity follows the sampled latent set (gap vs bridged gap) | 0.75 | |
| 5.4 | GS: what the generator outputs (time-stepping to 37 steady states; tolerance-dependent connectivity, labelled hypothesis) | 0.75 | |
| 6 | Limitations | 0.4 | |
| 7 | Conclusion (+2-3 sentence outlook) | 0.4 | |
| – | References | 0.7 | |
| A | Reproducibility: scripts, commands, seeds, commit hash, hardware, software, wall-clock | 1.0 | |
| B | Hyperparameter table (updated) | 0.5 | |
| C | Our initial GS configuration and fixed codes (condensed) | 0.75 | |
| D | Optional: lambda figure | 0.5 | |

Use at most 7 figures in the main text. Every GS figure must show the residual next to contrast/diversity, because contrast without residual is meaningless (`CLAUDE.md`, Exp 3-4).

---

## 2. What a GINN author will check, and will object to

The group co-authored GINN. Whoever reads this will know App. B.1 and the notebooks. Write as if one of the authors grades it.

### 2.1 Notebook vs paper: required wording
- **Name both notebooks precisely** by filename, and say where they were obtained (paper-linked repository, access date, commit if known):
  - Notebook A, `gray_scott_PINN_withoutAD.ipynb`: z resampled every iteration, nz = 1, SIREN w0 = 4, lr 1e-2, 2000 iterations.
  - Notebook B, `gray_scott_PINN.ipynb`: 10 fixed codes, lr 1e-2, 1000 iterations.

  The current text says "the public notebook" and mixes the two. That must be fixed.
- **One settings table**: paper App. B.1 / Notebook A / Notebook B / our runs. Rows: lr, iterations, nz, latent sampling, w0, gradient term, grid, D, F, k. State plainly what the paper does not give (latent dimension).
- **Lead with the positive result.** "Run unchanged with the schedule stated in the paper (lr 1e-3, 20,000 iterations), Notebook A produces a smooth family of patterns with residual 4e-6 to 2e-5 for all z in [-3, 3]." That is a successful reproduction of the paper's claim, so say so.
- Then, factually: "With the learning rate and iteration count set in the notebook itself (lr 1e-2, 2000 iterations), the same code collapsed to the uniform state in 10/10 seeds, after a loss spike once the clipped gradient reward saturates." **Do not** write "the authors' code fails", "the notebook is broken", "hidden" or "misleading". Present it as: *the paper's schedule is the one that works; the notebook's defaults appear to be a quicker exploratory setting.* We do not know why the notebook has those values, so do not speculate about intent.
- State that "verbatim" means no code changes except the two schedule numbers (and n for Notebook A if the device needed it). Give torch version, GPU, dtype and seeds, because authors will ask whether a nondeterministic GPU run explains the difference.
- State that our residual is computed with the notebook's own formula (ratio 1.000000). This pre-empts "you measured something else".
- **Retract explicitly but briefly**: earlier failures came from our repo configuration (nz 3, sigma 2, w0 3, u-only gradient term, /32 scaling). One sentence in Part 1 plus Appendix C. No long story of what went wrong.

### 2.2 Claims about GINN that are fair with 1-3 seeds
Allowed (with the seed count written next to each claim):
- 🟢 "Notebook A with the paper's schedule works (n = … seeds)". "Collapses with the notebook's lr (10/10 seeds)" is the strongest claim we have and may be stated firmly.
- 🟡 Latent dimension: "In our runs, nz = 1 and 2 worked (seed 0), nz = 3 was at the edge (seed 0: straight stripes, contrast 0.05; seed 1: collapse), nz = 8 collapsed." Write "in our runs" or "with otherwise notebook settings". **Do not** write "GINN cannot use more than 2 latent dimensions": no loss reweighting or w0/lr tuning was tried per nz. The paper does not state its nz, so we are not contradicting it.
- 🟡 "The r_b^2 ∝ nz scaling is not supported" is fine as a negative result about our own hypothesis. Do not attribute that hypothesis to the paper.
- 🟡 Gap experiments: "validity follows the sampled latent set within a short length (between 0.25 and 1 in z)". There are 3 seeds for the wide gap and 1 for the small gap. Fine as stated.
- 🟡 Time-stepping (37 distinct steady states from 41 fields): this is the most interesting result and the one most likely to be challenged. It is allowed as an **observation**: "the generated fields have residual ~1e-6 but are not steady states of the time-dependent system; time-stepping them for 20k steps leads to 37 different steady states". The "connected at 1e-5, isolated at 1e-8" picture is an **interpretation**: label it "we hypothesize" and keep it in one paragraph. Expect these author objections and answer them in the text:
  1. GINN never claimed steady states at 1e-8. The paper's "infinite / continuously morphing" claim is about the trained generator at its own tolerance, and our data **support** that claim at that tolerance. Say so explicitly.
  2. Explicit Euler time-stepping can drift along slow manifolds, so give dt, the number of steps and the steady-state criterion. One time-stepping protocol, one seed.
  3. Many coexisting Turing-type steady states are expected for this regime. Do not present "very numerous solutions" as surprising unless it is cited; avoid uncited literature claims.
- 🔴 Not allowed: any sentence implying GINN's Gray-Scott result is not reproducible, that the method "collapses", or that the continuous latent "fails". The diversity metric is not translation-invariant: say so wherever diversity numbers appear.

### 2.3 Tone
- Factual, passive about the authors, active about our own runs: "We obtained…", "With setting X, the run…".
- No adjectives about the authors' work ("hidden", "insufficient" for GINN, "wrong").
- Offer the finding constructively in one closing sentence of 4.3: "Readers reproducing App. B.1 should use the paper's schedule rather than the notebook defaults."
- Practical suggestion for the student: tell the PhD student about the Notebook A lr finding before submission. The authors are in the group and would rather hear it first than read it in a report.

---

## 3. Zou et al.: fair reproducibility claims

### 3.1 Allowed (state seeds and n)
- 🟢 "Their released script (`2d_pde/main_2d_case6_high.py`), run unchanged except n = 500 → 100, recovers 9 of our 10 reference solutions without post-processing (98/100 networks within 5%; per-reference counts 4/6/1/5/68/5/1/7/1/0). The missing reference 10 is a symmetry image of references 3, 7 and 9, so every symmetry orbit is represented." One run of 100 networks: say "one run".
- 🟢 "A 2000-start Newton search finds exactly the same 10 solutions, so at this discretization the reference set is complete." Phrase it as "the search found no further solutions", not as a proof. The paper's remark that earlier work reported two more patterns stays, with that caveat.
- 🟡 "Implemented from the paper's description (truncated normal std 3; boundary treatment, collocation and lr schedule not stated), our ensembles of 500 networks × 30k iterations find only references 1 and 5." Wording: **"the paper's description alone was not sufficient for us to reproduce the result; the released code is."** Do not write "the paper is wrong" or "the paper misreports the initialization". Keep it as the difference table: paper states std 3; code uses std 5 with an absolute ±2 cut, actual std ~1.14.
- 🟡 Note the finding that is awkward for us, because a reader will spot it: our own first runs had nearly the same effective init (1.12) and still found 2/10, so **init scale alone is not the explanation**. That is exactly why the hard-BC hypothesis follows.

### 3.2 Hard-BC hypothesis
- Present it as "**leading hypothesis, supported by a CPU pre-check, not yet confirmed by training**": the factor x(1-x)y(1-y) ≤ 1/16 shrinks initial fields ~30× (RMS 6.2 → 0.20). Newton from the shrunken fields reaches only refs 1 and 5 (91/9); from 16×-scaled fields it reaches refs 1, 4, 5, 6, 8, 10.
- The remaining differences (hard BC, resampled points, LR decay) must be listed, so it is clear the hypothesis has not been isolated.
- Use a placeholder in the text that is impossible to miss, e.g. `\textbf{[ABLATION PENDING: hardbc / hardbc16 / resample, 100 nets each]}`. It must not survive into the submitted PDF. Either the result goes in, or it is replaced by one sentence: "An ablation separating these factors was not run; the hypothesis remains untested."

### 3.3 Recommendation on the ablation (decision for the student)
**Recommend running it.** Estimated cost: 3 × 100 networks × 30k iterations on the GPU. Scaling from 2.2 h for 500 networks, that is roughly 0.5-1 h each, so one evening run with no new code. Benefit: it turns the only open causal claim in Part 1 into a result. If the ablation is not run, the report is still submittable with the "untested" sentence. Do not let it block submission for more than a week.

### 3.4 Not allowed
- "Zou et al.'s method requires X" (we tested one script and one seed).
- Comparing our raw-network error to their FEM-refined solutions as if they were the same thing (already in Limitations; keep it).

---

## 4. Logistics checklist for submission

| Item | Status now | Required action |
|---|---|---|
| Title | Framework-neutral but outdated ("…Ensembles and Latent Variables") | New title that reflects reproduction + latent dimension. Suggestion: *"Multiple Solutions with Physics-Informed Neural Networks: Reproducing Ensembles and Latent Generators, and the Role of the Latent Dimension."* Avoid "hidden". |
| Author block | Name, student ID K12334732 present | Keep. Add the study programme only if the student confirms it; do not guess. |
| Affiliation | "Bachelor's practical work, Johannes Kepler University Linz" | Add "Institute for Machine Learning" if the supervisor agrees. |
| Supervisor line | `[TODO: supervisor name]` | **Student asks the PhD student** whether to list the PhD student, Prof. Brandstetter, or both, and in which form (e.g. "Supervisor: … ; Advisor: …"). |
| Email | Personal address (`hello@navrjn.com`) | Ask the supervisor whether the JKU student address is expected. |
| Date | Missing | Add the submission date (e.g. `\date` is ignored in LNCS; put it in the institute block). |
| Declaration / statutory statement | None | **Check with the supervisor** whether a JKU practical work needs a signed declaration (Eidesstattliche Erklärung) and/or a statement on AI tool use. I do not know the rule for practical works; do not invent one. Because of the earlier hallucinated-citation episode, I would expect an honest one-line acknowledgement of AI assistance to be welcome. Ask. |
| Code availability | Footnote `github.com/navrjn/PINN-thesis` | (a) Confirm the repo is public or that the supervisor has access. (b) **Commit and push the untracked experiment folders** the report relies on (`experiments/ginn_exact/`, `experiments/zou_exact/`, `experiments/overnight/`, `gs_gallery.py`, `pde2d_newton.py`, the result JSONs). Right now the code behind the new results is not in git. (c) Cite a commit hash or tag in Appendix A. (d) Third-party notebook/script copies: check their licence before redistributing them. Otherwise reference them by URL and commit and keep only our wrappers. |
| Reproducibility appendix | Hyperparameter table only, partly outdated | Per experiment: script, exact command, seeds, n, hardware, torch version, wall-clock, result file. Include the GS settings table (paper / notebook A / B / ours). |
| Figures | Some obsolete (`gs_latentdim`, `gs_interpolation`) | Replace them with the nz figure (radial/z-sweep), gap-barrier figure and time-stepping figure. Requirements: readable at LNCS width (font ≥ 7 pt when printed), colour bars, units, consistent nz/sigma notation, PDF or ≥ 300 dpi PNG. Every figure is referenced in the text and states its seed(s) in the caption. |
| References | Verified 2026-11-23 | Any **new** citation (GINN notebook URL, Zou repo URL, any pattern-formation reference) must be checked against the source; prefer footnote URLs with access dates for code. Add no reference that has not been opened and read; this was the supervisor's "complete no-go". |
| Page limit | 15 pages now | Target 12 + appendix ≤ 3; confirm whether a limit exists. |
| Format | `main-2.tex` → `main-2.pdf` | Submit a PDF compiled from `main-2.tex` (not `main.tex`). Do not run `ol.py pull` without backing up `main-2.tex` and `refs.bib`. Check that there are no "??" references or overfull boxes in the margin. |
| Language | Draft partly agent-written | The student rewrites it in their own words: abstract, intro, conclusion at minimum. Numbers stay unchanged. |

### Decision list: what the student must do personally
1. Confirm the supervisor line (PhD student and/or professor) and the email address to use.
2. Ask whether a declaration and/or AI-use statement is required, and whether there is a page limit or a template other than LNCS.
3. Decide whether to run the hard-BC ablation (recommended; one evening) or write "untested".
4. Tell the PhD student about the Notebook A learning-rate finding before submitting (courtesy to the co-authors).
5. Commit and push the experiment code, make the repo accessible, and write the commit hash into Appendix A.
6. Rewrite the text in their own voice and read the PDF once end to end.
7. Check every number in the final text against `EVIDENCE.md`.
8. Upload to Overleaf (if used) and submit the PDF.

---

## 5. Priorities and definition of done

### Must-have
- Gray-Scott section rewritten: the reproduction succeeds with the paper schedule; the collapse with the notebook lr is stated factually; old "continuous latent fails" claims are removed from the abstract, body and conclusion.
- 2D section updated: the released code reproduces 9/10, the "not run" statements are removed, and the hard-BC hypothesis is clearly labelled (ablation result or "untested").
- Part 2 GS: latent dimension (nz 0/1/2/3/8 with seeds), gap/validity, time-stepping observation, with the interpretation marked as hypothesis.
- Seed count next to every GS claim, plus a Limitations paragraph.
- Both notebooks named exactly; a paper/notebook/ours settings table.
- Repo-configuration failures moved to the appendix and labelled as ours.
- Abstract ≤ 200 words and consistent with the conclusion.
- Compiles cleanly; ≤ 14 pages + appendix.

### Nice-to-have
- Hard-BC ablation result instead of a pending statement.
- A single overview figure for GS (samples along z for nz = 1/2/3/8 with residual annotated).
- nz = 0 baseline in the latent-dimension table (one row; already measured).
- w0 = 3 vs 4 row in the settings or nz table (already measured).

### Cut (do not spend time on)
- Jacobian/Newton refinement of GS patterns.
- The diversity-term runs table.
- Any new experiment other than the hard-BC ablation.
- Statistical testing beyond what exists (Wilson intervals, the one Mann-Whitney).
- Polishing the Bratu lambda sweep.

### Definition of done for this rewrite (the draft I will review)
1. `main-2.tex` compiles (pdflatex/bibtex/pdflatex ×2) with no undefined references or citations. A backup `main-2.bak-20261212.tex` exists.
2. No sentence in the abstract, Part 1, Part 2 or the conclusion contradicts `EVIDENCE.md`. In particular, none says or implies that GINN's continuous latent fails, or that we did not run Zou's code.
3. Every GS and 2D number gives its n (seeds/nets) in the text, a table or the caption.
4. The only remaining placeholders are the supervisor name and (optionally) the ablation result, both in bold and listed in `WRITER_NOTES.md`.
5. Length ≤ 12-14 pages main text + ≤ 3 pages appendix; ≤ 7 main-text figures; no obsolete figure is referenced.
6. The appendix gives script + seed + hardware for every reported experiment, and a commit-hash placeholder for the student.
7. The tone check passes: no "hidden", "fails" applied to the authors' method, "wrong", or "misleading" about either paper.
8. `WRITER_NOTES.md` lists what was cut, what moved to the appendix, and the student's open decisions (the list in section 4).
