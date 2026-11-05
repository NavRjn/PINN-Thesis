# Review of `main-2.tex` (8 pages, compiled to `main-2.pdf`)

## a) Does it read as human-written?

**No, not yet.** It reads like a careful, hedged, tightly structured AI draft. Specific tells:

- **Uniform voice and rhythm.** Every paragraph is a dense, neutral block with the same shape: claim → number → caveat. There are no opinions, no "I", no surprise.
- **Formulaic phrases.** "We make no claim about why.", "This is *not* a comparison to…", "describe members of one run, not run-to-run variability", "\textbf{Important:}", bold run-in headings like *Branch recovery depends strongly on σ.* Humans repeat themselves less symmetrically.
- **Over-complete hedging and enumeration.** Intro (i)–(iv), Limitations (i)–(vi), always listing every caveat. Real students hedge unevenly.
- **Nothing personal.** No motivation, no "what I tried first", no reaction to a result, no statement of what you learned, which is exactly the part that a supervisor can only get from you.
- **Suspiciously clean prose and numbers**, with no small imperfections or choices explained ("why 50 members? why σ ∈ {0.5,1,2,3}?").

**What to do:** see section e) (rewrite in your own words, add your own parts). Do not "humanise" with synonym swaps; that makes it worse. Rewrite from your understanding.

## b) Does it answer your supervisor's requirements?

Checked against `.supervisor-remarks.md` and `tasks.md`.

| Requirement | Status |
|---|---|
| No CLI / API / lines of code | ✅ gone |
| Clear research question | ✅ stated in intro |
| Short PINN background + PDE + why multiple solutions + why standard PINN can't handle it | ✅ Sect. 2 (could use one figure of the two Bratu branches) |
| No fabricated citations; check each on Google Scholar | ⚠️ the 8 entries look right, but **`gray1984`, `pearson1993` were added from memory** and `zou2025multiple` authors are unchecked. You must verify all 8 yourself |
| Similar loss ≠ similar accuracy | ✅ shown with numbers (24× error gap at equal residual) |
| Statistical claim: name the test | ✅ Fisher/Mann–Whitney/Spearman. Note I re-checked three Fisher p-values and they match |
| Validate against references; report branch recovery and failures | ✅ Bratu (analytic), 2D (FD/Newton) |
| Gray–Scott stationary vs temporal reconciled | ✅ |
| t-SNE: what is embedded | ✅ |
| Conclusions match the evidence | ✅ |
| **Final steer: Part 1 = compare with published results** | ❌ **Not done.** Section 3.1 explicitly says it is *not* a comparison to published numbers. You need at least a table "paper reports X / we get Y" (e.g. which solutions and values Zou et al. report for Bratu and for the 2D problem) |
| **Final steer: Part 2 = different latent-vector dimensions** | ❌ **Not done.** Part 2 varies initialisation scale σ instead; n_z for Gray–Scott is a TODO |
| "Don't overcomplicate", "get it done" | ✅ the report is lean |

The two ❌ are the biggest risk: the latest supervisor mail steers the structure and the draft does not follow it yet.

## c) Is it a good standalone practical-work report?

**Mostly yes for Bratu, weak elsewhere.**

Strengths: honest, reproducible (scripts exist), a real research question, numbers that I spot-checked against `experiments/results/*.json`.

Weaknesses:
1. **Standalone context is thin.** A reader who has not seen the papers needs: what the ensemble method of Zou et al. is exactly, what *you* implemented versus reused (the code base; the supervisor said not to describe CLI, but one sentence "implemented in PyTorch, based on …" is fine), and the task you were given.
2. **Only 1 of 3 problems is solid.** 2D result is a negative result (1/4 branches) with no explanation; Gray–Scott is visual only with two TODO source marks.
3. **Single run per setting**, so there are no error bars across seeds; 5000 Adam iterations are not converged for σ ≥ 2 (admitted).
4. **Hyperparameter appendix and the 1000-member figure** are not tied to a verified config.
5. **Layout:** last line of the appendix overflows the page margin (code paths), a few large whitespace gaps (pages 3–5), figure labelled "earlier run".
6. **No discussion section.** There are results and a conclusion, but nothing interpreting *why* (why larger σ finds the upper branch and also fails more; why the 2D ensemble finds only one branch).

## d) What could make it stronger / more ambitious (cheap first)

1. **Part 1 comparison table with the published paper** (needed anyway). Highest value per hour.
2. **Latent dimension n_z experiment** (Gray–Scott 3 vs 8, or a latent-conditioned Bratu): the supervisor's explicit Part 2.
3. **Multiple seeds per σ** (e.g. 5 ensemble runs) → confidence intervals on branch-recovery rate instead of single-run tests. CPU time ~3 min per ensemble.
4. **Longer training / L-BFGS refinement** for σ=2,3 to show whether the "failures" are really non-converged members (turns a limitation into a finding).
5. **Sweep λ** (e.g. 0.5, 1, 2, 3, near λ_c = 3.51) to see how recovery of the upper branch degrades towards the turning point. Ties directly to the bifurcation story.
6. **2D:** try other σ / more iterations / different ansatz scale to find the 3 missing branches, or show the FD branches' basin sizes. Even a clear negative with one tested hypothesis beats an unexplained one.
7. **One diagram** of the two Bratu solution branches versus λ (bifurcation curve) with your ensemble members overlaid. It makes the whole report instantly understandable.
8. Gray–Scott: check that generated patterns satisfy the steady-state equations against a numerical solver. If you have no time, leave it as a clearly marked qualitative section.

Don't do all of these. The supervisor said not to overcomplicate: items 1, 2 and 3 (and maybe 7) are enough.

## e) Polish checklist and "make it yours" strategy

### Must do before sending
- [ ] Verify **every** reference on Google Scholar (title, authors, venue, year, pages/arXiv id). Fix `gray1984`, `pearson1993`, `zou2025multiple` authors first.
- [ ] Fill or delete all `[TODO author]` marks (Gray–Scott source, figure source, hardware).
- [ ] Add the Part 1 table (paper vs yours) and the Part 2 latent-dimension result, or tell the supervisor in the mail why not.
- [ ] Re-check the appendix against the configs that actually produced each figure (decide whether the old RTX 4050 / 4×64 values from `main.tex` belong to the 1000-member and Gray–Scott runs).
- [ ] Confirm the 1000-member Bratu figure's config and remove the word "earlier" or re-run it.
- [ ] Re-run `experiments/*.py` once yourself from a clean checkout; the numbers in Table 1 must reproduce.
- [ ] Fix layout: the overflowing code-path line in the appendix, whitespace gaps, figure sizes; all figures referenced in the text; consistent notation ($\lambda$, $\sigma$, $n_z$).
- [ ] Compile on Overleaf too (this PDF was built locally; `ol.py build` compiles the wrong file). Push `main-2.tex` as `main.tex` on Overleaf only after backing up.
- [ ] Proofread the PDF, not the source. Check figure captions are readable at print size.

### Making it genuinely yours (do this in order)
1. **Read the Zou et al. paper and the GINN paper again** and write, from memory with no source open, 5 sentences on each method. Use *those* sentences for Section 2.2. Then check them against the paper.
2. **Rewrite every section in your own words, in your own voice**, starting from the figures and tables: for each one write what you see, what surprised you, what you would do next. Keep the numbers, change the sentences. Delete sentences you can't explain to the supervisor in a call.
3. **Add personal parts the model cannot write:** (a) one paragraph of motivation (why this problem interests you), (b) a short "Discussion / what I learned" (1–2 paragraphs: what worked, what failed, what you'd change), (c) one honest paragraph on difficulties (e.g. non-converged σ=3 runs).
4. **Vary the style.** Mix long and short sentences, drop the bold run-in headings and (i)–(vi) lists where plain prose is fine, use normal first-person plural ("we found", "I expected") consistently.
5. **Explain your choices** where the report is silent: why M=50, why σ ∈ {0.5, 1, 2, 3}, why 5% error threshold.
6. **Understand every number.** Re-derive one Fisher p-value by hand/with scipy, re-plot Fig. 2 yourself, run one ensemble yourself. Then you can answer anything in the call, and that is what really shows authorship.
7. **Prepare for the Thursday call:** be able to explain in 2 minutes: the question, the Bratu analytic solution, why loss ≠ accuracy, why 2D found only 1 of 4, what Gray–Scott does and does not show.
8. **Be transparent about tool use.** If your university asks, state that an AI assistant was used for drafting/coding support. Check the JKU rules on AI use for theses/practical work.

### Suggested order of work
1. Citations (1 h) → 2. Part 1 table (2 h) → 3. n_z or multi-seed experiment (half day) → 4. rewrite in own words + discussion (half day) → 5. layout + proofread (1 h) → 6. send with a short mail that lists what is done and what is limited.
