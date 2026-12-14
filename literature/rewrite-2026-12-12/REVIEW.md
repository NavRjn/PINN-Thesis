# REVIEW of the 2026-12-12 draft (`literature/overleaf-source/main-2.tex`, compiled `main-2.pdf`, 17 pp.)

Reviewer: hostile pass, 2026-12-12. Line numbers refer to `main-2.tex` as of 21:02 today. I checked the numbers against EVIDENCE.md and spot-checked them against the raw files. Spot checks I recomputed myself are marked **[recomputed]**. The scripts ran on CPU and changed no files.

Overall: the rewrite is a large improvement. The old "continuous latent fails" story is gone, seed counts are mostly stated, and the tone toward both author groups is fair. The remaining problems are of three kinds: (a) a few numbers or comparisons that do not say what the text claims (narrow-gap "interpolation bonus", correlation without a chance baseline, basin proxy); (b) inconsistent terminology ("uniform" vs "near-uniform"; weight std vs field amplitude); (c) missing context that a GINN author will ask about (the notebook's own commented-out lr switch, no figure of the paper-schedule run, what a residual of 1e-5 means physically).

---

## BLOCKER (must be resolved before submission)

### B1. Placeholders, and code that is not committed (l. 26, 124, 268; Table 5 row l. 284)
- `[TODO: supervisor name]`, `[PENDING: Zou ablation result]` and `[TODO: commit hash]` are still in the text. The abstract (l. 32), Limitations (ii) (l. 255) and the Conclusion (l. 258, "the ablation is pending") all depend on the ablation outcome.
- The code URL (l. 65, 268) points to a repository that does not yet contain `experiments/ginn_exact/`, `zou_exact/`, `overnight/`, `gs_gallery.py` or `pde2d_newton.py`, which are all untracked according to git status. As written, Appendix A promises reproducibility that a reader cannot get.
- Fix: run the ablation, or replace the placeholder with "An ablation separating these factors was not run; the hypothesis remains untested." and edit l. 32, 255, 258 and the Table 5 row to match. Commit the experiment folders and fill in the hash. Check the licences of the copied third-party notebooks and script before publishing them in your repository (see m14).

---

## MAJOR

### M1. The narrow-gap "interpolation bonus" compares two different models (l. 247)
- The text says: "in the narrow gap they do ($7\times10^{-6}$ at 0.25 from the edge vs about $10^{-4}$ when extrapolating)". The 1e-4 extrapolation value comes from **E1** (gap-2 model, trained floor 1.2e-5). The 7e-6 value comes from **F2**, whose floor is 4.0e-6.
- **[recomputed]** from `night/F2_gap025/summary.json` (dense): F2's own extrapolation residual at 0.25 beyond |z| = 2 is **1.3–1.6e-5** (z = ±2.25). At 0.5 beyond it is still only 7.5–8.5e-5. So within one model the "bonus" is a factor of about 2, not about 15. The narrow-gap result is fully explained by ordinary one-sided extrapolation from both edges: the gap half-width of 0.25 is below the extrapolation validity length of about 0.5.
- Fix (replace the clause): "in the narrow gap the residual at the centre ($6.7\times10^{-6}$) is about half the value the same model reaches at the same distance outside its trained interval ($1.3$--$1.6\times10^{-5}$ at $|z|=2.25$); a half-width of 0.25 is within the distance over which the generator extrapolates validly." Also tighten the validity length (l. 247): E1 is already at 1.6e-3 at distance 0.5, while E2 and F2 stay below 1e-4 up to 0.5 outside their intervals. So write "between about 0.25 and 0.5", not "0.25 and 1".

### M2. Cross-z correlations have no chance baseline, and "within run-to-run variation" is not what the data show (l. 247; EVIDENCE T7)
- Shift-aligned correlation is a **maximum over 4096 translations**, so unrelated labyrinths do not give 0. **[recomputed]** Fields at the same z from *different* networks (7 runs, 42 pairs) give a median of **0.28** (range 0.20–0.49). Relaxed end states with |Δz| > 1.5 in A2 give a median of 0.41.
- Against that baseline, the three gap runs (0.27, 0.28, 0.36) are **at chance**, P (0.37) and F2 (0.38) are near chance, and only E2 (0.73) and W0_3 (0.64) are clearly above it.
- Also, the gap and continuous ranges **do not overlap** (all 3 gap runs are below all 4 continuous runs). "Within run-to-run variation" is therefore not a fair summary. With 3 vs 4 runs nothing is significant (minimum exact Mann–Whitney p ≈ 0.057), but the direction is the opposite of "no effect".
- The same issue affects "a pattern stays recognizable (0.97, 0.89, 0.71 at Δz = 0.5, 1, 2)". These numbers come from E2, the *least* decorrelating run. For P the Δz ≈ 2 value is 0.37, i.e. near chance. So "validity length ≪ recognizability length" rests on one run.
- Fix: define the baseline in Sec. 3 ("for two unrelated generated labyrinths the shift-aligned correlation is about 0.3 (median over 42 pairs from different networks), not 0"). Replace the diversity sentence with: "At $z=\pm1.05$ the fields of the three gap runs are as uncorrelated as fields from unrelated networks ($0.27$--$0.36$ vs a chance level of about $0.3$); two of the four continuous runs are also near chance ($0.37$, $0.38$) and two are more correlated ($0.64$, $0.73$). With three and four runs we cannot tell whether the gap adds diversity." Qualify the recognizability statement: "(in the continuous $U[-2,2]$ run; for the normally sampled run the correlation at $\Delta z\approx2$ is already near chance)".

### M3. "Uniform state" vs "near-uniform state" is used inconsistently, and the near-uniform state is defined only in App. C (l. 32, 47, 157, 216, 230, 258)
- The collapsed generators do not output the uniform solution (1,0). They output a near-uniform near-solution (App. C: (u,v) ≈ (0.46,0.18), mean-squared residual ≈ 7e-8), which time stepping then sends to (1,0). Line 230 contradicts itself within one sentence: "collapses to the uniform state … again the loss preferring the near-uniform state". The phrase "again" (l. 230) points to something the main text never established.
- Fix: in Sec. 2.4 or Sec. 3, add one sentence: "At these parameters the only uniform steady state is $(u,v)=(1,0)$, but there is a nearly uniform field $(u,v)\approx(0.46,0.18)$ with mean squared residual $\approx7\times10^{-8}$, lower than that of any pattern; we call a generator *collapsed* if its median contrast at $|z|\le1$ is below $0.02$." Then use "collapses to a near-uniform field" in l. 32, 157, 230 and 258, and change Table 4 l. 216 from "uniform state" to "near-uniform (decays to $(1,0)$)". The collapse threshold 0.02 is the one in `run_night.py`; it is currently never stated.

### M4. Weight std vs field amplitude: l. 92 and l. 124 read as contradictory
- Line 92 ends "…bracket the authors' value…, and ensemble size and training length are not the cause either." The word "either" tells the reader that initialization amplitude has been ruled out. Line 124 then proposes initialization amplitude (under the hard BC) as the leading cause.
- Fix (l. 92, last sentence): "The weight standard deviations we tried bracket the script's ($0.88$ and $2.64$ at full length, $1.12$ at 6000 iterations), and ensemble size and training length match the paper; none of these alone explains the gap." At the start of the l. 124 hypothesis, add: "What matters may be the amplitude of the initial *output field*, not the weight scale: …".
- Cheap missing check (CPU, minutes): report the median initial-field RMS of *our* ensembles (σ = 1, 3, hard BC) next to 6.19 / 0.20 / 3.26. If σ = 3 (actual 2.64) gives an initial field comparable to the ×16 case and still finds only refs 1 and 5, the hypothesis is in trouble. If it does not, it is supported. Either way the reader needs this number.

### M5. The basin proxy fails to predict the released script's own outcome, and the text does not say so (l. 124; `zou_exact/runs/init_basins.json`)
- From the raw initial fields of the released script, Newton reaches ref 1 in 38/45 converged cases and ref 5 in 4. After training, the released script ends in **ref 5 in 68/100** and ref 1 in 4. The proxy also reaches only 5 of 10 refs, with 55 % failures, yet the 1000-iteration smoke run (l. 94) reaches all ten. So the proxy says little about where training ends. It supports only the narrow claim "shrunken fields reach fewer basins under Newton".
- Fix: after the proxy numbers, add: "The proxy is crude: from the released script's raw initial fields it favours reference 1 (38 of 45 converged), whereas training ends mostly in reference 5 (68 of 100). It shows only that the shrunken fields lie in fewer Newton basins, not where training ends." Also downgrade the abstract wording (l. 32): "a CPU pre-check *suggests* our exact boundary ansatz, which shrinks the initial fields, as the cause (untested)".

### M6. Fairness and an important fact: the notebook itself contains a commented-out switch to lr 1e-3 (l. 155–161)
- Notebook A's training cell contains: `# if i==1000: opt = torch.optim.Adam(model.parameters(), lr=1e-3)  ## sometimes we can reinit optimizer for much better convergence. Probably escapes some bad optimum`. The authors were evidently aware that lr 1e-2 can be problematic. A GINN author in the supervising group will notice that the report omits this.
- The stored output of Notebook A at lr 1e-2 shows a patterned run (final logged `loss_obj` 8.23e-6, gradient term 0.985). Under the authors' conditions the notebook therefore did work once.
- Fix: add after the collapse paragraph: "The notebook contains a commented-out line that lowers the learning rate to $10^{-3}$ after 1000 iterations, with the remark that this sometimes gives much better convergence; our results agree with that remark." Soften the heading on l. 157 to "With the notebook's own learning rate, our runs collapse." Soften l. 161 to "In our runs, the paper's schedule (or the notebook's own commented-out learning-rate drop) is needed; the notebook default of $10^{-2}$ did not reproduce the stored output in any of 10 seeds."

### M7. The collapse-mechanism hypothesis is contradicted by the authors' run, and it fails in 4 of 10 seeds (l. 157)
- The hypothesis is that the clipped reward saturates, then loses its gradient, then the model collapses. But the authors' stored run sat at the clip (0.985) and did **not** collapse. In 4 of our 10 seeds the reward was at 0.1–0.2 when the spike came. So saturation is neither necessary nor sufficient. Keeping it in the main text invites an easy objection.
- Fix: cut it to "In about 6 of 10 seeds the gradient term is near its clip before the spike, in the other 4 it is at $0.1$--$0.2$; the stored run of the notebook also sat at the clip without collapsing. We have no mechanism; the robust facts are the single spike and the flat state afterwards." Alternatively, move it to App. C.

### M8. "Residual 1e-5" and the r_b threshold 1e-4 are never put on a physical scale (Sec. 3 l. 69; l. 155, 230, 243–252)
- The residual is the mean of r_u² + r_v² (in time-unit²). The reaction terms themselves are O(1e-2): F(1−u) ≤ 0.028 and uv² ≈ 0.01–0.03. So the r_b threshold 1e-4 means an **RMS residual of about 0.01, the same size as the terms being balanced**. A residual of 5e-6 means an RMS of about 2e-3, roughly 10–20 % of the terms. Readers cannot judge "valid" or "near-solution" without this. It also matters for the tolerance hypothesis in 5.4, because "1e-5 vs 1e-8" is a statement about this scale.
- Fix: add to Sec. 3: "For orientation: the reaction terms $F(1-u)$ and $uv^2$ are of order $10^{-2}$, so a residual (mean square) of $10^{-4}$ corresponds to an RMS imbalance as large as the terms themselves, and $5\times10^{-6}$ to about 20 %. The threshold $10^{-4}$ for $r_b$ was fixed before the runs; it marks fields that are clearly not solutions, not fields that are accurate." Better still, report a relative residual ‖r‖/‖reaction terms‖ next to the absolute one in Table 4. Add residual-threshold arbitrariness to Limitations.

### M9. "Validity is set by where latent codes are sampled, not by the smoothness of the network" is an overclaim (l. 247)
- The validity length of 0.25–0.5 is itself a smoothness property of the network. Smoothness is simply too short-ranged to bridge a gap of width 2, and ω0 or the architecture could change that. Nothing here varies the smoothness.
- Fix: "In all cases the generator is valid on the sampled set and within about 0.25–0.5 in $z$ of it; the network's smoothness does not carry validity across a gap of width 2."

### M10. The positive reproduction is a one-seed result, it has no figure, and it is headlined as "reproduces the paper's result" (l. 47, 155, 258)
- G4 is SUPPORTED (1 seed). The bold heading (l. 155), the intro bullet (l. 47) and the Conclusion (l. 258) state it without the seed count. Only the abstract has "(one seed)".
- No figure shows the paper-schedule run itself. Line 155 points to Fig. 6 top row, which is a *different* model (E2, trained on U[−2,2]). A GINN author will want to see the actual run.
- The paper's figure can only be matched qualitatively: k_dom is 5.8 vs ≈ 7 for the references, so the patterns are about 20 % coarser. This should be said.
- Fix: change the heading to "With the paper's schedule, Notebook A reproduces the paper's qualitative result (one seed)." Add "(one seed)" in l. 47 and l. 258. Add `experiments/ginn_exact/results/paper_seed0_it20000_lr1e-3/z_sweep_u.png`, re-rendered with readable titles, as Fig. 7 (one figure is still allowed), or swap it in for the Bratu histogram (Fig. 1), which can go to the appendix. Add "patterns about 20 % coarser than the time-stepped references ($k_\mathrm{dom}$ 5.8 vs 7)".

### M11. Abstract overclaims relative to the strength labels (l. 32)
- "check every output against references": there are no per-output references for Gray–Scott. Use "check outputs against reference solutions or time-stepped steady states".
- "identify the settings the results depend on": for 2D this is still a hypothesis. Use "identify candidate settings".
- "latent dimensions 1 and 2 work, 3 is at the edge and 8 collapses": add "(one seed each, two for $n_z=3$, no per-dimension tuning)".
- "its outputs relax to many different steady states": add "(one model)".
- "collapses to the uniform state": use "near-uniform field" (see M3).

### M12. The "smooth family" is essentially one labyrinth deforming slowly, and the report never separates this from "recovering many solutions" (l. 155, 250, 258; Fig. 6 continuous row)
- In Fig. 6 the five continuous-model fields from z = −1.5 to 1.5 are visibly the *same* labyrinth with small deformations. The 37 distinct steady states come from relaxation, not from the generator. Readers could easily conclude that the generator "recovers 37 solutions". The research question ("how reliably do … latent generators recover the solutions") is never answered directly for the generator.
- Fix: add to 5.4 and the Conclusion: "The generator itself does not output distinct steady states; along $z$ it outputs one slowly deforming near-solution, which time stepping sends into different basins. Measured as solutions recovered at steady-state accuracy, the generator recovers none directly; the ensemble approach (2D: 9 of 10 with the released script) does." Add one Conclusion sentence that answers the RQ explicitly for both approaches.

### M13. Missing control for "37 different steady states" (l. 250)
- Neighbouring generator fields (Δz = 0.1) differ by an RMS of about 0.011 in v, roughly 10 % of the contrast. It is not shown whether a much smaller perturbation (e.g. 1e-4 noise, which is the size of the float16 rounding in `dense_fields.npz` that A2 starts from) already changes the end state of a 20,000-step explicit run. If it does, "37" measures how sensitive the transient dynamics are, not anything about the generator.
- Fix (CPU, minutes): relax 3 fields, 5 times each, with 1e-4 noise and report how many distinct end states result. Until then add: "We did not test how sensitive the end state is to small perturbations; the fields were stored in half precision."
- The threshold dependence is fine: **[recomputed]** 40 / 37 / 37 / 36 / 33 / 31 distinct for thresholds 0.01 / 0.02 / 0.025 / 0.03 / 0.04 / 0.05. Add "(31–40 for thresholds 0.01–0.05)" as evidence of robustness.

---

## MINOR

- **m1 (l. 155)** "residual $4.3\times10^{-6}$ to $2.1\times10^{-5}$ (median $5.1\times10^{-6}$)" at "all 121 tested codes". **[recomputed]** The median over the 121 codes is **6.3e-6**; 5.1e-6 is the median over the 10 N(0,1) codes. Write "(median $6.3\times10^{-6}$)", or say "median over 10 random codes $5.1\times10^{-6}$".
- **m2 (l. 203, Table 4 caption)** "Residual, contrast and $k_\mathrm{dom}$: median over 10 codes". In `run_night.py` (l. 196–197) only the residual is a median; contrast and k_dom are **means**. Fix: "Residual: median, contrast and $k_\mathrm{dom}$: mean over 10 codes $z\sim\mathcal N(0,I)$."
- **m3 (l. 132)** "All runs use PyTorch 2.2.2 with CUDA on an RTX 4050". Notebook B ran on the **CPU**: `run_notebook.py` l. 59 says "PINN nb sets no device (CPU)", and EXPERIMENT_LOG agrees. The `substitutions` field in its summary.json misleadingly lists a device substitution. Fix: "Notebook A runs used …; Notebook B sets no device and ran on the CPU (same PyTorch version)."
- **m4 (l. 132, definition of "verbatim")** Part 2 also substitutes `nz`, `w0_initial` and the sampler line (`z = torch.randn(bz, nz)` → `_sample_z`). Add: "In Part 2 one further line is changed per run (latent dimension, $\omega_0$, or the latent sampler)."
- **m5 (l. 255, Limitations (i))** "three seeds for the wide gap, one for the narrow gap" is wrong. The *gap of width 2* has three seeds. The *wide* gap (3 < |z| < 4) has one, and so does the narrow gap. Fix: "three seeds for the gap of width 2, one each for the wider gap (3<|z|<4) and the gap of width 0.5".
- **m6 (l. 247)** "Fixed codes (Notebook B, Appendix C) are the extreme case". Appendix C covers *our replica* of Notebook B at lr 1e-3, not Notebook B. Also, Notebook B's between-code invalidity (l. 159, 233) comes with lr 1e-2, 1000 its and ω0 = 3, so it is confounded with training length. Cite the replica as the clean case: "Fixed codes (Notebook B, and our lr-$10^{-3}$ replica in App. C: residual $3.5\times10^{-3}$ to $9.6\times10^{-2}$ at new codes) are the extreme case."
- **m7 (l. 233)** Equal density means unequal batch size. E1 and E3 see about 5 codes per iteration and F2 about 8.75, while E2 and P see 10. The gap runs therefore get roughly half the training signal per iteration. Their trained-code residuals are also higher (1.2e-5 vs 2.6e-6, in 2 of 3 seeds). State this: "(so the gap runs see about half as many codes per iteration as the continuous run)".
- **m8 (l. 230, radial comparison)** For N(0, I_nz) the training codes lie on a shell |z| ≈ √nz (for nz = 8 at about 2.8), so r_b and the collapse test at r ≤ 1 probe different parts of the trained region for different nz. Add half a sentence, or plot against |z|/√nz in Fig. 5.
- **m9 (l. 230)** The nz = 3 stripe mode has a *lower* residual (2.2e-6, and about 1.5e-6 at r = 0 in Fig. 5) than the nz = 1 labyrinths (5.1e-6). This is a second instance of "the loss prefers simpler states", and it is worth one clause.
- **m10 (l. 199, 210)** nz = 0 is called "a baseline", but it comes from a different code base (repo SIREN, reward on u only, /32, other iterations). It is not a controlled baseline. Use "for orientation, a single network in our own configuration". Also note that it reaches a 10× lower residual (6e-7) than the generators.
- **m11 (l. 150, Table 2 "Seeds" row)** The "Ours" column is defined as the paper schedule, but it lists "0–9 (lr $10^{-2}$)", which are Notebook A runs. Move "0–9" to the Notebook A column ("ours: 0–9; stored run: 1").
- **m12 (Table 2)** Missing notebook details that change behaviour: the grid is shifted by U[0, 1/64] every iteration (`move_grid = True`); outputs pass through a **sigmoid**; positional encoding (N = 1) enforces periodicity; batch size 10; the reward is clipped *after* averaging over the batch. Add a row "Other" with these.
- **m13 (l. 157)** "logged residual of $8\times10^{-6}$": this is the training-batch `loss_obj` at the last iteration (8.23e-6, on a jittered grid), not the same evaluation as our median over 10 codes on the fixed grid. Say "last logged training residual".
- **m14 (l. 65, App. A)** Licence check of the copied third-party code (ml-jku/GINNs notebooks, ZongrenZou script) before they are committed to a public repository. If either repository has no licence, link to them instead of copying.
- **m15 (l. 69)** "Reference patterns are 16 fields time-stepped … from random initial conditions". Per `gs_validation.py::reference` they start from u = 1, v = 0 with five 8 × 8 seeded squares (u = 0.5, v = 0.25) plus 1 % noise. State this. It also makes Limitation (iv) concrete.
- **m16 (l. 69)** "ratio $1.000000$ to within $2\times10^{-7}$ in 13 runs". The minimum is 0.99999975 (G2_nz8), so write "$3\times10^{-7}$". The 13 runs include one smoke run, so either say "12 runs plus one smoke test" or just "in every run".
- **m17 (l. 192)** "Spearman … $0.90$ for the absolute" and "spans 1.5 to 2.4 decades" are **not in `report_numbers.json`** (EVIDENCE B5). Trace them to a file or drop them.
- **m18 (l. 94)** "The median error … is larger … because the script imposes the boundary condition only by a penalty" is an untested causal claim. Use "probably partly because".
- **m19 (Sec. 3 / l. 83–94)** The success rule (relative L² < 5 %) is defined under "Bratu ensembles" only. State that it is also used for 2D, and how network outputs are compared with the 48 × 48 FD references (evaluated at the FD interior nodes?).
- **m20 (l. 252)** "at the generator's own tolerance our data support that description" should be "are consistent with". It is a hypothesis paragraph.
- **m21 (l. 257–258, Conclusion)** It does not answer the research question in one sentence (see M12). The Bratu sentence "their failures are mostly a matter of training length" rests on one ensemble per setting. Add "(one ensemble)".
- **m22 (length)** Main text runs pp. 1–13 with references on p. 14, which is at the hard ceiling and 1–2 pages over the 12-page target. Cheapest cuts: Fig. 1 to the appendix (it duplicates the text numbers); shorten Table 1 to the rows that differ; drop the smoke-run sentence (l. 94); the λ paragraph (l. 196) to one sentence; the exposure-law sentence (l. 230), which is unmotivated in the text ("a scaling we had hypothesized" is never introduced).
- **m23 (Fig. 6, l. 237)** Printed at 0.62\textwidth, the axis labels and panel titles are about 4 pt. There is no colour bar or colour range for the u-fields. Widen to 0.8\textwidth, or split into two panels side by side, and add "colour scale: $u\in[0,1]$, same for all panels" if that is true.
- **m24 (Appendix A, Table 5)** The Bratu row gives `bratu_validation.py` without arguments, which is not reproducible. Give the flags for the σ sweep, the 400-net run, the long runs and the λ runs.
- **m25 (l. 255, Limitations)** Add: residual thresholds (1e-4, 0.05 contrast) are a fixed choice (M8); "patterned / unpatterned" is a visual judgement; CUDA runs are not bit-reproducible (deterministic mode off); no chance-level calibration of correlations (M2).

---

## NIT

- **n1** Figure numbering: Fig. 6 is first referenced in Sec. 4.3 (l. 155), before Figs. 4–5. LNCS numbers figures by first citation. Removing the l. 155 forward reference (see M10) fixes this.
- **n2 (l. 190)** Mann–Whitney 5 vs 5: the smallest exact two-sided p is 2/252 = 0.0079. The reported 0.0071 is the normal approximation. Write "$p=0.008$ (exact; the smallest attainable)".
- **n3 (l. 62)** The paper's "20,000 epochs" becomes "iterations" everywhere else. Add "(one batch per epoch, i.e. iterations)" once, or quote the paper's word.
- **n4 (l. 268)** Wall-clock "11–12 min": the summaries show 10.0–11.8 min, so write "10–12 min".
- **n5 (l. 94)** "smoke run" and "Newton polishing" are jargon. Use "a short test run" and "refining each network output with Newton's method".
- **n6 (l. 88, Fig. 2 caption)** Add "seed 0".
- **n7** Ref. 2 (GINN) is cited as an arXiv v4 (2025). Check whether a peer-reviewed version exists and cite that if so.
- **n8 (l. 26–27)** The supervisor line and personal e-mail sit in `\institute`. Check with the supervisor whether the JKU e-mail and the institute name are expected (WRITER_NOTES open decision 3).
- **n9** Credit the notebook for the bifurcation number: Notebook A itself prints `deviation from bifurcation line=9.00e-04` (App. C, l. 324). One clause, "as computed in the authors' notebook", is a cheap courtesy.

---

## Leftover and stale check (item 3 of the brief)
- 🟢 No "we have not run the released code" text remains. No reference points to a cut figure or table (the build has no undefined references). `gs_latentdim.png` and `gs_interpolation.png` are no longer referenced.
- 🟢 All results from the repository configuration are in App. C and labelled "properties of this configuration, not of the method".
- 🟡 The l. 230 "again the loss preferring the near-uniform state" relies on App. C content (M3).
- 🟡 Line 247 cites Notebook B/App. C as the same thing (m6).

## Numbers verified OK (no action)
- Zou verbatim counts 4/6/1/5/68/5/1/7/1/0, 2 unconverged, median error 1.2e-2, boundary 0.016, Newton 4/7/1/5/68/5/1/8/1/0. 1000-iteration run: Newton reaches all 10. Newton search: 2000 tries, 10 found, closed under symmetry. Basin proxy: 6.19 → 0.20, 38/1/4/1/1 (55 failed), 91/9, 44/2/13/6/1/1 (33 failed). Run time 88.1 min.
- Notebook A, 10 seeds: contrast 0.00025–0.0136, residual 3.0–8.7e-6, relaxed 0.0 in all 10. lr 1e-3 / 2000 its: contrast 0.13, residual 1.4e-5–1.04e-4. Paper schedule: contrast range 0.102–0.124, k 5.78, step RMS 0.0056/0.0067, stay 0.23, relaxed 0.098. Notebook B: 1.73e-5, contrast 0.13, k 4.27, maximum 4.9e-2.
- Table 4 values (residual, contrast, k, relaxed, r_b) match `night/*/summary.json`. The W0_3 r_b = 3.25 is set by the residual criterion (1.3e-4); the nz = 3 r_b is set by contrast, as footnoted.
- Gap ratios: 1040 / 335 / about 1.7e4, E3 2693, F2 2. Gap minimum contrast 0.086. E2 trained median 2.6e-6, maximum 3.5e-6. A1 values 1.6e-3 vs 5.7e-4 and 1.2e-2 vs 1.4e-2. A2: 37, 1.1e-8, 0.67, 31/40.
- Bratu numbers per EVIDENCE §1G, except m17.
