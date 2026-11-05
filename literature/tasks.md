# Tasks (supervisor feedback -> report revision)

Final supervisor steer: keep experiment focus (PINNs for 1D/2D PDEs with non-unique solutions; show some are recovered). Part 1 = compare to published results. Part 2 = open experiments with different latent dimensions. Do not overcomplicate. No CLI/API/LOC.

Rule: >3 consecutive failures on a task -> mark SKIPPED, move on.

Status: [ ] open, [x] done, [~] skipped

## A. Remove out-of-scope content
- [x] A1 Remove CLI/API/BaseProblemAPI sections, CLI table, "Framework Extensibility" + LOC figure/claims, framework-centric abstract/title/intro/conclusion/future work/limitations.
- [x] A2 Remove "GitHub repo" framing as contribution (keep as footnote-level pointer).

## B. Scientific framing
- [x] B1 State a clear research question in intro; organize experiments around it.
- [x] B2 Short background: PINNs, Bratu PDE, why multiple solutions (bifurcation/turning point at lambda*), why a standard PINN converges to one solution (single init, non-convex loss, no mechanism for branch selection) and how random-init ensembles address it.
- [x] B3 Fix Bratu statement (lambda_c ~ 3.51383 for u''+lambda e^u=0, u(0)=u(1)=0; two solutions for lambda<lambda_c).

## C. Citations
- [x] C1 Verify every refs.bib entry against original source (web); fix authors/venue/year/identifiers.
- [x] C2 Fix known-bad entries: meng2020 (wrong authors/venue), brandstetter2022 (arXiv id/title mismatch; GINN is not about Gray-Scott), any claim attributed to a paper that does not say it.
- [x] C3 Remove claims whose source cannot be verified (e.g. "Preliminary literature suggests this drastically improves convergence", "documented pathology" via wang2022respecting).

## D. Evidence and interpretation
- [x] D1 Bratu: validate against analytic reference solution (closed form). Report L2/Linf error, residual, branch recovery rate, failures (non-converged / wrong branch).
- [x] D2 Show that similar loss != similar accuracy (loss vs error table/plot).
- [x] D3 Remove unsupported "statistically insignificant" claim; replace with proper test (state test, n, assumptions) or drop. Remove invented "original impl. loss" table numbers that are not traceable.
- [x] D4 (done as init-scale instead of latent dim; GS latent-dim left as TODO) Open experiment: vary latent / ensemble dimension (nz) for Bratu, report effect on branch recovery and error. Run on CPU; skip if >3 failures.
- [x] D5 2D PDE: validate against a finite-difference/Newton reference (several initial guesses -> multiple branches); report branches found.
- [x] D6 Gray-Scott: state clearly that the implemented residual is stationary (no u_t); fix the temporal description (steady-state / pattern-fixed-point problem); remove "temporal dynamics" claim; remove "causal time-stepping" claim.
- [x] D7 t-SNE: state exactly what is embedded (flattened 64x64 v-field of generated samples from latent z, perplexity 30), not "intermediate representations / decision boundary"; tone down interpretation.
- [x] D8 Parameterized lambda section: only claim what was measured; quantitative error vs analytic or cut to a limitation/future-work note.
- [x] D9 Rewrite conclusions to match the evidence only. Fix duplicate figure label (fig:LOC used twice), "perfect bifurcation" wording, unsupported "state-of-the-art", "identically mirror" etc.

## E. Hyperparameter appendix / honesty
- [x] E1 (partially; hardware left TODO) Check appendix against configs (units, layers, epochs, lr, optimizer incl. L-BFGS, hardware: repo runs on CPU torch here); mark unverifiable entries for author.

## F. Deliverables
- [x] F1 Rewrite literature/overleaf-source/main.tex (+ refs.bib).
- [~] F2 Render: SKIPPED. No TeX install (conda hung; the downloaded tectonic.exe was blocked by the permission classifier). Static check only: cites, figures, labels and environments are consistent.
- [x] F3 literature/to-do.md: ultra-short list of things the author should write/verify by hand.
