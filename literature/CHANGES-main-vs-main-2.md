# What changed: `main.tex` (old) → `main-2.tex` (new), in plain language

Short version: the old report was a **software report** ("I built a nice CLI tool and it works as well as the originals"). The new one is a **science report** ("can random-start PINN ensembles find *all* solutions of a PDE, and how accurate are they?"). Your supervisor asked for exactly this switch. Most of the work was *deleting claims we could not back up* and *replacing them with measured numbers*.

## 1. Big picture

| | Old `main.tex` | New `main-2.tex` |
|---|---|---|
| Title | "A Unified Command-Line Framework for PINNs…" | "Recovering Multiple Solutions of Nonlinear PDEs with PINN Ensembles" |
| Story | I built a tool; it reproduces the papers | One research question: how reliably does an ensemble find all solutions, and how accurate are they? |
| Length | 492 lines | 175 lines (8 pages) |
| Evidence | Loss numbers, lines of code, "looks the same" | Errors against exact / numerically computed reference solutions, plus statistical tests |
| Tone of claims | "perfect", "state-of-the-art", "proves" | "in this setup", "we did not test", "we make no claim" |

## 2. What was removed (and why)

- **CLI / `BaseProblemAPI` / CLI table / Typer sections.** Supervisor: "not what this is about".
- **"Framework Extensibility" + lines-of-code figure** (280 vs 3050 LOC). Supervisor: "not relevant, shouldn't be in the report at all".
- **Benchmark table with "original implementation loss"** (1.2e-4 etc.). Those numbers were not traceable to any paper. Removed.
- **"Statistically insignificant, within 1.5 std" claim and its figure.** No test was named, so it was unsupported.
- **Parameterized-λ slider section.** Nothing was measured, only "qualitative inspection". Reduced to a limitation.
- **Future work about attention, Docker, CI/CD, industrial use**, plus "preliminary literature suggests this drastically improves convergence" (no source).
- **"Documented pathology… causal time-stepping" paragraph** (cited Wang 2022). That paper does not say this.
- **Hype wording:** "perfect bifurcation", "identically mirror", "state-of-the-art", "proving abstraction does not degrade performance".
- **Duplicate figure label** `fig:LOC` (used twice), the `lipsum`/`listings` packages, and big commented-out code blocks.

## 3. What was added

1. **Research question** in the introduction, and the experiments are organised around it.
2. **Background section:** what a PINN is; why a PDE with several solutions is a problem (the loss has several minima, one run finds one of them, the loss does not tell you others exist); the Bratu equation, its closed-form solutions and the turning point λ_c ≈ 3.5138 (two solutions below it, one at it, none above).
3. **Bratu validated against the exact solution** (Part 2): 4 initialisation scales σ × 50 networks. Each network is compared with the analytic solution and counted as lower branch, upper branch, or failed. Table 1 and Fig. 2.
4. **Statistics with named tests:** Fisher's exact test for branch counts, Mann–Whitney for residuals/errors, Spearman for the loss–error relation, Wilson intervals. The text says these describe one run only.
5. **"Similar loss ≠ similar accuracy"** shown with numbers: at σ=2 both branches have the same residual but the error differs about 24×.
6. **2D PDE vs a numerical reference** (finite differences + Newton from 60 starts → 4 solutions). The ensemble found 1 of 4. This is reported honestly as a failure to find the others.
7. **Limitations section** listing what was *not* done (single run per setting, not fully converged, λ=1 only, etc.).
8. **Hyperparameter appendix** rewritten to match what was actually run.

## 4. What was corrected

- **Citations.** `meng2020learning` had the wrong authors and venue → replaced by the real paper, Zou, Wang & Karniadakis 2025 (arXiv 2503.06320). `brandstetter2022geometry` had the wrong arXiv id/title → replaced by Berzins et al. 2024 (arXiv 2402.14009, "Geometry-Informed Neural Networks"). Two entries removed (`wang2022respecting`, `mcclenny2020selfadaptive`). Two added from memory (Gray–Scott 1984, Pearson 1993): **still unchecked**.
- **Gray–Scott:** the old text said it handles "temporal dynamics". The code actually solves the **stationary** equations (no ∂u/∂t). The new text says so explicitly and calls the network a "generator of steady-state patterns".
- **t-SNE:** old text: "intermediate representations… decision boundary… distinctively clusters reaction zones". Actual: the flattened 64×64 **output** v-field of each sampled latent z (4096-vector), perplexity 30. New text says that and drops the interpretation.
- **Bratu statement:** now states λ_c and the two-solution range correctly.
- **Appendix values** (old: 4 layers × 64 units, RTX 4050 GPU, L-BFGS, lr 2e-4 …) were replaced by what the validation scripts used (2×50 tanh, CPU, Adam 1e-3). Where unknown it says `[TODO author]`. **Caution:** the old hardware/software numbers were probably *your* real numbers for the 1000-member and Gray–Scott runs. Check which apply.

## 5. What is still open (marked in the text)

- `[TODO author]` marks: source of the Gray–Scott setup, source of the "literature" figure, Gray–Scott hardware.
- Latent-dimension experiment (n_z = 3 vs 8) not run. This is what your supervisor asked for as "Part 2".
- Two bibliography entries to verify, plus the author list of `zou2025multiple`.
- The 1000-member Bratu figure comes from an earlier run; its config is not confirmed.
