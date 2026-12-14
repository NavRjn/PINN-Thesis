# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Typer-based CLI framework (`pinn`, entry point `pinn.cli:app`) for training and visualizing Physics-Informed Neural Networks. The framework is stable; PDE problems are runtime-discovered plugins living in top-level directories (`1d_bratu/`, `2d_pde/`, `gray_scott/`, `test0/`).

## Commands

```bash
conda env create -f requirements.yaml && conda activate ginn_o_311_gpu   # env name from requirements.yaml
pip install -e .                      # required: registers the `pinn` command

pinn train gray_scott.yaml            # config path is relative to configs/
pinn train gray_scott.yaml --set training.lr=0.001   # dotted-key overrides, repeatable
pinn viz gray_scott --last            # or: pinn viz gray_scott <run_id>
pinn list                             # problems/runs found under outputs/
pinn add my_pde [--dry-run]           # scaffold a problem from pinn/templates/zero/*.tpl
pinn delete / init / validate / benchmark / leaderboard
```

There is no test suite, linter config, or CI in the repo.

## Architecture

**Commands run relative to the current working directory**, not the install location. `pinn/commands/train.py` loads `CWD/configs/<name>`, requires `config["problem"]` to name a directory in CWD containing `api.py`, and writes a run to `outputs/<problem>/<YYYYmmdd_HHMMSS>/` (`config.yaml`, `checkpoints/`, `figures/`, `losses.json`). `pinn/registry.py` discovers problems and runs by scanning `outputs/`. `pinn/cli.py` also inserts the repo root and CWD into `sys.path`; this is how problem packages become importable.

**Train flow:** `pinn train` → `train_from_config` (loads YAML, applies `--set` overrides via `deep_update`) → `core.train.main(config, run_dir, logger)` → `get_problem` does `importlib.import_module(f"{problem}.api").API()` and calls `setup_problem(config, device, logger)` → `training_loop` calls `problem.grid_sampler()` then `loss_fn(model, batch)`, checkpoints every `save_freq`, and logs to W&B if the config has a `tracking` section.

**Problem contract** (`core/BaseProblemAPI.py`): each problem's `api.py` defines `class API(BaseProblemAPI)`. `setup_problem` must populate model, optimizer, `loss_fn(model, batch) -> (loss, metrics_dict)`, `grid_sampler() -> batch dict`, logger, via `_init_problem`. Set `metric_keys` for the metrics to record into history. Optional hooks are `post_process(history, run_dir)` and the classmethod `post_process_visualize(run_dir, config, device)`, which `pinn viz` calls.

Per-problem layout (also what `pinn add` generates): `api.py`, `problem.py` (PDE and loss), `models.py`, `plot.py`, `utils.py`. `gray_scott/` additionally has `GINN/` (SIREN/NN models) and `manifold.py`.

## Gotchas

- Docs disagree with code in places. `API_GUIDE.md` describes a function-based `setup_problem(config, device)` returning a tuple, and `core/README.md` and `configs/README.md` use `compute_loss`, `problem_name` and `--config`. The actual contract is the class-based `BaseProblemAPI` and the `problem:` config key described above, so trust the code.
- Root-level `train.py`, `visualize.py` and `add_problem.py` are older standalone scripts that duplicate the `pinn` commands.
- `core.train.training_loop` catches all exceptions and prints them, so training errors may not propagate.
- `outputs/`, `*.log`, `*.xml` and `data` are gitignored. `test0/` is an untracked scaffold-generated problem with a matching `configs/test0.yaml`.

## Understand-Anything knowledge graph (`.ua/`)

`.ua/knowledge-graph.json` is a generated graph of the repo, produced by the `understand-anything` plugin's `/understand` command. It was analyzed at commit `9ffda44` and holds 209 nodes, 284 edges, 7 layers and an 11-step tour. Use it for orientation (`/understand-chat`, `/understand-explain`, `/understand-dashboard`).

- Committed: `knowledge-graph.json`, `meta.json` (analyzed commit hash), `fingerprints.json` (structural baseline for incremental updates), `config.json` (output language) and `.understandignore` (exclusion patterns).
- Gitignored scratch: `.ua/intermediate/`, `.ua/tmp/` and `.ua/.trash-*/`.
- Re-run `/understand` after significant changes. It updates incrementally from the commit hash in `meta.json`, and `--full` forces a rebuild.
- Function and class summaries in the graph are mostly templated from names and signatures. The `calls` edges are sparse, and the `configures`, `deploys` and `documents` edges are inferred from file names.

## Report (`literature/overleaf-source/`) — definitive version

- **`main-2.tex` is the definitive report source.** Edit and compile this file, not `main.tex`.
- `main.tex` is the old, framework-centric version pulled from Overleaf (CLI/BaseProblemAPI/LOC framing). Treat it as obsolete and do not merge content back from it, except to look up the author's own facts (e.g. hardware: RTX 4050 laptop, PyTorch 2.2.2) that `main-2.tex` marks `[TODO author]`.
- `python literature/ol.py pull` overwrites `main.tex` and `refs.bib` with the Overleaf copies, which is how the good version was lost once. Do not pull without backing up `main-2.tex` and `refs.bib` first. `ol.py build` compiles `main.tex`, not `main-2.tex`.
- `refs.bib` must be the verified one that `main-2.tex` cites (keys `zou2025multiple`, `berzins2024geometry`, `mcclenny2023selfadaptive`, `gray1984autocatalytic`, `pearson1993complex`, ...).
- Build (from `literature/overleaf-source/`): `pdflatex main-2 && bibtex main-2 && pdflatex main-2 && pdflatex main-2` gives `main-2.pdf`.
- Supervisor scope: PINNs for 1D/2D PDEs with non-unique solutions; Part 1 compares to published results, Part 2 is open experiments (latent dimension). No CLI/API/LOC content. See `literature/.supervisor-remarks.md`, `tasks.md`, `to-do.md`.

## Experiments for the report (`experiments/`)

- `bratu_validation.py`, `pde2d_validation.py`, `gs_validation.py` run reference-validated experiments; `make_report_assets.py` builds the report figures and `experiments/results/report_numbers.json`. Results live in `experiments/results/` (small, committed).
- Use the conda env `ginn_o_311_gpu` (torch 2.2.2, CUDA, RTX 4050 6 GB) for GPU runs: `--device cuda`, and set `KMP_DUPLICATE_LIB_OK=TRUE`. Base python has CPU-only torch. Gray-Scott is ~7x faster on the GPU; Bratu is only modestly faster. Do not run many heavy jobs at once: the laptop has 16 GB RAM and background shells get killed under memory pressure.
- Do not `rm` in shell commands here; write to fresh directories instead.

## Reporting convention (user request)

Write every finding, insight or general point as a bullet that starts with 🟢 (good / works), 🔴 (bad / fails / problem) or 🟡 (neutral, caveat, unverified, trade-off). Add a short explanation only when the point is not self-evident.

## Source papers

See `literature/SOURCES.md` (authoritative list, URLs, what was verified). 🟢 GINN (arXiv 2402.14009) is the main source for Gray-Scott; Zou et al. (arXiv 2503.06320) for Bratu / 2D PDE. Never clone their repos; fetch single files only.

## Gray-Scott findings (code in `gray_scott/` is the user's and is untouched; `experiments/gs_validation.py` only imports it)

- 🟢 The repo's setup matches GINN App. B.1 (D/N² scaling equals D_v=1.2e-5, D_u=2D_v; SIREN 256/128, w0=3, periodic 64×64 FD).
- 🔴 `pinn train gray_scott.yaml` (default: nz=3, sigma=2, lr 1e-3, no diversity term, 20k its) collapses to the uniform field (contrast 0.09→0.001, final loss ~7e-8); same in all 20+ saved runs without `w_div`. (Corrected 2026-11-06) Exact uniform solution is only (u,v)=(1,0); at F=0.028,k=0.057 (just past a saddle-node, 4(F+k)^2-F=9e-4) the collapsed models sit at a near-solution (u~0.46, v~0.18, residual 2.7e-4, loss 7e-8), which has lower loss than any pattern (1e-5).
- 🔴 Two collapse modes: smooth flattening when the latent spread is large (sigma·sqrt(nz) ≳ 1), and a loss-spike collapse at lr 1e-2 (the notebook value); at the spike the pattern state still had the lower total loss, so it is an optimization instability.
- 🟢 Patterns persist (contrast ~0.11, residual ~1e-5) with a narrow latent distribution (nz=1, sigma=1, or nz=3, sigma=0.5, lr 1e-3).
- 🟡 Those persistent runs have almost no diversity between samples (0.02), and are not steady states (residual 1e-5 vs 5e-9 for time-stepped reference; ~100% change in 1000 Euler steps).
- 🟡 `w_div=5e-4` gives high contrast and diversity (0.5) but residual ~1.5e-3.
- 🔴 Larger `w_grad` (1e-3) or soft clip (1e-2) did not stop the flattening.
- 🟡 Runs with `n_z=8, sigma=1, w_div=5e-4, seed 0` are deterministic: identical metrics in several saved runs and in my rerun.
- 🔴 `outputs/gray_scott/*` saves a checkpoint every `save_freq` iterations: 124 MB per default run (400 files). Use a large `training.save_freq` when running many.

- 🟢 (2026-12-11) nz=0 runs give real labyrinth patterns (contrast 0.10, residual 6e-7, k 5.4); diversity-term patterns die to uniform under time stepping. See `experiments/gs_gallery.py` and results/gs_gallery/index.html.

- 🟢 (2026-12-12) The authors' paper-linked notebook (`gray_scott_PINN_withoutAD.ipynb`, resampled z, nz=1, w0=4) run VERBATIM works with the paper's schedule (lr 1e-3, 20k its): smooth continuous family, residual <=2e-5 for all z in [-3,3]. With the notebook's own lr 1e-2 / 2000 its it collapses in 10/10 seeds. See `experiments/ginn_exact/` and EXPERIMENT_LOG 2026-12-12. Earlier 'continuous latent fails' conclusions came from the repo setup (nz 3, sigma 2, w0 3, u-only grad /32).
- 🟡 (2026-12-12 overnight, seed 0, `experiments/ginn_exact/run_night.py`) In the working config: nz=2 works, nz=3 degrades to stripes (k 2), nz=8 collapses; w0=3 works (k 4.6). Training z only on [-2,-1]u[1,2] leaves the gap invalid (residual 1e-2, junk fields) and gives two different patterns: validity follows the collocation set, no interpolation.

## Gray-Scott: authors' notebook vs this repo (replicated with `experiments/gs_notebook_replica.py`)

- 🟡 The GINN repo has no Gray-Scott weights: its only checkpoint (`checkpoints/GINN-model.pt`) is the geometry model. The GS notebooks hold code and plots, no weights.
- 🔴 Notebook training cell (verbatim): `z = torch.randn(bz, nz)` is drawn ONCE with seed 0 (10 fixed latent codes), lr 1e-2, 1000 iterations, nz=1, `grad_norms /= 64`. This repo resamples z every iteration, lr 1e-3, 20k its, `/32`, nz=3 and sigma=2. So the repo asks for a continuum of solutions; the notebook only 10 patterns.
- 🟢 Replica reproduces the notebook's logged loss order (1.5e-5 vs 1.05e-5 at iteration 1000).
- 🔴 The notebook's 1000-iteration stop hides the collapse: the same run collapses to uniform by ~3000 iterations (lr 1e-2).
- 🟢 Fixed z + lr 1e-3: patterns persist; diversity grows with nz (0.03 / 0.13 / 0.19 for nz 1 / 3 / 8).
- 🔴 But with fixed z the network is only a solution at the trained codes: residual at 32 new codes is 3.5e-3 / 3.9e-2 / 9.6e-2 (nz 1 / 3 / 8) vs ~1e-5 at trained codes.
- 🟡 Resampled z + lr 1e-3 collapses at all tested nz/sigma unless a diversity term (residual then ~1e-3) or a narrow latent spread (little diversity) is used.

## Literature search: continuum latent generators for non-unique PDEs (2026-11-06, 4 quick web searches, not systematic)

- 🟡 No paper found that trains a residual-only generator over a *continuous* latent space for a non-unique PDE and shows it does not collapse. Closest: GINN (arXiv 2402.14009, App. B.1, same method; its public notebook uses 10 fixed codes) and Zou et al. (arXiv 2503.06320, ensembles instead of a latent).
- 🔴 Related collapse reports: sCM-PINN (physics-informed consistency models) reports "coefficient mode collapse" to simple residual-minimizing solutions; GINN says "architecture and initialization are critical" and needs an anti-uniform term.
- 🟡 Other lines: HomPINN / deflation (discrete multiple solutions), multihead latent embeddings of solution families (conditioned on initial conditions), DiffNet (data-free generator, diversity only from conditioning inputs).
- 🟡 Hypothesis (untested): for Gray-Scott the stationary solutions are probably isolated up to translation, so a continuous latent has no continuum of solutions to represent; fixed-code success and fresh-code failure would then be expected, not a bug. A continuum exists only for symmetries (e.g. translations).

## Experiments 1-2 (solution geometry, 2026-11-06; details in `experiments/EXPERIMENT_LOG.md`)

- 🟢 Exp 2 (interpolation between trained fixed codes): nz=3/8 show a residual barrier of ~600x / ~1700x (1e-5 -> 8e-3 / 4e-2); only ~10% of the path stays <1e-4. Distinct trained patterns are isolated points in latent space.
- 🟡 Exp 2, nz=1: no barrier, but neighbouring codes give nearly identical patterns (rel. distance 0.13), so there is no real diversity to interpolate.
- 🟡 Exp 1 (Newton refinement + Jacobian spectrum): inconclusive. Refinement did not converge (rms F 3e-3 -> 1e-4); smallest singular values form a dense continuum (1e-6..2e-4) for PINN and time-stepped patterns alike, no 2-mode translation gap. Patterns have many soft directions; isolation not confirmed or refuted.
- 🔴 My earlier claim "uniform field is an exact solution / trivial global minimum" was wrong (see correction above).

## Experiments 3-4 (latent-radius survey, small-sigma long runs; see `experiments/EXPERIMENT_LOG.md`)

- 🔴 No radial "safe boundary" inside the trained region: saved models are alive at all radii or dead at all radii; in the CLI default run the trained region collapses first and the untrained region (|z| >> sigma*sqrt(nz)) keeps high contrast but has residual 1e-2 (junk). Contrast must always be read with residual.
- 🟢 The valid region (residual < 1e-5) is roughly the region covered by training (2-3 x sigma*sqrt(nz)) in the models that do not collapse.
- 🟢 Small latent spread (nz=3 sigma 0.25/0.5; nz=1 sigma 1) does not collapse in 20k its and reaches residual ~1e-6.
- 🔴 But it is a single-solution generator: diversity 0.003-0.01. Avoiding collapse costs the diversity; hypothesis "non-collapse set = trained latent region" explains validity, not diversity.
- 🟡 The pasted scaling argument ((radius/resolution)^nz cells) is untested.

## Communication style (user request)

The user is a senior researcher with many projects. Default to executive reports: status first (RAG colour), what changed, findings (with 🟢🔴🟡), risks, decisions needed with a recommendation and its cost, next steps. No technical deep dive unless asked. Keep `STATUS.md` current after each work session. The `project-manager` subagent (`.claude/agents/project-manager.md`) produces status reports on request.

## 2D PDE initialization (found 2026-11-23)

- 🔴 `2d_pde/models.py` uses `nn.init.trunc_normal_(w, 0, std)`, which cuts at absolute ±2: nominal std 3 / 1 gives actual std 1.12 / 0.88. Use `experiments/pde2d_validation.py --trunc_rel` to cut at ±2·std (actual 2.6). Corrected 60-net, 6k-iteration run still finds 2 of 10 references, with 26 members unconverged.
- 🔴 (2026-12-06) 500 nets x 30k its on the GPU (`pde2d_validation.py --device cuda`, `run_pde2d_overnight.sh`) still finds only refs 1 and 5 (291/208 at sigma 3, 479/21 at sigma 1). These are the only two fully symmetric references. Size and length are not the cause. The 10 references are complete under the square's symmetry group: orbits {1}, {5}, {2,4,6,8}, {3,7,9,10} (checked 2026-12-06). M=48 is even, so r[M//2,M//2] is off-centre; use the mean of the 4 central points as u(1/2,1/2).
- 🔴 (2026-12-11, recon) Zou's 2D code is public (github.com/ZongrenZou/PINNs_multiple_solutions, `2d_pde/main_2d_case6_high.py`, the run their notebook plots): `trunc_normal_(std=5)` with the default ABSOLUTE +-2 cut (actual std ~1.14), soft boundary penalty (400 boundary points, no hard ansatz), 3000 FIXED collocation points (`data/data_case1.mat`), Adam 1e-3 with x0.1 decay at 20k, 30k its, 500 nets. So our 'truncation fix' moved us AWAY from their code; our hard-BC ansatz and resampled points also differ.
- 🟢 (2026-12-12) Zou's released script run VERBATIM (`experiments/zou_exact/`, n=100 instead of 500, else unchanged) finds 9/10 references raw (98/100 nets <5%); a 2000-start Newton search confirms exactly 10 solutions. So the gap was our setup (hard BC / resampled points / init / net), not the paper.
- 🔴 (2026-12-05) The Bratu "27x error at similar loss" was a normalization artifact (absolute errors equal); removed from the report.
