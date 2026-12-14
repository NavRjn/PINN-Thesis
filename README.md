# Physics-Informed Neural Networks (PINNs) CLI Framework

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.3-ee4c2c)

A modular, extensible Command Line Interface (CLI) framework for training and visualizing Physics-Informed Neural Networks (PINNs). This tool simplifies the process of defining Partial Differential Equation (PDE) problems, managing configurations, orchestrating training runs, and visualizing results.

This framework is designed for both research exploration and robust implementation, providing a structured and extensible system for solving complex physics problems using neural networks.

---

## Repository map

The repository has two layers. The toolkit is the reusable part; `experiments/` is the research done with it for the practical-work report (`literature/overleaf-source/main-2.tex`).

| Layer | Where | What it is |
|---|---|---|
| **Toolkit** | `pinn/` (CLI), `core/` (training loop, `BaseProblemAPI`), `configs/` | Train, visualize, scaffold and benchmark PINN problems from YAML configs. |
| **Problem modules** | `1d_bratu/`, `2d_pde/`, `gray_scott/` (+ `GINN/` SIREN models) | One self-contained plugin per PDE: residual, model, sampler, plots. |
| **Research layer** | `experiments/` | Scripts that reuse the problem modules and add evaluation against reference solutions (Newton/finite differences, time stepping). |
| **Third-party reproductions** | `experiments/zou_exact/`, `experiments/ginn_exact/` | The authors' released script and notebooks, run unchanged or with one recorded change. |

How the layers connect:
- `experiments/bratu_validation.py`, `pde2d_validation.py` and `gs_validation.py` import `1d_bratu.models`, `2d_pde.models` and `gray_scott.{models,problem,utils}`. So "our implementation" in the report is the toolkit's problem code.
- What the research found about the toolkit's own defaults:
  - `pinn train gray_scott.yaml` (nz=3, latent std 2, w0=3) collapses to a near-uniform field. That is documented in the report, Appendix C. The working Gray-Scott setup is the authors' notebook with the paper's schedule (`experiments/ginn_exact/`).
  - `2d_pde` uses an exact boundary ansatz x(1-x)y(1-y)·NN. It shrinks the initial output field ~30x, so ensembles find only the 2 symmetric solutions. Scale the network output (×16) or use a soft boundary penalty to recover the spread (report, Section 4.2).
- Commands and outputs for every number in the report: report Appendix A.

---


## Third-party code (fetch before running `experiments/zou_exact/` or `experiments/ginn_exact/`)

The authors' code is not redistributed here (Zou et al.'s repository has no licence). Fetch the unmodified files at the pinned commits:

```bash
Z=https://raw.githubusercontent.com/ZongrenZou/PINNs_multiple_solutions/780d7b52/2d_pde
for f in main_2d_case6_high.py models.py utils.py; do curl -sLo experiments/zou_exact/$f $Z/$f; done
mkdir -p experiments/zou_exact/data && curl -sLo experiments/zou_exact/data/data_case1.mat $Z/data/data_case1.mat
G=https://raw.githubusercontent.com/ml-jku/GINNs-Geometry-informed-Neural-Networks/25a56faf
mkdir -p experiments/ginn_exact/models && touch experiments/ginn_exact/models/__init__.py
for f in NN.py siren.py; do curl -sLo experiments/ginn_exact/models/$f $G/models/$f; done
for f in gray_scott_PINN_withoutAD.ipynb gray_scott_PINN.ipynb; do curl -sLo experiments/ginn_exact/$f $G/notebooks/PINN/gray_scott/$f; done
```

## Reproducing the report

Commands are run from the repository root; script paths are relative to `experiments/` (e.g. `python experiments/pde2d_newton.py`). GPU runs use the conda env from `requirements.yaml` with `--device cuda` and `KMP_DUPLICATE_LIB_OK=TRUE`. Report: `literature/overleaf-source/main-2.tex`.

| Experiment | Command | Output |
|---|---|---|
| Bratu sigma sweep (seeds 0-4) | `bratu_validation.py --n 50 --stds 0.5 1 2 3 --iters 5000 --seed <s>` | `results/summary_lam1.0_it5000_seed<s>.json` |
| Bratu, 400 nets (seed 11) | `bratu_validation.py --n 400 --stds 1 --iters 20000 --seed 11` | `results/bratu_big.log` |
| Bratu long runs (seed 0) | `bratu_validation.py --n 50 --stds 2 3 --iters 20000` | `results/summary_lam1.0_it20000_seed0.json` |
| Bratu lambda sweep (seed 0) | `bratu_validation.py --n 50 --stds 2 --lam <L>` | `results/summary_lam<L>_it5000_seed0.json`; all numbers: `make_report_assets.py` |
| 2D references, 2000 starts | `pde2d_newton.py --search 2000` | `results/pde2d_fd_search2000.json` |
| 2D, our ensembles (500 nets, seed 0) | `pde2d_validation.py --n 500 --std {1,3` -iters 30000 -trunc_rel -n_domain 1000 -device cuda} | `results/summary_2d_n500_std*_rel_it30000_seed0.json` |
| 2D, released script (100 nets) | `zou_exact/run_zou.py --n 100 --tag zou_n100`; `zou_exact/eval_zou.py --tag zou_n100` | `zou_exact/runs/zou_n100/eval.json` |
| 2D, init-basin proxy (CPU) | `zou_exact/init_basins.py` | `zou_exact/runs/init_basins.json` |
| 2D, ablation (one change at a time) | `zou_exact/run_zou.py --n 100 --variant {hardbc,hardbc16,resample`} (queue: `night1213/run_queue.py`) | `zou_exact/runs/zou_n100_{hardbc,hardbc16,resample`/} |
| GS Notebook A, own settings (seeds 0-9) | `bash ginn_exact/run_seeds.sh 0 9 2000` | `ginn_exact/results/exact_seed*_it2000/` |
| GS Notebook A, lr 1e-3, 2000 its (seed 0) | `ginn_exact/run_notebook.py --seed 0 --iters 2000 --lr 1e-3` | `.../exact_seed0_it2000_lr1e-3/` |
| GS Notebook A, paper schedule (seed 0) | `ginn_exact/run_notebook.py --seed 0 --iters 20000 --lr 1e-3 --tag paper` | `.../paper_seed0_it20000_lr1e-3/` |
| GS Notebook B (seed 0) | `ginn_exact/run_notebook.py --nb PINN --seed 0` | `.../PINN_exact_seed0_it1000/` |
| GS latent dim. (seed 0; nz=3 also seed 1), w0=3 | `ginn_exact/run_night.py --tag G2_nz{2,3,8` -nz {2,3,8}}; `--tag F3_nz3_seed1 --nz 3 --seed 1`; `--tag W0_3 --w0 3.0`; nz=1: `--tag P_reeval --iters 0 --load <paper model.pt>` | `ginn_exact/results/night/<tag>/` |
| GS sampled sets (seed 0; gap 2: seeds 0-2) | `ginn_exact/run_night.py --zsample uniform:-2:2:0` (continuous), `uniform:-2:2:1` (gap 2), `uniform:-4:4:3` (wide), `uniform:-2:2:0.25` (gap 0.5) | `.../night/{E2_full_m2_2,E1_gap1,F1_E1_seed1,F1_E1_seed2,E3_gap3,F2_gap025`/} |
| GS gap analysis and relaxation (CPU) | `ginn_exact/analyze_followup.py` | `.../night/followup_analysis.json` |
| GS Notebook A, lr 1e-2 with its learning-rate drop (seeds 0-9) | `ginn_exact/run_night.py --lr 1e-2 --iters 2000 --lr_drop --seed <s>` | `.../night/GA_lrdrop_s<s>/` |
| GS fine relaxation scan (CPU) | `run_night.py --tag GB_E2_fine --load <E2 model.pt> --dense=-0.5:0.5:201 --f32`; `ginn_exact/gb_fine_relax.py` | `.../night/GB_E2_fine/` |
| GS nz=0, initial configuration | `gs_gallery.py`; `gs_validation.py` | `results/gs_gallery/` |
| Figures (CPU) | `make_report_assets.py`; `make_rewrite_figures.py` | `literature/overleaf-source/figures/` |
| 2D, frozen-copy amplitude test | `zou_exact/run_zou.py --n 100 --variant hardbc_off16 --tag zou_n100_hardbc_off16` (queue: `day1213/run_queue2.py`) | `zou_exact/runs/zou_n100_hardbc_off16/` |
| Bratu initial amplitude (5 seeds) | `bratu_amplitude.py --variant {ansatz,x4,off4,soft} --stds <s> --seeds 0 1 2 3 4` (`day1213/run_bratu.sh`) | `results/bratu_amplitude/` |
| GS seeds (paper schedule, nz) | `ginn_exact/run_night.py --tag P_seed<s> --seed <s>`; `--tag G2_nz<k>_seed<s> --nz <k> --seed <s>` | `ginn_exact/results/night/<tag>/` |
| Amplitude figure | `make_amplitude_figure.py` | `results/amplitude_points.json`, `figures/amplitude_mechanism.png` |

---

## Key Features

- **CLI-first workflow (Typer-based)**  
  Unified command-line interface for training, visualization, and problem generation.

- **Modular Problem API**  
  Add new PDEs by generating a self-contained problem module via CLI.

- **Automated Training Pipelines**  
  Standardized PyTorch training loop with reproducibility via YAML configs.

- **Unified Visualization System**  
  Cross-problem visualization through a shared API with fallback legacy support.

- **Scaffold Generator**  
  Quickly generate new PDE problem templates.

---

## CLI Usage (Recommended)

After installation (`pip install -e .`), use the `pinn` command:

### Train a model
```bash
pinn train gray_scott.yaml
````

### Visualize latest run

```bash
pinn viz gray_scott --last
```

### Visualize a specific run

```bash
pinn viz gray_scott 20240501_120000
```

### Create a new PDE problem

```bash
pinn add my_new_pde
```

---

## Implemented Problems

### 1. 1D Bratu Problem (`1d_bratu`)

A classical nonlinear boundary value problem.

* **Equation:**
  $u_{xx} + \lambda e^u = 0$

Based on standard PINN benchmark formulations (Karniadakis et al.).

More info: `1d_bratu/README.md`

---

### 2. 2D Gray-Scott System (`gray_scott`)

A reaction–diffusion system exhibiting complex pattern formation.

* **Equations:**

  * $u_t = D_u \Delta u - uv^2 + F(1-u)$
  * $v_t = D_v \Delta v + uv^2 - (F+k)v$

Demonstrates spatiotemporal pattern learning in PINNs.

More info: `gray_scott/README.md`

---

### Built-in visualization

Latent-space interpolation example:

[https://github.com/user-attachments/assets/3c78b78c-f648-4df7-b893-ed92796d3920](https://github.com/user-attachments/assets/3c78b78c-f648-4df7-b893-ed92796d3920)

---

## Installation

This project uses Conda for environment management and is installed as a Python package.

### 1. Clone repository

```bash
git clone https://github.com/yourusername/PINN-Thesis.git
cd PINN-Thesis
```

### 2. Create environment

```bash
conda env create -f requirements.yaml
conda activate ginn_o_311_gpu
```

### 3. Install framework (required for CLI)

```bash
pip install -e .
```

This enables the `pinn` command globally inside the environment.

---

## Project Structure

```text
PINN-Thesis/
├── pinn/                 # CLI package (Typer-based)
│   ├── cli.py
│   └── commands/
│
├── core/                 # Training + visualization engine
├── configs/              # YAML experiment configs
├── templates/            # Problem scaffolding system
├── outputs/              # Saved runs, checkpoints, results
│
├── gray_scott/          # Example PDE (optional)
├── 1d_bratu/            # Example PDE (optional)
│
├── pyproject.toml
├── README.md
└── API_GUIDE.md
```

---

## Extensibility

This framework is based on runtime-extensible PDE "plugins".

### Create a new problem

```bash
pinn add my_new_pde
```

This generates:

```text
my_new_pde/
├── api.py        # Required API for training & visualization
├── problem.py    # PDE definition and loss functions
├── config.yaml   # Default configuration
├── README.md
└── __init__.py
```

### How it works

* Problems are discovered at runtime (not installed via pip)
* Each problem exposes an `API` class in `api.py`
* The CLI dynamically imports the module when needed

---

## Design Philosophy

* Framework is stable
* Problems are dynamic plugins
* Everything is reproducible via YAML configs
* CLI is the single entry point

---
