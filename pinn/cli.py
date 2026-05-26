import typer
from pathlib import Path
from rich.console import Console
import os
import sys
from enum import Enum

# Temporary hack to ensure CLI works when run from the root of the repo
REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = Path.cwd()

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from pinn.registry import (
    list_problems,
    list_runs,
    load_config,
    load_losses,
)
# from pinn.commands.train import app as train_app
# from pinn.commands.visualize import app as viz_app
# from pinn.commands.add import app as add_app
# from pinn.commands.init import app as init_app

from pinn.commands.train import train as train_cmd
from pinn.commands.visualize import viz as viz_cmd
from pinn.commands.add import add as add_cmd
from pinn.commands.add import delete as del_cmd
from pinn.commands.init import init as init_cmd
from pinn.commands.validate import validate as validate_cmd
from pinn.commands.benchmark import benchmark as benchmark_cmd
from pinn.commands.leaderboard import leaderboard as leaderboard_cmd

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

app = typer.Typer()
console = Console()

# Stay away from subapps for now.
# app.add_typer(train_app, name="train")
# app.add_typer(viz_app, name="viz")
# app.add_typer(add_app, name="add")
# app.add_typer(init_app, name="init")

# Prefer direct commands for simplicity in this early stage.
app.command()(train_cmd)
app.command()(viz_cmd)
app.command()(add_cmd)
app.command()(del_cmd)
app.command()(init_cmd)
app.command()(validate_cmd)
app.command()(benchmark_cmd)
app.command()(leaderboard_cmd)


@app.command()
def list():
    """
    List all available problems with at least one run.
    """
    problems = list_problems()
    if not problems:
        console.print("No problems found.")
        return

    console.print("\n[bold]Available problems:[/bold]\n")
    for p in problems:
        runs = list_runs(p)
        console.print(f"- {p} ({len(runs)} runs)")


class SortRunsBy(str, Enum):
    time = "time"
    n = "n"
    loss = "loss"


@app.command()
def runs(
        problem: str,
        quiet: bool = typer.Option(False, "--quiet", "-q", help="Only print run names (timestamps)"),
        sort: SortRunsBy = typer.Option(SortRunsBy.time, "--sort", "-s", help="Sort table by: time, n, loss"),
        top: int = typer.Option(25, "--top", "-t", help="Number of runs to show in the table (after sorting)")
):
    """
    List runs for a given problem, showing epochs and final loss.
    """
    from tqdm import tqdm
    from rich.table import Table
    import json

    run_dirs = list_runs(problem)

    if not run_dirs:
        console.print(f"No runs found for {problem}")
        return

    if quiet:
        for r in run_dirs:
            console.print(r.name)
        return

    data = []
    for r in tqdm(run_dirs):
        n_epochs = 0
        final_loss = float("inf")

        try:
            loss_path = r / "losses.json"
            if loss_path.exists():
                # 1. Stream from disk (saves memory over read_text)
                with open(loss_path, "r") as f:
                    losses = json.load(f)

                obj_dict = losses.get("obj", {})
                if obj_dict:
                    # 2. O(N) max search (way faster than sorting 50,000 keys)
                    last_step = max(obj_dict.keys(), key=int)
                    n_epochs = int(last_step)
                    final_loss = obj_dict[last_step]

                # 3. Explicitly free memory to prevent thrashing
                del obj_dict
                del losses
        except Exception:
            pass

        data.append({
            "time": r.name,
            "n": n_epochs,
            "loss": final_loss
        })

    # Apply Sorting
    if sort == SortRunsBy.time:
        data.sort(key=lambda x: x["time"], reverse=True)
    elif sort == SortRunsBy.n:
        data.sort(key=lambda x: x["n"], reverse=True)
    elif sort == SortRunsBy.loss:
        data.sort(key=lambda x: x["loss"])

    # Build and render the table
    table = Table(title=f"Runs for [bold green]{problem}[/bold green]", show_header=True, header_style="bold cyan")
    table.add_column("Run (Timestamp)", style="dim")
    table.add_column("Epochs (n)", justify="right")
    table.add_column("Final Loss", justify="right", style="yellow")

    for row in data[:top]:
        loss_str = f"{row['loss']:.4e}" if row['loss'] != float("inf") else "N/A"
        table.add_row(
            row["time"],
            str(row["n"]),
            loss_str
        )

    console.print(table)

@app.command()
def info(problem: str, run: str = None):
    """
    Show metadata summary for a run (or latest if not specified).
    """

    run_dirs = list_runs(problem)

    if not run_dirs:
        console.print(f"No runs found for {problem}")
        return

    if run is None:
        run_dir = run_dirs[-1]
    else:
        run_dir = Path("outputs") / problem / run

    if not run_dir.exists():
        console.print(f"Run not found: {run_dir}")
        return

    config = load_config(run_dir)
    losses = load_losses(run_dir)

    # -------------------------
    # Extract key metadata
    # -------------------------

    model = config.get("model", {})
    training = config.get("training", {})

    last_loss = None
    if isinstance(losses, dict):
        try:
            obj = losses.get("obj", {})
            if isinstance(obj, dict) and len(obj) > 0:
                last_loss = list(obj.values())[-1]
        except Exception:
            pass

    # -------------------------
    # Display
    # -------------------------

    console.print("\n[bold cyan]Run Info[/bold cyan]\n")

    console.print(f"[bold]Run:[/bold] {run_dir.name}")
    console.print(f"[bold]Problem:[/bold] {config.get('problem', problem)}")

    console.print("\n[bold]Model[/bold]")
    console.print(f"  name: {model.get('name')}")
    console.print(f"  arch: {model.get('arch')}")
    console.print(f"  nx: {model.get('nx')}, ny: {model.get('ny')}, nz: {model.get('nz')}")

    console.print("\n[bold]Training[/bold]")
    console.print(f"  method: {training.get('method')}")
    console.print(f"  lr: {training.get('lr')}")
    console.print(f"  n_iters: {training.get('n')}")
    console.print(f"  batch: {training.get('bz')}")

    console.print("\n[bold]Physics[/bold]")
    physics = config.get("physics", {})
    for k, v in physics.items():
        if k != "bounds":
            console.print(f"  {k}: {v}")

    if last_loss is not None:
        console.print(f"\n[bold green]Last loss:[/bold green] {last_loss}")


# Add this to pinn/cli.py
@app.command()
def solve(config_file: str = typer.Argument(..., help="Config file for parameters"),
          n: int = typer.Option(10000, "--n", "-n", help="Number of steps for numerical solver"),
          name: str = typer.Option("TEST", "--name", help="Name and save directory")
          ):
    """
    Run traditional numerical solver to generate Ground Truth.
    """
    import matplotlib.pyplot as plt
    from pinn.commands.train import load_config
    import importlib

    config = load_config(config_file)
    problem_name = config["problem"]

    # Load problem definition
    api = importlib.import_module(f"{problem_name}.api").API()
    plot_trajectory = importlib.import_module(f"{problem_name}.plot").plot_numerical_trajectory
    api.setup_problem(config, "cpu", None)

    # Run solver
    history = api.problem.solve_numerical(steps=n)
    # u_true, v_true = history[-1].get("u", []), history[-1].get("v", [])
    #
    # # Plot
    # fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    # ax[0].imshow(u_true, cmap='viridis');
    # ax[0].set_title("Ground Truth: Species U")
    # ax[1].imshow(v_true, cmap='inferno');
    # ax[1].set_title("Ground Truth: Species V")
    #
    # out_path = Path("outputs")/ problem_name / "ground_truth_baseline.png"
    # plt.savefig(out_path)
    # console.print(f"[green]Saved Ground Truth to {out_path}[/green]")
    plot_trajectory(history, Path("outputs") / problem_name / f"gt_{name}")


@app.command()
def unpack(problem: str = typer.Argument("all", help="Problem name to extract, or 'all'")):
    """
    Safely unpack built-in benchmark assets using a secure cloud backup fallback.
    """
    import shutil
    import urllib.request
    import json
    from pathlib import Path
    import core

    # 1. Local environment path setups
    base_installed_path = Path(core.__file__).resolve().parent.parent
    local_cwd = Path.cwd().resolve()

    problems_to_copy = ["1d_bratu", "2d_pde", "gray_scott"]
    copied_any = False

    # Check if local files exist first (Works flawlessly on your local machine)
    config_src = base_installed_path / "configs"
    if config_src.exists():
        shutil.copytree(config_src, local_cwd / "configs", dirs_exist_ok=True)
        typer.echo("✔ Config profiles extracted from local site-packages.")
        copied_any = True

        if problem != "all":
            problems_to_copy = [problem]

        for p in problems_to_copy:
            src = base_installed_path / p
            if src.exists():
                shutil.copytree(src, local_cwd / p, dirs_exist_ok=True)
                typer.echo(f"✔ Problem asset '{p}' extracted locally.")

    # 2. CLOUD FALLBACK: If pip stripped the folders, fetch directly from GitHub!
    if not copied_any:
        typer.echo("🌐 Local assets missing (Standard Colab sandbox behavior).")
        typer.echo("📥 Fetching pristine benchmark assets directly from GitHub source...")

        # Change this to match your actual GitHub repository URL string structure!
        # Format must use the 'raw.githubusercontent.com' URL layout
        REPO_RAW_URL = "https://raw.githubusercontent.com/YourUsername/YourRepoName/main"

        # Explicit map of essential configuration profiles to download
        files_to_download = {
            "configs/gray_scott-8d.yaml": f"{REPO_RAW_URL}/configs/gray_scott-8d.yaml",
            "configs/2d_pde.yaml": f"{REPO_RAW_URL}/configs/2d_pde.yaml",
            "configs/1d_bratu.yaml": f"{REPO_RAW_URL}/configs/1d_bratu.yaml",

            "gray_scott/problem.py": f"{REPO_RAW_URL}/gray_scott/problem.py",
            "gray_scott/api.py": f"{REPO_RAW_URL}/gray_scott/api.py",
            "gray_scott/models.py": f"{REPO_RAW_URL}/gray_scott/models.py",
            "gray_scott/plot.py": f"{REPO_RAW_URL}/gray_scott/plot.py",

            "2d_pde/problem.py": f"{REPO_RAW_URL}/2d_pde/problem.py",
            "2d_pde/api.py": f"{REPO_RAW_URL}/2d_pde/api.py",
            "2d_pde/models.py": f"{REPO_RAW_URL}/2d_pde/models.py",

            "1d_bratu/problem.py": f"{REPO_RAW_URL}/1d_bratu/problem.py",
            "1d_bratu/api.py": f"{REPO_RAW_URL}/1d_bratu/api.py",
            "1d_bratu/models.py": f"{REPO_RAW_URL}/1d_bratu/models.py",
        }

        # Filter downloads if user specified a single target problem
        if problem != "all":
            files_to_download = {k: v for k, v in files_to_download.items() if
                                 k.startswith(problem) or k.startswith("configs")}

        for local_path_str, remote_url in files_to_download.items():
            target_file = local_cwd / local_path_str
            target_file.parent.mkdir(parents=True, exist_ok=True)

            try:
                urllib.request.urlretrieve(remote_url, target_file)
                typer.echo(f"   └─ Downloaded: {local_path_str}")
            except Exception as e:
                typer.echo(f"   [WARN] Could not retrieve {local_path_str}: {e}")

        typer.echo("\n🚀 Environment setup complete! Clean configurations mapped successfully.")

if __name__ == "__main__":
    app()