import typer
import json
import numpy as np
from pathlib import Path
from datetime import datetime

from pinn.commands.train import train_from_config, deep_update
from core.utils import get_logger

app = typer.Typer()
logger = get_logger()


def get_git_hash():
    import subprocess

    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL
        ).decode("ascii").strip()
    except Exception:
        return "untracked"


def benchmark(
        config: str = typer.Argument(..., help="Path to config file"),
        runs: int = typer.Option(5, "--runs", "-n", help="Number of seeds to run"),
        target_metric: str = typer.Option("obj", "--metric", help="The metric key to average")
):
    """
    Run training multiple times across different random seeds to establish statistical significance.
    """
    typer.echo(f"🧪 Starting Benchmark Suite for {config} ({runs} runs)")

    # 1. Setup Benchmark Directory
    import yaml
    from tqdm import tqdm
    config_path = Path("configs") / config if not str(config).startswith("configs/") else Path(config)
    with open(config_path, "r") as f:
        problem_name = yaml.safe_load(f).get("problem")

    bench_id = datetime.now().strftime("benchmark_%Y%m%d_%H%M%S")
    bench_dir = Path("outputs") / problem_name / bench_id
    bench_dir.mkdir(parents=True, exist_ok=True)

    results = []

    # 2. Execution Loop
    for i in tqdm(range(runs)):
        seed = 42 + i * 100  # Deterministic but varied seeds
        typer.echo(f"\n--- Benchmark Run {i + 1}/{runs} | Seed: {seed} ---")

        # Override seed and disable WandB to prevent cluttering your dashboard
        overrides = {
            "training": {"seed": seed},
            "tracking": {"enabled": False}
        }

        run_dir = bench_dir / f"run_seed_{seed}"

        try:
            # We assume train_from_config returns the final history dictionary
            # You will need to add `return history` to the end of train_from_config!
            history = train_from_config(config, overrides, run_dir_override=run_dir)

            # Extract final metric
            final_val = list(history[target_metric].values())[-1]
            results.append({"seed": seed, "value": final_val})
            typer.echo(f"Run {i + 1} completed. {target_metric}: {final_val:.4e}")

        except Exception as e:
            typer.echo(f"❌ Run {i + 1} failed: {e}")

    # 3. Aggregation & Reporting
    if not results:
        typer.echo("❌ All benchmark runs failed.")
        raise typer.Exit(code=1)

    values = [r["value"] for r in results]
    mean_val = np.mean(values)
    std_val = np.std(values)

    report = {
        "config": config,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "git_hash": get_git_hash(),
        "runs": runs,
        "metric": target_metric,
        "mean": float(mean_val),
        "std": float(std_val),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "individual_runs": results
    }

    (bench_dir / "report.json").write_text(json.dumps(report, indent=4))

    typer.echo("\n📊 Benchmark Complete!")
    typer.echo(f"Metric: {target_metric}")
    typer.echo(f"Mean ± Std: {mean_val:.4e} ± {std_val:.4e}")
    typer.echo(f"Report saved to: {bench_dir / 'report.json'}")