import typer
import tempfile
import yaml
from pathlib import Path

from pinn.commands.train import train_from_config, parse_set, deep_update
from pinn.commands.visualize import visualize_run

app = typer.Typer()


@app.callback(invoke_without_command=True)
def validate(
        config: str = typer.Argument(..., help="Path to config file relative to configs/"),
        override_set: list[str] = typer.Option(None, "--set", "-s")
):
    """
    Dry-run a problem for 3 iterations (and its visualization) to catch tensor shape and memory errors.
    Does not pollute the outputs directory.
    """
    typer.echo("🔍 Validating PDE Training and Visualization...")

    # 1. Load config to find the problem name
    config_path = Path("configs") / config if not str(config).startswith("configs/") else Path(config)
    with open(config_path, "r") as f:
        problem_name = yaml.safe_load(f).get("problem")

    # 2. Setup fast overrides
    overrides = parse_set(override_set) if override_set else {}
    val_overrides = {
        "training": {
            "n": 3,
            "save_freq": 1  # Force an immediate save so viz has a checkpoint
        },
        "tracking": {
            "enabled": False
        }
    }
    overrides = deep_update(overrides, val_overrides)

    # 3. Execute in an ephemeral directory
    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            typer.echo(f"⏳ Running training dry-run (3 steps) for {problem_name}...")
            train_from_config(config, overrides, run_dir_override=tmpdir)

            typer.echo("⏳ Running visualization dry-run...")
            # Keep viz lightweight for validation
            viz_overrides = {"num_steps": 2, "n": 10, "ckpt_type": "final"}
            visualize_run(problem_name, Path(tmpdir), viz_overrides)

            typer.echo("✅ Validation passed! Training and Visualization flow correctly.")
        except Exception as e:
            typer.echo(f"❌ Validation failed! Error:\n{e}")
            raise typer.Exit(code=1)


if __name__ == "__main__":
    app()