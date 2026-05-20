import typer
import json
from pathlib import Path
from rich.console import Console
from rich.table import Table

app = typer.Typer()
console = Console()

def leaderboard(
        problem: str = typer.Argument(..., help="The problem name (folder) to analyze"),
        metric: str = typer.Option("obj", "--metric", "-m", help="The metric to rank by"),
        top: int = typer.Option(10, "--top", help="Number of results to display")
):
    """
    Compare multiple benchmark reports for a specific problem in a ranked leaderboard.
    """
    base_dir = Path("outputs") / problem
    if not base_dir.exists():
        console.print(f"[red]Error:[/red] No outputs found for problem '{problem}'")
        raise typer.Exit(code=1)

    reports = []

    # 1. Sweep all benchmark directories for report.json
    for bench_dir in base_dir.glob("benchmark_*"):
        report_path = bench_dir / "report.json"
        if report_path.exists():
            try:
                with open(report_path, "r") as f:
                    data = json.load(f)

                # Only include reports that tracked our target metric
                if data.get("metric") == metric:
                    reports.append(data)
            except Exception:
                continue

    if not reports:
        console.print(f"[yellow]No benchmark reports found tracking the metric '{metric}' for '{problem}'.[/yellow]")
        raise typer.Exit()

    # 2. Sort by mean value (ascending, assuming lower loss is better)
    # If a metric should be descending (like accuracy), you can add a reverse=True logic later
    reports.sort(key=lambda x: x.get("mean", float("inf")))

    # 3. Build the Rich Table
    table = Table(title=f"🏆 PINN Leaderboard: {problem} | Metric: {metric}", show_header=True, header_style="bold cyan")

    table.add_column("Rank", justify="center")
    table.add_column("Config", style="green")
    table.add_column("Mean ± Std", justify="right", style="yellow")
    table.add_column("Min", justify="right")
    table.add_column("Runs")
    table.add_column("Git Hash", style="blue")
    table.add_column("Date", style="dim")

    for i, rep in enumerate(reports[:top]):
        rank = f"{i + 1}"
        config = rep.get("config", "unknown")
        mean_std = f"{rep.get('mean'):.3e} ± {rep.get('std'):.2e}"
        min_val = f"{rep.get('min'):.3e}"
        runs = str(rep.get("runs", "?"))
        git_hash = rep.get("git_hash", "unknown")
        date = rep.get("timestamp", "unknown").split(" ")[0]  # Just the date part

        table.add_row(rank, config, mean_std, min_val, runs, git_hash, date)

    console.print(table)


if __name__ == "__main__":
    app()