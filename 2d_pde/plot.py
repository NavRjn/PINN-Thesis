from pathlib import Path
import matplotlib.pyplot as plt

def plot_loss_curves(history, run_dir):
    run_dir = Path(run_dir)
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    iters = sorted(history["obj"].keys())
    loss = [history["obj"][i] for i in iters]

    plt.plot(iters, loss)
    plt.yscale("log")
    plt.xlabel("iter")
    plt.ylabel("loss")
    plt.title("training")
    plt.savefig(fig_dir / "loss.png", dpi=150)
    plt.close()


def plot_numerical_trajectory(history, run_dir):
    import plotly.graph_objects as go

    frames = []
    steps = [h["step"] for h in history]

    for h in history:
        frames.append(go.Frame(
            # CHANGED "v" to "u" here
            data=[go.Heatmap(z=h["u"], colorscale="viridis")],
            name=str(h["step"]),
            layout=go.Layout(annotations=[dict(
                text=f"PDE Residual: {h['loss']:.2e}", x=0.02, y=0.98,
                xref="paper", yref="paper", showarrow=False,
                font=dict(size=14, color="white"), bgcolor="rgba(0,0,0,0.6)"
            )])
        ))

    fig = go.Figure(
        data=frames[0].data,
        layout=go.Layout(
            title="Numerical Solver Evolution (2D PDE)",
            width=600, height=600,
            sliders=[{
                "currentvalue": {"prefix": "Time Step: "},
                "steps": [{"method": "animate", "label": str(s),
                           "args": [[str(s)], {"mode": "immediate", "frame": {"duration": 0}}]} for s in steps]
            }]
        ),
        frames=frames
    )

    run_dir.mkdir(parents=True, exist_ok=True)
    out_path = run_dir / "numerical_evolution.html"
    fig.write_html(str(out_path), auto_open=True)
    print(f"Saved numerical slider to {out_path}")