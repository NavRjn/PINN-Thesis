"""Side-by-side Plotly slider over z for overnight nz=1 runs (style of gray_scott/plot.py analyze_latent_space).
Reads results/night/<tag>/dense_fields.npz + summary.json (no model needed). Writes results/night/z_slider_<name>.html.
Usage: python experiments/ginn_exact/z_slider.py --tags E2_full_m2_2 E1_gap1 E3_gap3 --name gap_vs_continuous [--field v]
"""
import argparse, json
from pathlib import Path
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

NIGHT = Path(__file__).parent / "results" / "night"
TRAINED = {"E2_full_m2_2": [(-2, 2)], "E1_gap1": [(-2, -1), (1, 2)], "E3_gap3": [(-4, -3), (3, 4)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--field", default="v")
    ap.add_argument("--stride", type=int, default=2)
    a = ap.parse_args()
    D = {t: np.load(NIGHT / t / "dense_fields.npz") for t in a.tags}
    R = {t: np.array(json.load(open(NIGHT / t / "summary.json"))["dense"]["residual"]) for t in a.tags}
    z = D[a.tags[0]]["z"]
    idx = list(range(0, len(z), a.stride))
    lo = min(float(D[t][a.field].min()) for t in a.tags); hi = max(float(D[t][a.field].max()) for t in a.tags)

    def heat(t, i, k):
        return go.Heatmap(z=np.round(D[t][a.field][i].astype(np.float32), 3), colorscale="Viridis", zmin=lo, zmax=hi,
                          showscale=(k == len(a.tags) - 1))

    def note(t, i, k):
        tr = any(l <= z[i] <= h for l, h in TRAINED.get(t, [(-np.inf, np.inf)]))
        return dict(text=f"residual {R[t][i]:.1e}<br>{'TRAINED z' if tr else 'untrained z'}", showarrow=False,
                    xref=f"x{k + 1 if k else ''} domain", yref="paper", x=0.5, y=-0.08, font=dict(size=13, color="green" if tr else "crimson"))

    fig = make_subplots(1, len(a.tags), subplot_titles=[f"{t}  (trained: {TRAINED.get(t, '?')})" for t in a.tags], horizontal_spacing=0.03)
    for k, t in enumerate(a.tags):
        fig.add_trace(heat(t, idx[0], k), 1, k + 1)
    frames = [go.Frame(data=[heat(t, i, k) for k, t in enumerate(a.tags)], name=str(i),
                       traces=list(range(len(a.tags))), layout=go.Layout(annotations=[note(t, i, k) for k, t in enumerate(a.tags)]))
              for i in idx]
    fig.frames = frames
    fig.update_layout(title=f"Gray-Scott generator, field {a.field} vs latent z (same colour scale)", width=420 * len(a.tags), height=560,
                      annotations=[note(t, idx[0], k) for k, t in enumerate(a.tags)],
                      sliders=[{"active": 0, "currentvalue": {"prefix": "z = "}, "pad": {"t": 50},
                                "steps": [{"method": "animate", "label": f"{z[i]:.2f}",
                                           "args": [[str(i)], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}, "transition": {"duration": 0}}]}
                                          for i in idx]}])
    for k in range(len(a.tags)):
        fig.update_xaxes(showticklabels=False, row=1, col=k + 1); fig.update_yaxes(showticklabels=False, scaleanchor=f"x{k + 1 if k else ''}", row=1, col=k + 1)
    out = NIGHT / f"z_slider_{a.name}.html"
    fig.write_html(out, include_plotlyjs=True)
    print(out, round(out.stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
