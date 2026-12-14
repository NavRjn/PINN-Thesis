"""Combined amplitude figure (day 2026-12-13; axes fixed in experiments/day1213/PREDICTIONS.md before results):
x = median RMS of the initial output field / RMS of the far solution(s); y = share of networks ending on a far solution.
Bratu: far = analytic upper branch (lambda=1); y = upper-branch share (5 ensembles x 50 nets, 5000 its).
2D:    far = references other than 1 and 5;    y = share ending (raw, <5%) at a reference other than 1 and 5.
Output: experiments/results/amplitude_points.json, literature/overleaf-source/figures/amplitude_mechanism.png
"""
import glob, json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

E = Path(__file__).resolve().parent; ROOT = E.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(E))
import pde2d_newton as PN
from bratu_validation import thetas, analytic
from importlib import import_module

pts = []
# ---- Bratu
xs = np.linspace(0, 1, 401)
far_b = float(np.sqrt((max((analytic(xs, 1.0, t) for t in thetas(1.0)), key=lambda r: r.max()) ** 2).mean()))
for std in (0.5, 1.0, 2.0, 3.0):  # existing ansatz runs (report Table): upper share from summaries, init RMS from --init_only
    up = [json.load(open(E / "results" / f"summary_lam1.0_it5000_seed{s}.json"))[str(std)] for s in range(5)]
    rms = [json.load(open(E / "results" / "bratu_amplitude" / f"ansatz_std{std}_seed{s}_it5000_init.json"))["init_rms_median"] for s in range(5)]
    pts.append(dict(problem="Bratu", label=f"ansatz, $\\sigma$={std:g}", init_rms=float(np.mean(rms)),
                    y=float(np.mean([u["branch1"] / u["n"] for u in up])), failed=float(np.mean([u["failures"] / u["n"] for u in up]))))
for v in ("x4", "off4", "soft"):
    for std in (0.5, 1.0):
        fs = sorted(glob.glob(str(E / "results" / "bratu_amplitude" / f"{v}_std{std}_seed[0-4]_it5000.json")))
        if not fs:
            continue
        R = [json.load(open(f)) for f in fs]
        pts.append(dict(problem="Bratu", label=f"{v}, $\\sigma$={std:g}", init_rms=float(np.mean([r["init_rms_median"] for r in R])),
                        y=float(np.mean([r["upper_frac"] for r in R])), failed=float(np.mean([r["failures"] / r["n"] for r in R])),
                        n_ens=len(R)))
# ---- 2D
refs = np.load(E / "results" / "pde2d_fd_references.npz")["refs"]
far_2 = float(np.mean([np.sqrt((refs[i] ** 2).mean()) for i in range(len(refs)) if i not in (0, 4)]))
ib = json.load(open(E / "zou_exact" / "runs" / "init_basins.json"))
init_zou = {k: v["rms_amp_median"] for k, v in ib.items() if isinstance(v, dict) and "rms_amp_median" in v}
amp = {"verbatim": "raw", "resample": "raw", "hardbc": "hardbc", "hardbc16": "hardbc16", "hardbc_off16": "hardbc16"}
for v, tag in (("verbatim", "zou_n100"), ("hardbc", "zou_n100_hardbc"), ("hardbc16", "zou_n100_hardbc16"),
               ("resample", "zou_n100_resample"), ("hardbc_off16", "zou_n100_hardbc_off16c")):  # c = --precompute rerun (plain run killed, too slow)
    p = E / "zou_exact" / "runs" / tag / "eval.json"
    if not p.exists():
        continue
    e = json.load(open(p)); f = e["found_raw_lt5pct"]
    pts.append(dict(problem="2D", label=f"Zou script, {v}", init_rms=init_zou[amp[v]],
                    y=(e["n_nets"] - f[0] - f[4] - e["unconverged_raw"]) / e["n_nets"], failed=e["unconverged_raw"] / e["n_nets"]))
models2d = import_module("2d_pde.models")
x = torch.tensor(PN.X.reshape(-1, 1), dtype=torch.float32); y = torch.tensor(PN.Y.reshape(-1, 1), dtype=torch.float32)
for std in (1.0, 3.0):  # our ensembles (500 nets, 30k its, cut at +-2 sigma): init RMS from fresh draws with the same init
    torch.manual_seed(0)
    m = models2d.PNN2D(2, 1, units=50, n=100, std=std)
    for prm in m.parameters():
        torch.nn.init.trunc_normal_(prm, mean=0, std=std, a=-2 * std, b=2 * std)
    with torch.no_grad():
        U = ((x * (1 - x) * y * (1 - y))[None] * m(x, y)).numpy()[:, :, 0]
    s = json.load(open(E / "results" / f"summary_2d_n500_std{std}_rel_it30000_seed0.json"))
    pb = s["per_branch_recovered"]
    pts.append(dict(problem="2D", label=f"ours, $\\sigma$={std:g}", init_rms=float(np.median(np.sqrt((U ** 2).mean(1)))),
                    y=(sum(pb) - pb[0] - pb[4]) / s["n"], failed=1 - s["success_rate"]))
for p in pts:
    p["x"] = p["init_rms"] / (far_b if p["problem"] == "Bratu" else far_2)
json.dump(dict(far_rms_bratu=far_b, far_rms_2d=far_2, points=pts), open(E / "results" / "amplitude_points.json", "w"), indent=1)

fig, ax = plt.subplots(figsize=(6.2, 3.6))
placed = []
OFFSETS = {"x4, $\\sigma$=0.5": (4, -8), "off4, $\\sigma$=0.5": (4, 3), "x4, $\\sigma$=1": (4, 4), "off4, $\\sigma$=1": (4, -9),
           "ansatz, $\\sigma$=0.5": (4, 6), "ours, $\\sigma$=1": (-4, -11), "Zou script, hardbc": (6, -10), "Zou script, hardbc_off16": (6, 3)}
for prob, c, mk in (("Bratu", "C0", "o"), ("2D", "C3", "s")):
    P = [p for p in pts if p["problem"] == prob]
    for p in P:
        hollow = p["failed"] > 0.2
        ax.scatter(p["x"], 100 * p["y"], c="white" if hollow else c, edgecolors=c, marker=mk, s=40, zorder=3)
        off = OFFSETS.get(p["label"], (4, 3))
        ax.annotate(p["label"], (p["x"], 100 * p["y"]), fontsize=6, xytext=off, textcoords="offset points",
                    ha="right" if off[0] < 0 else "left")
        placed.append(p)
    ax.scatter([], [], c=c, marker=mk, label=f"{prob} (y: {'upper branch' if prob == 'Bratu' else 'outside refs 1 and 5'})")
ax.set_ylim(-6, 44); ax.set_xscale("log"); ax.set_xlabel("initial output RMS / RMS of the far solutions"); ax.set_ylabel("networks on a far solution (%)")
ax.legend(fontsize=7, loc="upper left"); ax.set_title("hollow: > 20% of networks unconverged", fontsize=7)
fig.tight_layout(); fig.savefig(ROOT / "literature" / "overleaf-source" / "figures" / "amplitude_mechanism.png", dpi=200)
for p in sorted(pts, key=lambda p: (p["problem"], p["x"])):
    print(f"{p['problem']:5s} {p['label']:28s} x={p['x']:.3f}  y={100*p['y']:5.1f}%  failed={100*p['failed']:4.1f}%")
print("far RMS: Bratu", round(far_b, 3), "2D", round(far_2, 3))
