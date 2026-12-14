"""Three report figures for the 2026-12-12 rewrite (CPU only, reads existing .json/.npz only).

Writes to literature/overleaf-source/figures/:
  gs_zsweep_gap.png       residual vs z for continuous / gap-2 / gap-0.5 training (nz=1) + u snapshots
  gs_latentdim_radial.png radial median residual and contrast vs latent radius for nz = 1, 2, 3, 8
  pde2d_found_counts.png  members per reference: our 500-net ensembles vs Zou's released script (100 nets)
Run: python experiments/make_rewrite_figures.py
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
NIGHT = ROOT / "ginn_exact" / "results" / "night"
OUT = ROOT.parent / "literature" / "overleaf-source" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # categorical slots 1-4, fixed order
GREY = "#555555"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})


def summ(tag):
    s = json.load(open(NIGHT / tag / "summary.json"))
    return s.get("summary", s), s.get("dense", {})


# (a) Gray-Scott z sweep: continuous vs gap training
runs = [("E2_full_m2_2", "continuous, $z\\sim U[-2,2]$", [(-2, 2)]),
        ("E1_gap1", "gap of width 2 ($1<|z|<2$)", [(-2, -1), (1, 2)]),
        ("F2_gap025", "gap of width 0.5 ($0.25<|z|<2$)", [(-2, -0.25), (0.25, 2)])]
zs = [-1.5, -0.5, 0.0, 0.5, 1.5]
fig = plt.figure(figsize=(7.0, 6.4))
gs = fig.add_gridspec(6, 5, height_ratios=[1, 1, 1, 0.35, 0.95, 0.95], hspace=0.45, wspace=0.08)
for i, (tag, lab, tr) in enumerate(runs):
    ax = fig.add_subplot(gs[i, :])
    _, d = summ(tag)
    z, r = np.array(d["z"]), np.array(d["residual"])
    for a, b in tr:
        ax.axvspan(a, b, color="#dfeee0", lw=0)
    ax.semilogy(z, r, color=C[i], lw=2)
    ax.set_xlim(-3, 3); ax.set_ylim(1e-6, 1e-1)
    ax.set_ylabel("residual")
    ax.text(0.01, 0.92, lab, transform=ax.transAxes, va="top", fontsize=8.5)
    if i < 2:
        ax.set_xticklabels([])
    else:
        ax.set_xlabel("latent $z$ (shaded: training range)")
for row, tag, name in ((4, "E2_full_m2_2", "continuous"), (5, "E1_gap1", "gap 2")):
    d = np.load(NIGHT / tag / "dense_fields.npz")
    for j, z0 in enumerate(zs):
        k = int(np.argmin(abs(d["z"] - z0)))
        ax = fig.add_subplot(gs[row, j])
        ax.imshow(d["u"][k].astype(float), cmap="viridis", vmin=0.2, vmax=1.0)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        if row == 4:
            ax.set_title(f"$z={z0:g}$", fontsize=8.5)
        if j == 0:
            ax.set_ylabel(name, fontsize=8.5)
fig.savefig(OUT / "gs_zsweep_gap.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# (b) latent dimension: radial median residual and contrast
runs = [("P_reeval", "$n_z=1$"), ("G2_nz2", "$n_z=2$"), ("G2_nz3", "$n_z=3$"), ("G2_nz8", "$n_z=8$ (collapsed)")]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7))
for i, (tag, lab) in enumerate(runs):
    s, _ = summ(tag)
    r = np.array(s["radii"])
    axs[0].semilogy(r, s["radial_median_residual"], color=C[i], lw=2, marker="o", ms=3, label=lab)
    axs[1].plot(r, s["radial_median_contrast"], color=C[i], lw=2, marker="o", ms=3, label=lab)
axs[0].axhline(1e-4, color=GREY, ls="--", lw=1); axs[1].axhline(0.05, color=GREY, ls="--", lw=1)
axs[0].set_ylabel("median residual"); axs[1].set_ylabel("median contrast (std of $v$)")
for ax in axs:
    ax.set_xlabel("latent radius $|z|$")
axs[0].set_ylim(5e-8, 1e-1); axs[0].legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig(OUT / "gs_latentdim_radial.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# (c) 2D: members per reference
res = ROOT / "results"
ours1 = json.load(open(res / "summary_2d_n500_std1.0_rel_it30000_seed0.json"))
ours3 = json.load(open(res / "summary_2d_n500_std3.0_rel_it30000_seed0.json"))
zou = json.load(open(ROOT / "zou_exact" / "runs" / "zou_n100" / "eval.json"))
series = [(f"ours, $\\sigma=1$ ({ours1['n']} nets)", ours1["per_branch_recovered"], ours1["n"]),
          (f"ours, $\\sigma=3$ ({ours3['n']} nets)", ours3["per_branch_recovered"], ours3["n"]),
          (f"Zou et al. released script ({zou['n_nets']} nets)", zou["found_raw_lt5pct"], zou["n_nets"])]
x = np.arange(1, 11); w = 0.27
fig, ax = plt.subplots(figsize=(7.0, 2.8))
for i, (lab, cnt, n) in enumerate(series):
    frac = 100 * np.array(cnt) / n
    ax.bar(x + (i - 1) * w, frac, width=w - 0.03, color=C[i], label=lab)
    for xx, f, c in zip(x + (i - 1) * w, frac, cnt):
        if c > 0:
            ax.text(xx, f + 1.5, str(c), ha="center", fontsize=6.5, color="#333333")
ax.set_axisbelow(True); ax.grid(axis="x", visible=False)
ax.set_xticks(x); ax.set_xticklabels([f"ref {k}" for k in x])
ax.set_ylabel("members within 5% (%)"); ax.set_ylim(0, 105)
ax.legend(frameon=False, fontsize=8, loc="upper right")
fig.tight_layout(); fig.savefig(OUT / "pde2d_found_counts.png", dpi=200, bbox_inches="tight"); plt.close(fig)
print("wrote", [p.name for p in OUT.glob("*.png") if p.name in ("gs_zsweep_gap.png", "gs_latentdim_radial.png", "pde2d_found_counts.png")])
