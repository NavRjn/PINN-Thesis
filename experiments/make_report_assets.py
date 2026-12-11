"""Aggregate experiment results into report figures + a numbers file.
Usage (repo root): python experiments/make_report_assets.py
Writes literature/overleaf-source/figures/*.png and experiments/results/report_numbers.json
"""
import glob, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "results"
FIG = ROOT / "literature" / "overleaf-source" / "figures"
sys.path.insert(0, str(Path(__file__).parent))
from bratu_validation import thetas, analytic

NUM = {}
TOL = 0.05


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0, c - h), min(1, c + h))


def load(lam, std, it, seed):
    f = RES / f"bratu_lam{lam}_std{std}_it{it}_seed{seed}.npz"
    return dict(np.load(f)) if f.exists() else None


def counts(r):
    ok = r["err"] < TOL
    return dict(n=len(ok), lower=int(((r["branch"] == 0) & ok).sum()), upper=int(((r["branch"] == 1) & ok).sum()),
                failed=int((~ok).sum()))


# ---------------------------------------------------------------- Bratu: 5 seeds, sigma sweep
def bratu_seeds():
    out = {}
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    for std in [0.5, 1.0, 2.0, 3.0]:
        rs = [load(1.0, std, 5000, s) for s in range(5)]
        rs = [r for r in rs if r is not None]
        if not rs:
            continue
        cs = [counts(r) for r in rs]
        up = np.array([c["upper"] / c["n"] for c in cs]); fl = np.array([c["failed"] / c["n"] for c in cs])
        K = sum(c["upper"] for c in cs); Nn = sum(c["n"] for c in cs); F = sum(c["failed"] for c in cs)
        err = np.concatenate([r["err"] for r in rs]); res = np.concatenate([r["res"] for r in rs])
        out[str(std)] = dict(seeds=len(rs), upper_per_seed=[c["upper"] for c in cs], failed_per_seed=[c["failed"] for c in cs],
                             upper_rate_mean=float(up.mean()), upper_rate_sd=float(up.std(ddof=1)) if len(up) > 1 else None,
                             failed_rate_mean=float(fl.mean()), failed_rate_sd=float(fl.std(ddof=1)) if len(fl) > 1 else None,
                             pooled_upper=K, pooled_failed=F, pooled_n=Nn,
                             upper_ci=wilson(K, Nn), failed_ci=wilson(F, Nn),
                             median_res=float(np.median(res)), median_err=float(np.median(err)))
        ax[0].errorbar(std, up.mean(), yerr=up.std(ddof=1) if len(up) > 1 else 0, fmt="o", color="C0", capsize=3)
        ax[0].scatter([std] * len(up), up, s=10, color="C0", alpha=.4)
        ax[1].errorbar(std, fl.mean(), yerr=fl.std(ddof=1) if len(fl) > 1 else 0, fmt="s", color="C3", capsize=3)
        ax[1].scatter([std] * len(fl), fl, s=10, color="C3", alpha=.4)
    ax[0].set_title("upper-branch fraction"); ax[1].set_title("failure fraction (err > 5%)")
    for a in ax[:2]:
        a.set_xlabel(r"init. scale $\sigma$"); a.set_ylim(-0.02, 1)
    # loss vs error scatter, all seeds, coloured by sigma
    for i, std in enumerate([0.5, 1.0, 2.0, 3.0]):
        for s in range(5):
            r = load(1.0, std, 5000, s)
            if r is not None:
                ax[2].scatter(r["res"], r["err"], s=6, color=f"C{i}", alpha=.5, label=rf"$\sigma$={std}" if s == 0 else None)
    ax[2].set_xscale("log"); ax[2].set_yscale("log"); ax[2].set_xlabel("final residual loss"); ax[2].set_ylabel("rel. $L^2$ error")
    ax[2].legend(fontsize=7); ax[2].set_title("loss vs. error, all members")
    fig.tight_layout(); fig.savefig(FIG / "bratu_seeds.png", dpi=200); plt.close(fig)
    NUM["bratu_seeds"] = out
    # across-seed tests on upper-branch fraction (5 vs 5 seeds)
    if "0.5" in out and "2.0" in out:
        a = [u / 50 for u in out["0.5"]["upper_per_seed"]]; b = [u / 50 for u in out["2.0"]["upper_per_seed"]]
        NUM["mwu_upper_0.5_vs_2.0_seedlevel"] = float(stats.mannwhitneyu(a, b).pvalue)
    # same-residual / different-error test at sigma=2 pooled over seeds
    lo, up_ = [], []
    for s in range(5):
        r = load(1.0, 2.0, 5000, s)
        if r is None:
            continue
        ok = r["err"] < TOL
        lo.append(r[ok & (r["branch"] == 0)] if False else (r["res"][ok & (r["branch"] == 0)], r["err"][ok & (r["branch"] == 0)]))
        up_.append((r["res"][ok & (r["branch"] == 1)], r["err"][ok & (r["branch"] == 1)]))
    if lo:
        rl, el = np.concatenate([x[0] for x in lo]), np.concatenate([x[1] for x in lo])
        ru, eu = np.concatenate([x[0] for x in up_]), np.concatenate([x[1] for x in up_])
        NUM["sigma2_branch_compare"] = dict(n_lower=len(rl), n_upper=len(ru), med_res_lower=float(np.median(rl)),
                                            med_res_upper=float(np.median(ru)), med_err_lower=float(np.median(el)),
                                            med_err_upper=float(np.median(eu)),
                                            p_res=float(stats.mannwhitneyu(rl, ru).pvalue),
                                            p_err=float(stats.mannwhitneyu(el, eu).pvalue))
    allr = [load(1.0, s_, 5000, sd) for s_ in [0.5, 1.0, 2.0, 3.0] for sd in range(5)]
    allr = [r for r in allr if r is not None]
    NUM["spearman_res_err_all"] = float(stats.spearmanr(np.concatenate([r["res"] for r in allr]),
                                                        np.concatenate([r["err"] for r in allr]))[0])


# ---------------------------------------------------------------- Bratu: longer training
def bratu_long():
    out = {}
    for std in [2.0, 3.0]:
        r5, r20 = load(1.0, std, 5000, 0), load(1.0, std, 20000, 0)
        if r5 is None or r20 is None:
            continue
        out[str(std)] = dict(it5000=counts(r5) | dict(median_res=float(np.median(r5["res"])), median_err=float(np.median(r5["err"]))),
                             it20000=counts(r20) | dict(median_res=float(np.median(r20["res"])), median_err=float(np.median(r20["err"]))))
    NUM["bratu_long"] = out


# ---------------------------------------------------------------- Bratu: lambda sweep + bifurcation diagram
def bratu_lambda():
    lams = [0.5, 1.0, 2.0, 3.0, 3.4]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ll = np.linspace(0.05, 3.5138, 400)
    for k in (0, 1):
        ax[0].plot(ll, [analytic(np.array([0.5]), l, thetas(l)[k])[0] for l in ll], "k-", lw=1)
    out = {}
    for l in lams:
        r = load(l, 2.0, 5000, 0)
        if r is None:
            continue
        ax[0].scatter(np.full(len(r["umid"]), l) + np.random.default_rng(0).uniform(-.04, .04, len(r["umid"])), r["umid"], s=5, alpha=.5)
        c = counts(r); c["median_err"] = float(np.median(r["err"])); out[str(l)] = c
    ax[0].set_xlabel(r"$\lambda$"); ax[0].set_ylabel("u(0.5)"); ax[0].set_title(r"analytic branches (black) and ensemble members ($\sigma$=2)")
    ax[0].title.set_fontsize(8)
    if out:
        xs = sorted(out, key=float)
        ax[1].plot([float(x) for x in xs], [out[x]["upper"] / out[x]["n"] for x in xs], "o-", label="upper branch")
        ax[1].plot([float(x) for x in xs], [out[x]["failed"] / out[x]["n"] for x in xs], "s-", label="failed")
        ax[1].set_xlabel(r"$\lambda$"); ax[1].set_ylabel("fraction of 50 members"); ax[1].legend()
    fig.tight_layout(); fig.savefig(FIG / "bratu_lambda.png", dpi=200); plt.close(fig)
    NUM["bratu_lambda_sigma2"] = out


# ---------------------------------------------------------------- Bratu: large ensemble vs published
def bratu_big():
    f = RES / "bratu_lam1.0_std1.0_it20000_seed11.npz"
    if not f.exists():
        return
    r = dict(np.load(f)); n = len(r["umid"])
    up = int((r["umid"] > 3).sum())
    c = counts(r)
    NUM["bratu_big"] = dict(u_gt3=up, ratio=up / n, ci=wilson(up, n), **c, median_res=float(np.median(r["res"])),
                            median_err=float(np.median(r["err"])), paper_ratio_N1_50x50=0.062)
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    ax.hist(r["umid"], bins=60, color="C0")
    for t in thetas(1.0):
        ax.axvline(analytic(np.array([0.5]), 1.0, t)[0], color="k", ls="--", lw=1)
    ax.set_xlabel("u(0.5) after 20000 iterations"); ax.set_ylabel("members"); ax.set_yscale("log")
    fig.tight_layout(); fig.savefig(FIG / "bratu_big_hist.png", dpi=200); plt.close(fig)


# ---------------------------------------------------------------- 2D PDE
def pde2d():
    f = RES / "pde2d_fd_references.npz"
    if not f.exists():
        return
    d = np.load(f); refs = d["refs"]; M = refs.shape[1]
    # M is even, so (1/2,1/2) lies between grid points: the mean of the 4 central points (bilinear value at the centre).
    # The old label r[M//2, M//2] was off-centre and gave mirror images different values.
    ctr = [float(r[M // 2 - 1:M // 2 + 1, M // 2 - 1:M // 2 + 1].mean()) for r in refs]
    out = dict(n_fd=len(refs), fd_umid=ctr, runs={})
    rec = {}
    for s in sorted(glob.glob(str(RES / "summary_2d_n*_seed0.json"))):
        j = json.load(open(s)); rec[Path(s).name] = j
    out["runs"] = rec
    # the earlier 4-reference summary is superseded by the 10-reference one
    fig, axs = plt.subplots(2, 5, figsize=(10, 4.9))
    # 500 networks, 30k iterations, truncation at +-2 sigma (the published ensemble size)
    r3 = rec.get("summary_2d_n500_std3.0_rel_it30000_seed0.json")
    r1 = rec.get("summary_2d_n500_std1.0_rel_it30000_seed0.json")
    for i, ax in enumerate(axs.ravel()):
        if i < len(refs):
            ax.imshow(refs[i], origin="lower", cmap="viridis")
            ttl = f"ref. {i + 1}: u(½,½)={ctr[i]:.2f}"
            if r3 and r1:
                ttl += f"\nfound: {r3['per_branch_recovered'][i]} / {r1['per_branch_recovered'][i]}"
            ax.set_title(ttl, fontsize=12)
        ax.axis("off")
    fig.tight_layout(); fig.savefig(FIG / "pde2d_branches.png", dpi=200); plt.close(fig)
    NUM["pde2d"] = out


# ---------------------------------------------------------------- Gray-Scott
def gray_scott():
    out = {}
    for f in sorted(glob.glob(str(RES / "gs_latentdim_nz*_it*_seed*.json"))):
        out[Path(f).stem] = json.load(open(f))
    for f in sorted(glob.glob(str(RES / "gs_eval_*.json"))):
        out[Path(f).stem] = json.load(open(f))
    ref = RES / "gs_reference_timestepped.json"
    if ref.exists():
        out["reference"] = json.load(open(ref))
    NUM["gray_scott"] = out
    npzs = sorted(glob.glob(str(RES / "gs_latentdim_nz*_it3000_seed0.npz")))
    if npzs:
        fig, axs = plt.subplots(len(npzs) + 1, 6, figsize=(9, 1.6 * (len(npzs) + 1)))
        rv = np.load(RES / "gs_reference_v.npz")["v"].astype(float)
        for j in range(6):
            axs[0, j].imshow(rv[j], origin="lower"); axs[0, j].axis("off")
        axs[0, 0].set_title("time-stepped reference (v)", fontsize=7, loc="left")
        for i, f in enumerate(npzs, 1):
            v = np.load(f)["v"].astype(float)
            for j in range(6):
                axs[i, j].imshow(v[j], origin="lower"); axs[i, j].axis("off")
            axs[i, 0].set_title(Path(f).stem.split("_")[2] + " (v)", fontsize=7, loc="left")
        fig.tight_layout(); fig.savefig(FIG / "gs_latentdim.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    for fn in (bratu_seeds, bratu_long, bratu_lambda, bratu_big, pde2d, gray_scott):
        try:
            fn()
        except Exception as e:  # keep going; report what failed
            print("FAILED", fn.__name__, repr(e))
    json.dump(NUM, open(RES / "report_numbers.json", "w"), indent=1, default=float)
    print(json.dumps(NUM, indent=1, default=float)[:6000])
