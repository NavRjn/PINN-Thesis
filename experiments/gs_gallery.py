"""Gallery of ALL saved Gray-Scott runs (outputs/gray_scott/*), judged by the fields, not by the loss.

For every run with a config and a checkpoint (final.pt > best.pt > latest model_*.pt), incl. nz=0 and short runs:
  * 8 generated v-fields at z = sigma * randn (fixed seed; nz=0 gives one field)
  * contrast (pixel std of v), stationary residual, dominant wavenumber
  * diversity: mean nearest-neighbour RMS distance, raw and minimised over periodic translations (FFT)
  * relaxation test: time-step each generated field 5000 explicit Euler steps; 'stay' = best translation-aligned
    correlation between v and the relaxed v (1 = already a steady pattern, ~0 = not in the basin of one),
    and the relaxed field's contrast (does it end up as a pattern or uniform)
Writes experiments/results/gs_gallery/{index.html, run_<id>.png, gallery.json}.
Usage (GPU env, repo root): python experiments/gs_gallery.py [--device cuda]
"""
import argparse, json, sys, html
from pathlib import Path
import numpy as np, torch, yaml
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
import gs_validation as G
from gs_survey import pick_ckpt, obj_series

RUNS = G.ROOT / "outputs" / "gray_scott"
OUT = G.OUT / "gs_gallery"
K, T_RELAX = 8, 5000


def gen(model, nz, sigma, k):
    return G.generate(model, nz, sigma, 1 if nz == 0 else k, 7)  # nz=0: one field (empty latent)


def shift_dist(a, b):
    """RMS distance between a and b minimised over periodic integer translations of b."""
    a0, b0 = a - a.mean(), b - b.mean()
    cc = np.real(np.fft.ifft2(np.fft.fft2(a0) * np.conj(np.fft.fft2(b0))))
    d2 = (a0 ** 2).mean() + (b0 ** 2).mean() - 2 * cc.max() / a.size + (a.mean() - b.mean()) ** 2
    return float(np.sqrt(max(d2, 0)))


def shift_corr(a, b):
    a0, b0 = a - a.mean(), b - b.mean()
    den = np.sqrt((a0 ** 2).sum() * (b0 ** 2).sum())
    if den < 1e-12:
        return float("nan")
    return float(np.real(np.fft.ifft2(np.fft.fft2(a0) * np.conj(np.fft.fft2(b0)))).max() / den)


def nn_div(v, aligned):
    k = len(v)
    if k < 2:
        return float("nan")
    d = np.full((k, k), np.inf)
    for i in range(k):
        for j in range(k):
            if i != j:
                d[i, j] = shift_dist(v[i], v[j]) if aligned else float(np.sqrt(((v[i] - v[j]) ** 2).mean()))
    return float(d.min(1).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    G.DEV = a.device
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for run in sorted(RUNS.iterdir()):
        cfgf, ck = run / "config.yaml", pick_ckpt(run) if run.is_dir() else None
        if not cfgf.exists() or ck is None:
            continue
        cfg = yaml.safe_load(open(cfgf)); m, t = cfg.get("model", {}), cfg.get("training", {})
        nz, sigma = int(m.get("nz") or 0), float(t.get("sigma") or 1.0)
        row = dict(run=run.name, ckpt=ck.name, nz=nz, n=t.get("n"), sigma=sigma, w_div=t.get("w_div", 0),
                   lr=t.get("lr"), bz=t.get("bz"), w_grad=t.get("w_grad"), arch=m.get("arch"))
        try:
            model = G.gs_models.build_model_from_config(m)
            model.load_state_dict(torch.load(ck, map_location=G.DEV)); model.to(G.DEV).eval()
            u, v = gen(model, nz, sigma, K)
            del model
        except Exception as e:
            row["error"] = repr(e)[:120]; rows.append(row); print(run.name, "ERROR", row["error"]); continue
        r1, r2 = G.rhs(u, v)
        u5, v5 = G.evolve(u, v, 500)
        uT, vT = G.evolve(u5, v5, T_RELAX - 500)
        stay = [shift_corr(v[i], vT[i]) for i in range(len(v))]
        stay500 = [shift_corr(v[i], v5[i]) for i in range(len(v))]
        o = obj_series(run)
        row.update(residual=float(np.median((r1 ** 2 + r2 ** 2).mean(axis=(1, 2)))),
                   contrast=float(v.std(axis=(1, 2)).mean()), dom_k=float(np.mean([G.dom_k(f) for f in v])),
                   div_raw=nn_div(v, False), div_aligned=nn_div(v, True),
                   stay=float(np.nanmedian(stay)) if np.isfinite(stay).any() else float("nan"),
                   stay500=float(np.nanmedian(stay500)) if np.isfinite(stay500).any() else float("nan"),
                   relaxed_contrast=float(vT.std(axis=(1, 2)).mean()),
                   obj_last=float(o[-1]) if o is not None and len(o) else None)
        fig, ax = plt.subplots(2, max(len(v), 2), figsize=(1.4 * max(len(v), 2), 3.0), squeeze=False)
        for i in range(len(v)):
            ax[0, i].imshow(v[i], cmap="viridis"); ax[1, i].imshow(vT[i], cmap="viridis")
            ax[0, i].set_title(f"stay {stay[i]:.2f}", fontsize=7)
        for x in ax.ravel():
            x.axis("off")
        if len(v) == 1:
            ax[0, 1].set_visible(False); ax[1, 1].set_visible(False)
        fig.suptitle(f"{run.name}  nz={nz} n={row['n']} sigma={sigma} w_div={row['w_div']}   "
                     f"top: generated v, bottom: after {T_RELAX} time steps", fontsize=8)
        fig.tight_layout(); fig.savefig(OUT / f"run_{run.name}.png", dpi=90); plt.close(fig)
        rows.append(row)
        print(f"{run.name:<17} nz={nz} n={row['n']!s:<6} sig={sigma:<5} wdiv={row['w_div']!s:<7} "
              f"contrast={row['contrast']:.3f} res={row['residual']:.1e} div={row['div_raw']:.3f}/{row['div_aligned']:.3f} "
              f"k={row['dom_k']:.1f} stay500={row['stay500']:.2f} stay={row['stay']:.2f} relaxed_c={row['relaxed_contrast']:.3f}", flush=True)
    json.dump(rows, open(OUT / "gallery.json", "w"), indent=1)
    # one HTML page, batches of 5 runs, links to each run's own figures
    h = ["<html><head><meta charset='utf-8'><title>Gray-Scott run gallery</title>",
         "<style>body{font-family:sans-serif;max-width:1100px;margin:auto}img{max-width:100%}"
         "h2{border-top:3px solid #333;padding-top:8px}.m{font-size:13px;color:#333}</style></head><body>",
         "<h1>Gray-Scott runs: generated v (top) and after 5000 time steps (bottom)</h1>",
         "<p>Time-stepped reference patterns: stay(5000) 0.89-0.96. stay: shift-aligned correlation between generated and relaxed field (1 = steady pattern). "
         "div raw / aligned: nearest-neighbour distance without / with translations factored out. "
         "Reference patterns: contrast ~0.10, residual 5e-9, dominant wavenumber ~7.</p>"]
    ok = [r for r in rows if "error" not in r]
    for b in range(0, len(ok), 5):
        h.append(f"<h2>Batch {b // 5 + 1}</h2>")
        for r in ok[b:b + 5]:
            figs = sorted((RUNS / r["run"] / "figures").glob("*")) if (RUNS / r["run"] / "figures").exists() else []
            links = " ".join(f"<a href='../../../outputs/gray_scott/{r['run']}/figures/{f.name}'>{f.name}</a>" for f in figs)
            h.append(f"<h3>{r['run']}</h3><div class='m'>nz={r['nz']}, iterations={r['n']}, sigma={r['sigma']}, "
                     f"w_div={r['w_div']}, lr={r['lr']}, ckpt={r['ckpt']} | contrast {r['contrast']:.3f}, "
                     f"residual {r['residual']:.1e}, div {r['div_raw']:.3f} / {r['div_aligned']:.3f}, "
                     f"wavenumber {r['dom_k']:.1f}, stay(500) {r['stay500']:.2f}, stay(5000) {r['stay']:.2f}, relaxed contrast {r['relaxed_contrast']:.3f}"
                     f"<br>run figures: {links}</div><img src='run_{html.escape(r['run'])}.png'>")
    bad = [r for r in rows if "error" in r]
    if bad:
        h.append("<h2>Not loadable</h2><ul>" + "".join(f"<li>{r['run']}: {html.escape(r['error'])}</li>" for r in bad) + "</ul>")
    h.append("</body></html>")
    (OUT / "index.html").write_text("\n".join(h), encoding="utf-8")
    print("wrote", OUT / "index.html")


if __name__ == "__main__":
    main()
