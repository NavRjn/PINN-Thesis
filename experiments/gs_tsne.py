"""Report t-SNE figure, regenerated from a documented run (replaces the untraceable earlier tsne_manifold.png).

Embeds generated v-fields (64x64 -> 4096-vector) for 300 seeded latent samples z ~ N(0, sigma^2 I) of the saved run
outputs/gray_scott/20260522_200342 (nz=8, sigma=1, w_div=5e-4, 20k its, seed 0; the last row of the report's Table 4).
Uses gray_scott.manifold.plot_pattern_manifold unchanged (t-SNE perplexity 30, random_state 42); z is seeded here.
Usage (repo root): python experiments/gs_tsne.py   -> experiments/results/gs_tsne/figures/pattern_manifold.png + gs_tsne.json
"""
import json, sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import gs_validation as G
from gray_scott import manifold

RUN = G.ROOT / "outputs" / "gray_scott" / "20260522_200342"
OUT = G.OUT / "gs_tsne"
(OUT / "figures").mkdir(parents=True, exist_ok=True)

model, cfg = G.load_run(RUN)
nz, sigma = cfg["model"]["nz"], cfg["training"]["sigma"]
torch.manual_seed(0)
manifold.plot_pattern_manifold(model, cfg, G.DEV, OUT, n_samples=300)

u, v = G.generate(model, nz, sigma, 300, 0)          # same distribution, for the numbers quoted in the caption
r1, r2 = G.rhs(u, v)
res = (r1 ** 2 + r2 ** 2).mean(axis=(1, 2))
info = dict(run=str(RUN.relative_to(G.ROOT)), nz=nz, sigma=sigma, n=300,
            residual_median=float(np.median(res)), residual_min=float(res.min()), residual_max=float(res.max()),
            v_std_mean=float(v.std(axis=(1, 2)).mean()))
json.dump(info, open(OUT / "gs_tsne.json", "w"), indent=1)
print(info)
