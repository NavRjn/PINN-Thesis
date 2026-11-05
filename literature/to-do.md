# To-do (human-written parts), updated after round 2

1. **Verify the facts I could only take from a summary of Zou et al.** (arXiv 2503.06320): 2D problem in the appendix = `Δu+u²=f`, `s=800`, ten patterns, 500 nets, std 3, 30k its. Table 1 value 0.062 and the "u(0.5)<3" classification were read verbatim from the HTML. Open the PDF and check all of it; fix `main-2.tex` (search `TODO author`).
2. Verify `gray1984autocatalytic`, `pearson1993complex` and the author list of `zou2025multiple` on Google Scholar.
3. Gray-Scott setup source is now GINN App. B.1 (verify in the PDF). Still open: the source of `original-render.png` (probably a GINN figure) and which run produced `unified-render.png` / `tsne_manifold.png` (neither is traceable to a config).
4. Gray-Scott result is negative (patterns are not steady states; residual ~1e-3 vs 5e-9 reference). Decide with your supervisor whether to keep it as is or tune the loss (w_grad, w_div).
5. 2D ensemble finds 2/10 references with 60 nets / 6k its. Optional: 500 nets / 30k its on GPU to match the paper (needs a GPU port of `pde2d_validation.py`).
6. Write your own: motivation (intro), a 1-2 paragraph discussion, what you learned; rewrite sections in your own words (see `REVIEW-main-2.md`, section e).
7. Compile on Overleaf and prepare for the call. Never run `ol.py pull` expecting it to overwrite local files: it now only saves snapshots to `overleaf-remote/`.
