# To-do before sending the draft (updated 2026-11-23)

Done on 2026-11-23 (no action needed):
- Every citation checked against Crossref/arXiv; DOIs added. Zou et al. is now cited as the published Proc. R. Soc. A 481 (2025) 20250205.
- Zou et al. Appendix B (2D problem, s=800, ten patterns, 500 nets, truncated normal std 3, 30k its) and GINN App. B.1 confirmed from the PDFs. All TODO markers in main-2.tex resolved.
- Untraceable figures: the "literature" render (original-render.png, not a GINN figure) and unified-render.png are removed from the report; tsne_manifold.png is regenerated from a documented run by experiments/gs_tsne.py.
- 2D initialization bug found and disclosed (see EXPERIMENT_LOG); corrected rerun reported.

Left for you:
1. Read main-2.pdf once end to end and rewrite sentences in your own voice (abstract, introduction, conclusion first). Keep every number unchanged.
2. Upload main-2.tex, refs.bib and figures/tsne_manifold.png (and pde2d_branches.png if regenerated) to Overleaf; compile main-2.tex there. Local MiKTeX also works: pdflatex main-2, bibtex main-2, pdflatex x2.
3. Send the PDF to the supervisor with a short cover note (draft in STATUS.md).
