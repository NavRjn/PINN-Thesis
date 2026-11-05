# Source papers (user-provided, authoritative)

| Role | Paper | arXiv | refs.bib key |
|---|---|---|---|
| Main source for **Gray-Scott** (GINN approach; Appendix B.1 "Reaction-Diffusion") | Berzins, Radler, Volkmann, Sanokowski, Hochreiter, Brandstetter: *Geometry-Informed Neural Networks* | https://arxiv.org/abs/2402.14009 | `berzins2024geometry` |
| Main source for **Bratu, 2D PDE** and ensemble method | Zou, Wang, Karniadakis: *Learning and discovering multiple solutions using PINNs with random initialization and deep ensemble* | https://arxiv.org/abs/2503.06320 | `zou2025multiple` |

Check (2026-11-05): both arXiv ids equal those in `refs.bib`, so these ARE the papers used in `main-2.tex`. 🟢

Code (do NOT clone; query single files only):
- GINN: https://github.com/ml-jku/GINNs-Geometry-informed-Neural-Networks , `notebooks/PINN/gray_scott/gray_scott_PINN.ipynb` (training cell holds the hyperparameters; no config files, no logged loss files).
- Zou et al.: https://github.com/ZongrenZou/PINNs_multiple_solutions (the paper says code is released "upon acceptance"; existence not checked).

Caveat 🟡: details of both papers beyond the abstracts were read through web-fetch summaries (HTML truncated at ~39k chars). Items marked verbatim in the notes came from the fetched text; everything else must be verified in the PDFs before it is relied on.

Verified from the papers (Zou, verbatim): Bratu `u''+λe^u=0`, λ_c = 3.513830719; Table 1 fraction with u(0.5)>3 = 0.062 for [1,50,50,1], N(0,1²), 10,000 nets; members classified by u(0.5)<3.
From summaries (verify): Zou 2D appendix `Δu+u²=f`, s=800, ten patterns, 500 nets, std 3, 30k its. GINN App. B.1: stationary GS, D_v=1.2e-5, D_u=2D_v, F=0.028, k=0.057, 64×64 periodic FD, 2 SIRENs (256,128), w0=3, Adam 1e-3, 20k epochs. Authors' notebook (summary): nz=1, bz=10, lr 1e-2 for 1000 its, w_grad=1e-4 hard clip, diversity weight 1e-7 (inactive).
