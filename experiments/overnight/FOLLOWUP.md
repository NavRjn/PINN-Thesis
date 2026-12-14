# Follow-up 2026-12-12 (daytime, predictions written BEFORE running)

## Correction from existing data (no new runs)
- 🔴 "E1 intervals hold different patterns" was overstated. Aligned correlation between z=-1.5 and z=+1.5 is 0.57 in E2 (continuous), 0.35 in E1 (gap), and about 0.25-0.35 between unrelated patterns. The "E1 vs E2 = 0.30" number compares two different networks and means nothing.
- 🟢 z-correlation within trained intervals: corr 0.96 at dz=0.5, 0.88 at dz=1, 0.73 at dz=2 (E2).

## F1 (GPU): is the gap barrier robust? E1 with seeds 1 and 2
- Prediction: barrier max(gap)/median(trained) > 100 in both (90%).

## F2 (GPU): small gap, U[-2,2] minus |z|<0.25 (seed 0)
- Theory: in E1 the residual rises from 1e-5 at the interval edge to about 1e-3 within ~0.5 in z, at the same rate as outside the trained set. If the gap behaves like plain extrapolation from both edges, a half-width of 0.25 gives a peak of about 1e-4 to 1e-3.
- Prediction: barrier 10-100x (55%); filled (<10x) 35%; >100x 10%. Patterns on both sides stay similar (aligned corr across the gap > 0.9).

## F3 (GPU): is the nz=3 stripe mode robust? nz=3, seed 1
- Prediction: 50/50 stripes vs labyrinth. If labyrinth, nz=3 'stripes' was a seed accident and the dimension limit lies between 3 and 8.

## A1 (CPU, existing data): does the gap behave like extrapolation?
- Residual as a function of distance to the nearest trained z, gap points vs outside points (E1, E3).
- Prediction: the same curve (no interpolation bonus) (60%).

## A2 (CPU, existing data): what does the continuous family relax to?
- Time-step E2 fields at 41 z in [-2, 2] for 20,000 Euler steps and cluster the end states modulo translation.
- Theory: the fields (residual ~2e-6, not steady) sit on a slow manifold; relaxation sends each to a true steady state (or a slowly coarsening one).
- Prediction: the end state label is piecewise constant in z with jumps (basins), with >= 3 distinct end states over [-2, 2] (55%).
- Meaning if true: at tolerance 1e-5 the valid set is connected (slow manifold), so continuous morphing is possible; true steady states are still isolated. That reconciles the working generator with the island picture.

## Outcomes (16:56)
- F1 🟢 predicted right: gap barrier in all 3 seeds: 1040x / 335x / 17,700x.
- F2 🔴 predicted wrong (35% case): a gap of width 0.5 is FILLED, ratio 2 (max 6.7e-6). The critical gap width lies between 0.5 and 2.
- F3 🔴 neither outcome: nz=3 seed 1 COLLAPSES (contrast 0.013); seed 0 gave stripes. nz=3 is the edge (nz=2 fine, nz=8 dead).
- A1 🟡 right for gap 2 (the gap residual follows the one-sided extrapolation curve), but F2 shows a real interpolation bonus for small gaps (a residual of 7e-6 at 0.25 from the edge vs about 1e-4 when extrapolating).
- A2 🔴 predicted wrong: 41 E2 fields relax (20k Euler steps, residual 1e-8) to 37 DIFFERENT steady states; neighbours dz=0.1 apart mostly end in different labyrinths.
- Control 🔴 "gap gives two different patterns" is NOT supported: corr(-1.05, 1.05) is 0.27-0.36 in the gap runs, but also 0.37 in P and 0.38 in F2 (both continuous); only E2 is high (0.73). How fast patterns change along z varies from run to run; the gap only removes validity.
- Zou init check (CPU): hard-BC init amplitude 0.20 vs 6.2 raw; Newton from hard-BC init -> only refs 1 and 5.

## Tonight: Zou ablation (predictions written 2026-12-12 midday, before running)
Same network as ours (2x50 tanh) and the same effective init (std 5 with the absolute +-2 cut, actual std 1.14; our sigma 3 had 1.12 and also found 2/10).
So the remaining differences are hard BC, resampled points, and LR decay.
- Theory: the hard-BC factor x(1-x)y(1-y) <= 1/16 shrinks every initial field (RMS 6.2 -> 0.20), so all members start near u = 0, in the basins of the small symmetric solutions.
- CPU pre-check (`zou_exact/init_basins.py`, Newton from the initial fields as a basin proxy): raw init -> refs 1,3,5,8,9 (55 failures); hard-BC init -> only refs 1 and 5 (91/9); 16x hard-BC init -> refs 1,4,5,6,8,10.
- Z-hardbc: only refs 1 and 5 (80%).
- Z-hardbc16 (same hard BC, init amplitude restored): >= 5 of 10 refs (60%). If true, the cause is init amplitude, not the BC treatment.
- Z-resample (soft BC, 3000 fresh points per iteration): still >= 7 of 10 refs (70%).
- Run: `bash experiments/overnight/run_tonight_zou.sh` (~4.5 h). Results: `experiments/zou_exact/runs/zou_n100_<variant>/eval.json`.
