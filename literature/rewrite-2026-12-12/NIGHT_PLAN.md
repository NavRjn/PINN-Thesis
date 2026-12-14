# Night plan 2026-12-13 (draft for panel review)

Constraints: one GPU job at a time (6 GB), 16 GB RAM, no rm, write to fresh dirs, one seed unless promising.
Submission tomorrow evening; the student rewrites in the morning. Only experiments whose outcome changes a
sentence in `main-2.tex` count. Each has a written prediction before it runs.

## Z: Zou ablation (GPU, ~4.5 h, script ready: experiments/overnight/run_tonight_zou.sh)
- Fills placeholder l.110 (the only open causal claim in Part 1: why our 2D setup found 2/10, Zou's 9/10).
- Variants, one change from Zou verbatim toward our setup: hardbc, hardbc16 (hard BC, init amplitude x16 restored), resample.
- Predictions (FOLLOWUP.md, written 12-12): hardbc -> only refs 1,5 (80%); hardbc16 -> >=5 refs (60%); resample -> >=7 refs (70%).
- Caveat already in the report: the Newton init proxy did not predict Zou raw's distribution (mostly ref 1 vs actual mostly ref 5).

## GA: notebook lr schedule as written but commented out (GPU, 1 run, seed 0)
- Notebook A has a commented-out lr drop 1e-2 -> 1e-3 at iteration 1000. Run notebook A verbatim, lr 1e-2, with that drop enabled, 20k its.
- Question: is lr 1e-2 harmful only late (collapse happens after the drop would have saved it), or is the early phase already committed?
- Prediction: depends on when the 10/10 lr-1e-2 collapses happen (to be checked in the logs). If collapse onset > 1000 its: patterns survive (like P). If < 1000: collapsed.
- Report value: one sentence on whether the notebook config "as intended" works.

## GB: z-resolved relaxation around the paper-schedule model (CPU, alongside Z)
- A2 relaxed 41 z in [-3,3] (spacing 0.15) for 20k Euler steps -> 37 distinct steady states. So the spacing is too coarse to see the structure.
- Run: model P, 201 z in [-0.5, 0.5] (spacing 0.005), relax each 20k Euler steps, cluster after shift alignment; record label(z), relative change generated->relaxed, residual.
- Prediction: label(z) is piecewise constant with plateaus of width 0.01-0.1 in z (many basins crossed inside one validity length 0.25-0.5); relative change generated->relaxed is O(1) in contrast terms but small in pattern correlation.
- Insight targeted: the "continuous family" is a smooth path of slowly-evolving near-solutions (tol 1e-5) that crosses many basins of isolated steady states (tol 1e-8). Turns the tolerance hypothesis from words into a figure.

## Not planned (reasons)
- More nz / gap seeds: blind sweep; existing results are already stated with seed caveats.
- Collapse mechanism at lr 1e-2: no sharp hypothesis left after clip-then-spike was contradicted.
