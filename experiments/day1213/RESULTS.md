# Day 2026-12-13/14 results vs PREDICTIONS.md

Status 06:00 Dec 14: all runs done (queue 3 finished 04:02, all exit 0). Amplitude figure regenerated with the off16 point.

| prediction | outcome |
|---|---|
| P: >= 4/5 seeds patterned | 🟢 held, 5/5 |
| nz=2: >= 4/5 work (only seeds 0-2 run after trim) | 🔴 **failed: 1/3** (seeds 1, 2 collapse) |
| nz=3: mixed, 2-3 of 5 collapse | 🟢 held: 2/5 collapse, 1 stripes, 2 labyrinths |
| nz=8: all collapse | 🟢 held, 3/3 |
| off16: >= 10/100 outside refs 1&5 if amplitude is the cause, ~0 if Adam speed | 🟢 30/100 [21.9, 39.6]% => amplitude |

**The report text must change in one place of substance: "$n_z=1$ and 2 work" is wrong. Only $n_z=1$ is reliable.**

## Incident: off16 rerun
- 🔴 The first off16 run (queue 2) ran ~65x slower than hardbc16 (13 min per 1000 its; GPU memory 5.9/6 GB, the frozen copy doubled the graph and spilled to shared memory). It would have hit its 4 h timeout at ~18k of 30k its. Killed at ~00:55 after ~15k its, output kept in `zou_exact/runs/zou_n100_hardbc_off16/` (incomplete, not used).
- 🟢 Rerun with `--precompute`: the frozen net is replaced by its value and first/second x,y derivatives at the fixed 3000 collocation points (2nd-order Taylor in x - x.detach()). Same loss and same parameter gradients (checked: loss identical, max rel. gradient difference 7e-8). Tag `zou_n100_hardbc_off16c`.

## P: paper schedule (lr 1e-3, 20k its), notebook A, seeds 0-4
Prediction: >= 4 of 5 seeds patterned continuous family. **Held: 5/5.**

| seed | collapsed | contrast | median residual | max residual, abs(z)<=3 | dominant k | d(z=-1, z=1) | max step (dz 0.05) |
|---|---|---|---|---|---|---|---|
| 0 | no | 0.120 | 5.1e-6 | 2.1e-5 | 5.8 | 1.07 | 0.06 |
| 1 | no | 0.122 | 1.9e-5 | 4.1e-5 | 5.4 | 1.06 | 0.11 |
| 2 | no | 0.121 | 1.5e-5 | 5.6e-5 | 3.0 | 1.07 | 0.17 |
| 3 | no | 0.114 | 7.7e-6 | 2.9e-5 | 6.9 | 1.10 | 0.07 |
| 4 | no | 0.130 | 8.6e-6 | 2.3e-5 | 4.9 | 0.97 | 0.06 |

d = ||u(z) - u(z')|| / ||u(z) - mean u(z)||, so ~1 means a different pattern; small max step means the family is continuous.

- 🟢 All 5 seeds: no collapse, different patterns along z, continuous in z.
- 🟡 The seed-0 bound "residual <= 2e-5 for all z in [-3, 3]" does not hold for every seed: across seeds the maximum is 6e-5 (median 5e-6 to 2e-5). Still far below a collapse/junk field (1e-3 to 1e-2), still above steady states (1e-8).

Ready-to-paste (replaces the [SEEDS PENDING] parts that concern the paper schedule):

```latex
With the paper's schedule all five seeds (0--4) give a continuous family of distinct patterns
(contrast 0.11--0.13, median residual $5\times10^{-6}$--$2\times10^{-5}$, maximum over $|z|\le3$ at most $6\times10^{-5}$); none collapses.
```

## nz seeds (notebook A, paper schedule, only nz changed)
Prediction: nz2 >= 4/5 work; nz3 mixed (2-3 of 5 collapse); nz8 all collapse.

| nz | seed | collapsed | residual | contrast | k_dom | relaxed | r_b |
|---|---|---|---|---|---|---|---|
| 1 | 0-4 | 0/5 | 5.1e-6 to 1.9e-5 | 0.114-0.130 | 3.0-6.9 | 0.097-0.098 | 2.75-4.25 |
| 2 | 0 | no | 2.4e-6 | 0.123 | 5.1 | 0.099 | 4.75 |
| 2 | 1 | **yes** | 6.0e-8 | 0.0007 | -- | 0.000 | -- |
| 2 | 2 | **yes** | 4.9e-6 | 0.012 | -- | 0.020 | -- |
| 3 | 0 | no (stripes) | 2.2e-6 | 0.054 | 2.0 | 0.079 | 3.25 |
| 3 | 1 | yes (faint) | 3.2e-6 | 0.013 | -- | 0.098 | -- |
| 3 | 2 | no | 2.0e-5 | 0.109 | 6.0 | 0.102 | 4.0 |
| 3 | 3 | yes | 5.2e-8 | 0.0011 | -- | 0.000 | -- |
| 3 | 4 | no | 2.5e-5 | 0.103 | 7.0 | 0.100 | 4.5 |
| 8 | 0-2 | 3/3 | 9.3e-8 to 1.8e-7 | 0.0006-0.0019 | -- | 0.000 | -- |

- 🔴 nz=2 prediction failed: 1 of 3 seeds works. The seed-0 result in the report was the lucky one.
- 🟢 nz=1: 5/5; nz=8: 0/3; nz=3: 3/5 avoid collapse (seed 0 stripes, seeds 2 and 4 labyrinths like nz=1).
- 🟡 No monotone order between nz=2 (1/3) and nz=3 (3/5); with 3-5 seeds the difference is noise (Fisher exact, not significant). Safe statement: only nz=1 is reliable; nz=2 and 3 are seed-dependent; nz=8 always collapses.
- 🟢 Pattern holds across all 21 runs: every full collapse ends at a lower residual (5e-8 to 2e-7) than every patterned run (>= 2e-6). The loss prefers the simpler state; whether a run gets there is seed-dependent.
- 🟡 Two collapse kinds: full (relaxed contrast 0, decays to (1,0)) in nz2 s1, nz3 s3, nz8 all; faint (residual ~4e-6, time stepping regrows patterns) in nz2 s2 (weakly, 0.02) and nz3 s1.

### Ready-to-paste LaTeX

l.173 (setup sentence), replace "one seed each, plus a second seed for $n_z=3$ and one run with $\omega_0=3$":
```latex
five seeds for $n_z=1$ and $3$, three for $n_z=2$ and $8$, and one run with $\omega_0=3$
```

Table tab:nz, replace the tabular body from the header row to the last $n_z=8$ row (keep the reference row). Caption: append "Ranges and lists are over seeds."
```latex
$n_z$ & seed & residual & contrast & $k_\mathrm{dom}$ & relaxed & $r_b$ & outcome\\
\midrule
1 & 0--4 & $5\times10^{-6}$--$2\times10^{-5}$ & 0.11--0.13 & 3.0--6.9 & 0.098 & 2.75--4.25 & patterns (5/5)\\
1, $\omega_0=3$ & 0 & $8.9\times10^{-6}$ & 0.122 & 4.6 & 0.098 & 3.25 & coarser patterns\\
2 & 0 & $2.4\times10^{-6}$ & 0.123 & 5.1 & 0.099 & 4.75 & patterns\\
2 & 1, 2 & $6\times10^{-8}$, $4.9\times10^{-6}$ & 0.001, 0.012 & -- & 0.0, 0.02 & -- & near-uniform\\
3 & 0 & $2.2\times10^{-6}$ & 0.054 & 2.0 & 0.079 & 3.25$^\dagger$ & straight stripes\\
3 & 2, 4 & $2.0$, $2.5\times10^{-5}$ & 0.11, 0.10 & 6.0, 7.0 & 0.10 & 4.0, 4.5 & patterns\\
3 & 1 & $3.2\times10^{-6}$ & 0.013 & -- & 0.098 & -- & near-uniform\\
3 & 3 & $5.2\times10^{-8}$ & 0.001 & -- & 0.0 & -- & near-uniform$^\ddagger$\\
8 & 0--2 & $9\times10^{-8}$--$2\times10^{-7}$ & 0.001--0.002 & -- & 0.0 & -- & near-uniform$^\ddagger$ (3/3)\\
```

Paragraph after the table, replace "In our runs, $n_z=1$ and $2$ work: ... with a simpler state." by:
```latex
Only $n_z=1$ works reliably: all five seeds give patterned fields (residual $5\times10^{-6}$--$2\times10^{-5}$, valid radii $2.75$--$4.25$). For $n_z=2$ one of three seeds works (residual $2.4\times10^{-6}$, $r_b=4.75$) and two collapse; for $n_z=3$ two of five seeds give labyrinths, one gives straight stripes ($k_\mathrm{dom}=2$, contrast $0.054$; under time stepping 8 of 10 sampled fields turn into labyrinths and 2 decay to $(1,0)$) and two collapse. With three to five seeds we cannot order $n_z=2$ and $3$. $n_z=8$ collapses in all three seeds. Every fully collapsed run ends at a lower residual ($5\times10^{-8}$--$2\times10^{-7}$) than every patterned run (at least $2\times10^{-6}$): the loss favours the simpler state, and whether training reaches it depends on the seed and grows likely with $n_z$.
```
(keep the following sentences on $\omega_0=3$, translation share, $|z|\approx\sqrt{n_z}$ and the caveat; the caveat "do not show that the method cannot use more latent dimensions" still holds.)

Abstract l.34, replace "In open experiments the generator works for latent dimensions 1 and 2 but not 8 \textbf{[SEEDS PENDING]}," by:
```latex
In open experiments the generator works reliably only with a one-dimensional latent (5 of 5 seeds; 1 of 3 with $n_z=2$, 3 of 5 with $n_z=3$, 0 of 3 with $n_z=8$),
```
Limitations l.218, replace "Gray--Scott, \textbf{[SEEDS PENDING]}," by:
```latex
Gray--Scott, three to five seeds per latent dimension (one for $\omega_0=3$),
```
Also check the conclusion and the research-question paragraph for "1 and 2" (I did not edit main-2.tex).

## 2D frozen copy (off16): u = x(1-x)y(1-y)(NN + 15 NN_0), NN_0 frozen initial net, 100 nets, 30k its, released script otherwise
Prediction: >= 10/100 outside refs 1 and 5 if the initial amplitude is the cause; ~0 if the faster output movement of hardbc16 under Adam is the cause.

| variant | initial RMS / far RMS | outside refs 1&5 (raw, <5%) | refs found | unconverged |
|---|---|---|---|---|
| hardbc (x1) | 0.17 | 0 | 2 | 0 |
| hardbc16 (x16) | 2.78 | 40 | 8 | 0 |
| **off16 (frozen copy)** | 2.78 | **30** [21.9, 39.6]% | **10** | **45** |
| verbatim (soft BC) | 5.27 | 26 | 9 | 2 |

- 🟢 Prediction held: 30/100 networks end on references other than 1 and 5, all 10 references are found (the only run with all 10). The initial amplitude, not the Adam step-size confound, is what moves the ensemble off refs 1 and 5. Consistent with Bratu off4 = x4.
- 🟡 45/100 networks are unconverged after 30k its (nearest-reference error > 5%), vs 0 for hardbc16: working against the fixed offset slows training. Newton from those end states: 36 of the 45 reach references other than 1 and 5, 9 reach 1 or 5 (polished total 66/100 outside). The raw 30 is the conservative number.
- 🟡 One run of 100 networks, as for the other ablation variants.

### Ready-to-paste LaTeX (l.117, replaces \textbf{[PENDING: result of this run]})
```latex
This run ended with 30 of 100 networks on references other than 1 and 5 (Wilson interval $[21.9,39.6]\%$) and found all ten references, against none outside 1 and 5 for the plain ansatz; the initial amplitude, not the faster-moving output, is what matters. The fixed offset slows training: 45 networks had not converged after 30{,}000 iterations (error above 5\% to every reference), against none for the factor-16 run.
```

## Other places in main-2.tex (local copy line numbers) that the nz result changes
- Conclusion (~l.221): "In our runs it works for $n_z\le2$," → `In our runs it works reliably only for $n_z=1$ (for $n_z=2$ and 3 it depends on the seed),`
- l.196 paragraph: replaced as above.
- Abstract l.34 and l.173, l.218: as above.
- Section 2D l.117: off16 sentence above. The amplitude figure (`figures/amplitude_mechanism.png`) now has the off16 point; push the PNG with the merge. Fig. caption: add "2D frozen copy: $x(1-x)y(1-y)(\mathrm{NN}+15\,\mathrm{NN}_0)$ (off16)." Sec. 5.1 text could add: "In 2D the frozen-copy run lies with the factor-16 run (30\% vs 40\%), so there too the amplitude itself matters."
