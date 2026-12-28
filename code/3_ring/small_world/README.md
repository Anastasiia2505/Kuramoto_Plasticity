# Small-world networks with the three velocity rules (Dec 22, 2026)

The ring model of `../figure7` to `../figure9_10_*` is all-to-all: the ring only sets distances. Here each oscillator is connected to
k = 10 others by a Watts-Strogatz graph (`topology.py`), rewired with probability p from ring lattice (p = 0) to random (p = 1).
Coupling and plasticity exist only on the edges, and sums are divided by k instead of N. Equations are at the top of `sw_model.py`.

**Two lengths for shortcuts.** G: ring distance between the ends (a shortcut is a long axon with a long delay).
T: a rewired edge keeps the length of the lattice edge it replaced (topology changes, delays do not).

## Files
- `sw_model.py` model, classifier, measures. `run_sweeps.py` sweeps. `plot_small_world.py` figures. `shortcut_split.py` one extra analysis
- `tests.py`, `check_convergence.py` + `convergence.json`: checks
- `figures/phase_profiles_G.png`, `phase_profiles_T.png`: **phase profiles** for every rule and speed, p from 0 to 1, next to all-to-all
- `figures/states_vs_p.png`, `sync_vs_p.png`: share of trials per state, and synchrony R, against p
- `figures/state_maps_G.png`, `state_maps_T.png`: Figure 7 type maps at p = 0, 0.01, 0.1, 1 and all-to-all
- `figures/coupling_matrices_G.png`: K_ij. `shortcut_fate.png`: K, v and delay of shortcuts and lattice edges
- `figures/control_no_plasticity.png`: fixed against plastic coupling. `states_vs_k.png`: k = 4 to 40
- `figures/profiles_vs_graph_distance.png`: one rule, profile against graph distance
- `results/trials.csv.gz` (one row per trial), `phase_offsets.npz` (same row order, milliradians), `summary.json` (mean per point)

## Constants
N = 100, L = 1, k = 10, omega ~ N(1, sd 0.01), alpha_s = 1, eps_s = 0.1, K(0) = 1, v(0) = 0.14, dt = 0.01, 19000 steps, 50 trials per
point, seeds 5000-5049, a new connected graph per seed (own random stream, so omega and theta(0) never change with p).
alpha_v 0 to 1 with v >= 0.1 (pairwise, glial with A_i of the receiver); rho 0 to 10 with v from 0.02 to 1 (myelination / demyelination).
Same classifier as Figures 7-10. The delay buffer is written before it is read.
Sweeps: all alpha_v or rho at eps_v = 0.06 and p = 0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1; eps_v = 0, 0.02 ... 0.10 at p = 0, 0.01, 0.1, 1;
k = 4, 20, 40 at p = 0 and 0.1 (variant G). "Slow, medium, fast" below are alpha_v = 0, 0.3, 0.9 (pairwise), 0.1, 0.6, 1 (glial), rho = 0.14, 1, 4.

## Checks
- k = 99 with 1/N reproduces 60 of 60 saved all-to-all trials (same label, profiles within 0.0005 rad).
- Graph statistics match the plan (path length halved and clustering 0.75 of the lattice value at p = 0.1).
- 4 times longer runs: 185 of 210 labels unchanged. Half the time step: 203 of 210. Changes are between neighbouring labels in mixed cells.

## Findings
R = |mean exp(i theta)|: 1 is full synchrony. Numbers are at eps_v = 0.06, 50 trials.

1. **Without plasticity the textbook small-world effect appears; plastic coupling removes it.** With K = 1 fixed and short shortcuts (T), full
   synchrony goes from 28 of 50 trials (p = 0) to 50 of 50 (p >= 0.3), because shortcuts destroy the waves. With plastic K, median R stays at
   0.4 to 0.6 for every p. Edges between opposite groups learn K near -1, so the split supports itself.
2. **Fewer neighbours change more than a few shortcuts do.** On the lattice no state reaches 45 % of the trials, for any rule or speed (except rho = 0, which is erratic in all 50), where all-to-all had one
   state in at least 70 % of trials at 33 of 38 points. Profiles are smooth blocks along the ring that jump by about pi at the borders: about 10 of the 100 neighbouring pairs
   are more than 90 degrees apart, against about 50 when two groups are scattered along the ring.
3. **p = 0.001 to 0.1 changes little.** Median R stays between 0.35 and 0.50 in all rules. There is no sharp small-world transition.
   The change comes between p = 0.1 and 1.
4. **At p = 1 with long shortcuts (G) most all-to-all states come back, with 10 instead of 99 neighbours.**

   | Rule, speed | p = 0 | p = 1 | all-to-all |
   |---|---|---|---|
   | pairwise, slow | mixed | {1.5,d} 48 | {1.5,d} 50 |
   | pairwise, medium | mixed | erratic 42 | {1,s} 34 |
   | pairwise, fast | mixed | {0,s} 49 | {0,s} 50 |
   | glial, slow | mixed | {1.5,d} 48 | {1.5,d} 50 |
   | glial, medium | mixed | {0.5,d} 31, erratic 18 | {0.5,d} 50 |
   | glial, fast | mixed | {0,d} 48 | {0.5,d} 31, {0,d} 19 |
   | up/down, slow | mixed | erratic 40, {1.5,d} 10 | {1.5,d} 47 |
   | up/down, medium | mixed | {0.5,d} 33, erratic 16 | {0.5,d} 49 |
   | up/down, fast | mixed | {0,d} 47 | {0,d} 49 |

   The wave profiles at p = 1 are much noisier than in all-to-all.
5. **In a strongly rewired network, waves survive only if shortcuts are long.** With short shortcuts (T) at p >= 0.3 every rule gives only {0,s} and {0,d}
   (one stray trial in 900 at the points above). In these runs both labels mean two groups half a cycle apart; {0,s} is the uneven version.
6. **The rules differ only when there are many long shortcuts and fast axons.** At p = 1 (G) median R is 0.67 for pairwise, 0.10 for glial and 0.18 for
   up/down. At p <= 0.1 all three are between 0.38 and 0.50.
7. **The pairwise rule does not speed up all shortcuts, it sorts them.** Mean shortcut speed is 0.39 against 0.6 to 0.8 on lattice edges.
   Shortcuts with K > 0 reach 0.53 to 0.57, those with K < 0 stay at the floor 0.10, and the two kinds have the same length. At p = 1, 38 % of connected
   in-phase pairs have negative K, as in all-to-all (41 %). Glial and up/down give shortcuts and lattice edges the same speed.
   That this sorting is what allows synchrony was tested on Dec 28, see "Does sorting the axons cause the pairwise synchrony?" below.
8. **Learning weakens shortcuts on average** (mean K 0.04 to 0.3 against about 0.7 on lattice edges up to p = 0.1), but by splitting them into K near
   +1 and -1, not by switching them off.
9. **More neighbours without rewiring also brings the states back.** At k = 40, p = 0, slow axons already give {1.5,d} in 45 to 49 of 50 trials.
10. **State maps** (`state_maps_G.png`). At p = 1 the states follow the same order as all-to-all as axons get faster, but borders move and erratic bands
   appear between them. The most frequent state equals the all-to-all one at 43 of 60 grid points (pairwise), 28 of 60 (glial) and 43 of 55 (up/down),
   for eps_v >= 0.02. The glial rule loses its {1,d} band and reaches {0,d} at alpha_v = 0.9, earlier than all-to-all.
   At p = 1 the state depends little on eps_v. In T at p = 1 the same maps are almost all {0,s} (rho = 0 stays erratic).

## Against the hypotheses in the plan
- Shortcuts kill the waves first: yes with fixed K and short shortcuts. With long shortcuts the opposite happens, waves become more common.
- Shortcuts with long delays lower synchrony: yes, except for the pairwise rule with fast axons.
- Hebbian K depresses shortcuts: yes on average (finding 8).
- Pairwise rescues synchrony and the other rules do not: yes, but only at large p, and by sorting shortcuts rather than speeding them all up.

## Caveats
- Labels at p = 0 to 0.1 are mixed: the most frequent state is often under 40 % of trials, so single profiles are examples, not typical results.
- Labels with m > 0 assume ring order and mean less at large p. The {1.5,d} and {0.5,d} labels at p = 1 have scores of only about 0.4 to 0.55.
- The run length is the paper's. Lattice phases are still drifting slowly at the end; 4 times longer runs give the same picture.
- omega sd 0.01 and v_max = 1 are the working choices of Figures 8 to 10. The plan text says sd 0.1.
- Plan items not run: no-delay and fixed-delay sweeps (S1, S2), the Figure 1 analogue (S3b), variants C and S, and p = 1 for k other than 10.

## Where things are in this repo
- Code (this folder): the scripts listed under Files.
- Results: `results/3_ring/small_world/`. `figures/` above is `figures/` there; the files called `results/...` above and
  `convergence.json` are directly in that folder.
- `../figure7` above refers to `karimian_figure7/` here.
- The all-to-all references are the Figure 8 runs in `results/3_ring/figure8_pairwise/sd0.01_50trials/`, `figure8_glial/sd0.01/`
  and `figure8_myelin_updown/results_sd0.01_vmax1/`.
- To redraw from the saved trials: `python code/3_ring/small_world/plot_small_world.py`. Checks: `python code/3_ring/small_world/tests.py`
- The sweeps write raw lines to `results/3_ring/small_world/raw/` (not in the repo); `run_sweeps.py pack` turns them into the saved files.
- `sorting_test/` below: code here, data in `results/3_ring/small_world/sorting_test/`. The Figure 7 to 9 and nearby-shortcut data are directly in
  `results/3_ring/small_world/`.

# Figures 7, 8 and 9 for small-world networks (Dec 28, 2026)

`figures7_9_small_world.py` (`run`, then `plot`); k = 10, variant G, eps_v = 0.06, 50 trials (all-to-all matrices rerun with the saved seeds).
- `figures/fig7_small_world_maps.png`: state maps at p = 0.1, p = 1 and all-to-all, from the saved sweeps. p = 0 and 0.01 are in `state_maps_G.png`.
- `figures/fig8_9_small_world_pairwise.png`, `_glial.png`, `_updown.png`: K (Figure 8) and v (Figure 9) of the same trial, at the points A, B, C.
- `figures/fig8_9_vs_distance.png`: share of K < 0 and mean v against ring distance, averaged over 50 graphs.
- `results/fig8_9_stats.json`: states, R, speeds by sign of K for one fixed graph (`one`) and one graph per trial (`many`).

**One fixed graph.** The matrices use graph seed 5000 for all rules and speeds (chosen before looking), with 50 different omega and theta(0). At p = 0.1
the most frequent state on this graph is not always the one over 50 graphs (for example fast glial axons: {0,d} 26 of 50 here, {0,s} 20 of 50 over graphs).

**What they show**
1. The matrices of the lattice part at p = 0.1 look nearly the same for all rules in K: positive blocks along the ring with negative borders. All-to-all stripes cannot be seen,
   because the band is only 5 neighbours wide on each side.
2. At p = 1 a raw matrix looks like noise, even where 49 of 50 trials agree on the state. The matrix is not informative there; the distance figure is.
3. Against distance the pairwise rule keeps its all-to-all structure: with fast axons, speed falls from 0.80 to 0.23 (p = 0.1), 0.64 to 0.28 (p = 1) and 0.72 to 0.25 (all-to-all)
   from the shortest to the longest edges, and v is 0.58 to 0.86 where K > 0 but 0.10 where K < 0.
4. Glial and up/down speeds are flat in distance and equal for both signs of K in every network, as in all-to-all.

# Does sorting the axons cause the pairwise synchrony? (Dec 28, 2026)

`sorting_test/`: pairwise rule, alpha_v = 0.9, eps_v = 0.06, variant G, 50 trials. `sw_model.py` there is the same kernel with switches; with none on
it reproduces the saved R exactly. Median R (trials with R > 0.5):

| Speeds follow | p = 0.3 | p = 1 | mean v at p = 1, K > 0 / K < 0 |
|---|---|---|---|
| the axon's own signal (pairwise rule) | 0.59 (35) | 0.67 (44) | 0.59 / 0.10 |
| the signal of another axon of the same cell (`swapped`) | 0.26 (6) | 0.10 (0) | 0.37 / 0.37 |
| the mean signal of the cell (`pooled`) | 0.39 (21) | 0.22 (0) | 0.20 / 0.14 |
| the size of its own signal, no sign (`unsigned`) | 0.32 (12) | 0.12 (0) | 0.58 / 0.56 |
| own signal, then speeds frozen for as long again (`freeze`) | 0.61 (32) | 0.50 (25) | 0.56 / 0.22 |
| the same, but frozen speeds exchanged within each cell (`freeze+swap`) | 0.48 (24) | 0.15 (0) | 0.43 / 0.37 |

Swapping keeps the overall speed about the same (0.37 against 0.40 at p = 1) and removes only the match between speed and coupling, and synchrony goes.
So finding 7's interpretation holds at this speed: the sorting is needed for synchrony, strongly at p = 1 and partly at p = 0.3.
Not tested: other speeds, p <= 0.1, variant T.

# A second small-world configuration: shortcuts that favour nearby oscillators (Dec 28, 2026)

`run_near_shortcuts.py` (`graphs`, `run`), `plot_near_shortcuts.py`; `results/near_shortcuts.csv.gz`, `near_shortcuts_stats.json`, `figures/near_shortcuts_sync.png`.
A Watts-Strogatz shortcut lands anywhere with equal probability. Here a rewired edge picks its new end with probability ~ d^-a, d = ring distance
(Kleinberg 2000), which is closer to real wiring, where long axons are rare. a = 0 is the network above and reproduces its 1350 saved trials exactly.
Same k = 10, seeds, eps_v = 0.06 and variant G lengths; a = 0, 1, 2, 3 and p = 0.1, 0.3, 1 for all rules and speeds, 50 trials (5,400 in total).

With a = 2 the network stays small-world even at p = 1: clustering 0.44 and path length 0.46 of the lattice values (a = 0: 0.14 and 0.41), mean edge length 0.073 (a = 0: 0.265).

Median R with fast axons at p = 1 (trials with R > 0.5):

| a | pairwise | glial | up/down |
|---|---|---|---|
| 0 | 0.67 (44) | 0.10 (0) | 0.18 (2) |
| 1 | 0.62 (32) | 0.19 (4) | 0.31 (14) |
| 2 | 0.61 (34) | 0.41 (19) | 0.43 (22) |
| 3 | 0.52 (28) | 0.46 (19) | 0.50 (26) |

1. The gap between the rules closes as shortcuts get shorter: the two myelin rules gain synchrony and the pairwise rule loses some. So the pairwise advantage depends on long connections.
2. The pairwise rule still sorts at a = 3 (shortcuts 0.80 where K > 0, 0.10 where K < 0), but fewer shortcuts have K < 0 (22 % against 39 %).
3. At p = 0.1 the choice of a changes little (median R 0.32 to 0.50 for every rule).
4. Slow axons lose the clear {1.5,d} wave at p = 1: 48 of 50 trials at a = 0, 28 at a = 2 (pairwise, alpha_v = 0). It needs long delays.

The spread between trials is wide for a >= 2 (middle half of R about 0.2 to 0.65), so differences of 0.1 between rules there should not be read as real.
