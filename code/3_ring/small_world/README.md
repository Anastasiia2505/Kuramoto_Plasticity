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
   That this sorting is what allows synchrony is an interpretation, not tested separately.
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
