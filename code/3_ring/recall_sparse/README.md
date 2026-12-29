# Store-and-cue recall on sparse networks (Dec 29, 2026)

The recall test of `../recall_store_cue`, with coupling and learning only on the edges of a graph and inputs divided by the mean degree k instead of N.
Two questions: do the velocity rules matter more for recall when wiring is sparse, and can modules hold separate memories?

## Small-world networks

Protocol, seeds and scores as in `../recall_store_cue/README.md` (store 300, rest 60, cue 80; 30 of 100 stored, 10 cued, the other 20 scored; K and v frozen
after storage). 48 networks per point, a new Watts-Strogatz graph (`../small_world/sw_model.py`) for each, every recall repeated 4 times with new noise.
Values: last 40 units of the cue, recall noise D = 0.10, 95 % bootstrap interval over networks.

- **Alignment**: mean cosine of uncued stored cells to the cue (1 = in phase, 0 = chance). It drops when recall is late.
- **Locking**: how reproducibly the group takes the same phase relative to the cue, whatever that phase is (bias removed). It ignores lag.
- **Leak, group**: alignment of the 70 unstored cells. **Single cells**: locking of single cells, stored / unstored.
- "glial, scaled" divides the glial signal by the stored fraction 0.3 (alpha_v = 3.33, outside the project's 0 to 1 range), as in the two-memory test.
- "random, short delays" is variant T: random wiring whose edges keep the short length of the lattice edge they replaced.

| Network | Rule | v, stored to stored | Alignment | Locking | Lag (rad) | Leak, group | Single cells |
|---|---|---|---|---|---|---|---|
| all-to-all | none, v = 0.14 | 0.14 | 0.49 [0.48, 0.51] | 0.50 | -0.07 | -0.01 | 0.50 / 0.22 |
| all-to-all | none, v = 0.5 | 0.50 | 0.22 [0.20, 0.25] | 0.62 | -1.20 | -0.01 | 0.62 / 0.34 |
| all-to-all | pairwise | 0.46 | 0.57 [0.55, 0.58] | 0.59 | -0.29 | 0.10 | 0.60 / 0.23 |
| all-to-all | glial | 0.17 | 0.42 [0.40, 0.44] | 0.42 | 0.07 | -0.01 | 0.43 / 0.21 |
| all-to-all | glial, scaled | 0.93 | 0.55 [0.53, 0.56] | 0.71 | -0.68 | -0.00 | 0.71 / 0.31 |
| all-to-all | up/down | 0.50 | 0.37 [0.35, 0.39] | 0.60 | -0.90 | -0.00 | 0.60 / 0.28 |
| k = 10, random (p = 1) | none, v = 0.14 | 0.14 | 0.43 [0.41, 0.45] | 0.43 | -0.04 | -0.00 | 0.50 / 0.29 |
| k = 10, random (p = 1) | none, v = 0.5 | 0.50 | 0.05 [0.01, 0.08] | 0.48 | -1.47 | -0.01 | 0.55 / 0.39 |
| k = 10, random (p = 1) | pairwise | 0.45 | 0.47 [0.45, 0.50] | 0.51 | -0.36 | 0.12 | 0.56 / 0.31 |
| k = 10, random (p = 1) | glial | 0.21 | 0.32 [0.29, 0.34] | 0.33 | 0.20 | -0.00 | 0.42 / 0.27 |
| k = 10, random (p = 1) | glial, scaled | 1.32 | 0.42 [0.40, 0.45] | 0.62 | -0.80 | -0.01 | 0.68 / 0.44 |
| k = 10, random (p = 1) | up/down | 0.55 | 0.25 [0.22, 0.28] | 0.47 | -1.00 | 0.00 | 0.56 / 0.38 |
| k = 10, small world (p = 0.1) | none, v = 0.14 | 0.14 | 0.31 [0.28, 0.34] | 0.60 | -1.02 | 0.01 | 0.66 / 0.47 |
| k = 10, small world (p = 0.1) | none, v = 0.5 | 0.50 | 0.58 [0.55, 0.61] | 0.70 | -0.58 | -0.00 | 0.74 / 0.55 |
| k = 10, small world (p = 0.1) | pairwise | 0.87 | 0.49 [0.46, 0.52] | 0.61 | -0.64 | 0.03 | 0.68 / 0.47 |
| k = 10, small world (p = 0.1) | glial | 0.47 | 0.54 [0.52, 0.57] | 0.64 | -0.55 | 0.01 | 0.69 / 0.49 |
| k = 10, small world (p = 0.1) | glial, scaled | 1.70 | 0.69 [0.66, 0.72] | 0.71 | -0.25 | 0.01 | 0.74 / 0.56 |
| k = 10, small world (p = 0.1) | up/down | 0.66 | 0.63 [0.60, 0.65] | 0.71 | -0.47 | 0.00 | 0.74 / 0.54 |
| k = 10, local ring (p = 0) | none, v = 0.14 | 0.14 | 0.23 [0.20, 0.26] | 0.53 | -1.12 | 0.00 | 0.64 / 0.48 |
| k = 10, local ring (p = 0) | none, v = 0.5 | 0.50 | 0.61 [0.58, 0.63] | 0.66 | -0.41 | -0.00 | 0.70 / 0.55 |
| k = 10, local ring (p = 0) | pairwise | 0.92 | 0.45 [0.42, 0.48] | 0.61 | -0.72 | 0.01 | 0.68 / 0.51 |
| k = 10, local ring (p = 0) | glial | 0.52 | 0.55 [0.53, 0.57] | 0.64 | -0.53 | 0.00 | 0.70 / 0.52 |
| k = 10, local ring (p = 0) | glial, scaled | 1.78 | 0.66 [0.63, 0.69] | 0.68 | -0.18 | 0.01 | 0.72 / 0.55 |
| k = 10, local ring (p = 0) | up/down | 0.68 | 0.63 [0.61, 0.66] | 0.67 | -0.32 | 0.01 | 0.71 / 0.55 |
| k = 10, random, short delays | none, v = 0.14 | 0.14 | 0.16 [0.11, 0.20] | 0.73 | -1.35 | -0.01 | 0.76 / 0.55 |
| k = 10, random, short delays | none, v = 0.5 | 0.50 | 0.73 [0.70, 0.75] | 0.82 | -0.46 | -0.01 | 0.82 / 0.63 |
| k = 10, random, short delays | pairwise | 0.92 | 0.56 [0.52, 0.59] | 0.78 | -0.77 | 0.02 | 0.80 / 0.58 |
| k = 10, random, short delays | glial | 0.52 | 0.66 [0.64, 0.69] | 0.79 | -0.57 | -0.00 | 0.79 / 0.59 |
| k = 10, random, short delays | glial, scaled | 1.81 | 0.80 [0.77, 0.82] | 0.81 | -0.21 | -0.00 | 0.82 / 0.62 |
| k = 10, random, short delays | up/down | 0.68 | 0.77 [0.75, 0.79] | 0.82 | -0.34 | -0.01 | 0.82 / 0.63 |

Untrained networks (K = 0) stay at chance (alignment 0.01). k = 20 and 40 at p = 1, p = 0.3, and D = 0.05 are in `summary_small_world.json`. `figures/small_world_recall.png` shows all eight graphs.

1. **Recall survives sparse wiring.** With 10 random connections per cell instead of 99, alignment falls by 0.07 to 0.18 depending on the rule, and stays far above chance.
2. **Sparseness alone does not make the velocity rules matter more.** With the same long connections (random wiring, k = 10), the gaps between plastic rules are the same as all-to-all:
   change in pairwise minus up/down +0.03 [-0.01, 0.07], pairwise minus scaled glial +0.03 [-0.01, 0.06], pairwise minus v = 0.14 -0.03 [-0.06, 0.00].
   At k = 20 and 40 some changes are detectable but small (at most 0.10, mostly towards smaller gaps). All-to-all already contains those long connections, so the hypothesis as first stated is not supported.
3. **The length of the connections decides which rule is best.** With long connections pairwise has the best alignment of the plastic rules and up/down the worst (up/down and unscaled glial are close at k = 20 and 40).
   With local wiring the order reverses: scaled glial 0.66, up/down 0.63, pairwise 0.45 (pairwise minus up/down -0.19 [-0.22, -0.15]). Random wiring with short delays gives the same reversed order,
   so the cause is delay, not topology. The change happens around p = 0.3.
4. **Most of the differences between rules are about lag.** The differences in locking are smaller. By locking, scaled glial is highest or tied for highest on every graph, all-to-all included (0.71 against 0.59 for pairwise).
   Pairwise wins on long connections because its recall is on time, not because it is stronger.
5. **On long connections pairwise needs its speeds on the right axons.** Shuffling the same speeds among stored-to-stored axons cuts alignment from 0.47 to 0.17 (k = 10, random). On local wiring shuffling does nothing.
6. **Why pairwise is late on local wiring** (`lag_source.py`, 24 networks, D = 0.05). It leaves axons to and from unstored neighbours slow (v 0.32 against 0.63 for up/down from unstored to stored cells). Those neighbours follow the memory late and pull it back.
   Cutting unstored-to-stored connections at recall removes the difference: lag -0.14 (pairwise) and -0.17 (up/down), against -0.78 and -0.34 intact.
7. **Leakage is larger than the earlier test showed.** Averaged over unstored cells, only pairwise leaks on long connections (0.12), as before. But single unstored cells do lock to the cue under every rule, at scattered phases that cancel in the average:
   0.21 to 0.34 all-to-all, 0.27 to 0.44 at k = 10 random, 0.48 to 0.55 on the local ring (stored cells there: 0.64 to 0.72). Local wiring gives stronger recall and less selective recall.
8. **Cells with few stored inputs are the ones that fail** (`by_inputs.py`). Pairwise, k = 10 random: single-cell locking 0.35 with one stored input, 0.61 with 3 to 4, 0.71 with 5 to 6.

## Modular networks

N = 200 on the same ring, four modules of 50 consecutive cells, mean degree 20. A share mu of the links joins different modules (total fixed; 0.75 is close to a random graph).
20 cells per module are its memory; all four are stored during the same 300 units, each with its own rhythm phase redrawn every 10 units. The cue goes to 7 cells of memory 1. 40 networks, 6 repeats, D = 0.10.
In a second version memories 1 and 2 are **linked**: always stored in the same phase, like one event spread over two modules.
Locking is computed inside each network, so a chance phase relation between two memories would count as leakage. Without a cue it is 0 within noise; small negative values are noise after bias removal.

| Rule | Cued memory, alignment at mu = 0 / 0.05 / 0.2 / 0.75 | Its locking, mu = 0.05 | Lag (rad), mu = 0.05 | Other memories, locking, mu = 0.05 | Other memories, mu = 0.75 | Linked partner, mu = 0.05 | Linked partner, mu = 0.2 |
|---|---|---|---|---|---|---|---|
| none, v = 0.14 | 0.25 / 0.25 / 0.25 / 0.11 | 0.56 | -1.09 | 0.05 [-0.06, 0.10] | 0.05 [0.03, 0.07] | 0.06 [-0.08, 0.12] | -0.04 [-0.09, 0.06] |
| none, v = 0.5 | 0.64 / 0.62 / 0.57 / 0.17 | 0.77 | -0.64 | -0.04 [-0.13, 0.13] | 0.07 [0.06, 0.09] | not run | not run |
| pairwise | 0.71 / 0.69 / 0.62 / 0.17 | 0.75 | -0.40 | 0.07 [-0.10, 0.14] | 0.06 [0.04, 0.07] | -0.08 [-0.18, 0.15] | 0.15 [-0.08, 0.23] |
| glial | 0.54 / 0.49 / 0.42 / 0.09 | 0.66 | -0.73 | 0.07 [-0.09, 0.13] | 0.05 [0.03, 0.06] | not run | not run |
| glial, scaled | 0.76 / 0.74 / 0.64 / 0.17 | 0.79 | -0.36 | -0.02 [-0.14, 0.14] | 0.07 [0.05, 0.08] | 0.09 [-0.15, 0.21] | 0.22 [0.12, 0.29] |
| up/down | 0.68 / 0.64 / 0.57 / 0.17 | 0.77 | -0.58 | -0.04 [-0.13, 0.12] | 0.08 [0.06, 0.10] | 0.08 [-0.14, 0.19] | 0.22 [0.12, 0.29] |

1. **Each module stores and recalls its own memory**, under every rule, and a few cross-links hardly matter: alignment falls by 0.05 or less up to mu = 0.05 and by about 0.1 at mu = 0.2.
2. **No leak into the other modules was detected up to 20 % cross-links**, for any rule. The test can miss locking below about 0.15. In a random graph a weak leak appears (0.05 to 0.08) and recall itself collapses,
   mainly because each cell then has only about 2 inputs from its own memory instead of 8.
3. **The same isolation blocks useful spread.** Links between linked memories are learned strongly (K 0.79 to 0.86 for scaled glial and up/down, mean |K| 0.74 for pairwise), yet cueing one memory does not recall the partner at 2 to 5 % cross-links. It starts at 10 to 20 % and is weak
   (scaled glial and up/down 0.22 at mu = 0.2; pairwise 0.15, not separable from 0). A cue five times longer does not help at mu = 0.05 (`run_long_cue.py`, D = 0.05).
   Likely reason, not tested: the partner module synchronises itself (R about 0.8 without help) at its own phase and speed, and 3 links per 20 cells are too weak to shift it.
4. **The modules' wiring is short, so the ranking follows the local case**: scaled glial has the best alignment (0.74 at mu = 0.05), then pairwise (0.69), up/down (0.64), glial (0.49), and v = 0.14 the worst (0.25). Pairwise is not late here, unlike on the local ring.
5. **Compared with overlapping groups** (`../recall_store_cue`, two memories): there, shared cells carried the leak and every rule let it through. Here memories share no cells, only links, and nothing measurable passes. Different setup (40 % of a module stored, stored together), so this is a comparison of patterns, not of numbers.

## Limits

- Differences between rules are often differences in lag. Alignment treats a tight but late recall as poor; which score is right depends on whether timing matters for the readout.
- Groups of 30 in a k = 10 graph leave about 3 stored inputs per cell. Other group sizes and group layouts were not run.
- The memory itself synchronises without a cue at low noise, so "recall" here means the cue sets the phase of a self-sustained group, as in the earlier test.
- K and v are frozen after storage; links are symmetric; all couplings may be negative. One value of alpha_v, rho and eps_s = 0.02.
- Inputs are divided by the mean degree, not each cell's own degree, so well-connected cells get more drive.
- Leakage to unstored cells inside a module was only scored as a group average (0.03 to 0.08), which hides scattered phases (see small-world point 7).
- N = 200 in the modular runs against 100 elsewhere, and glial with the scaled signal uses alpha_v outside the project's range.

## Files

Scripts are here; numbers, figures and raw scores (`raw/`) are in `results/3_ring/recall_sparse/`.

- `sparse_model.py`: kernel. `python sparse_model.py check`: on the complete graph it matches `../recall_store_cue/recall_model.py` to 1e-13 for all rules, with drive and noise on.
- `run_sparse.py`, `analyse_sparse.py` (needs `../small_world`): small-world runs and statistics, `summary_small_world.json`. The all-to-all reference reproduces the earlier table within its intervals.
- `run_modular.py separate|linked`, `analyse_modular.py`: `summary_modular.json`. `run_long_cue.py`, `analyse_long_cue.py`: `summary_long_cue.json`.
- `lag_source.py`, `by_inputs.py`: the two follow-up checks. `figs.py`: `figures/`. `raw/`: raw scores. `ring_visual/`: ring pictures and animations of one typical run.
