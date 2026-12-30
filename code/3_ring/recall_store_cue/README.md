# Store-and-cue recall test (Dec 23, 2026)

Can a stored group of oscillators be brought back by stimulating part of it, and does the velocity rule change how well or how
precisely it comes back? First, minimal version: N = 100 ring, all-to-all, 32 networks per condition.

## Protocol

1. **Store** (300 time units): 30 randomly placed oscillators get a common rhythm (drive F = 2, frequency 1). All oscillators have phase noise
   D = 0.2. K starts at 0, v at 0.14, and both learn (eps_s = 0.02, eps_v = 0.05).
2. **Rest** (60): drive off, all phases scrambled, K and v frozen.
3. **Cue** (80): 10 of the 30 get the rhythm again.
4. **Release** (40): cue off.

Every recall is run twice with the same phases and noise, with and without the cue. Scores use only the 20 stored oscillators that were
not cued: R (how synchronous they are; about 0.2 is chance for 20) and alignment (mean cosine of their phase to the cue; 0 is chance).
Unstored oscillators are scored the same way. Values below are means over the last 40 units of the cue, with 95 % bootstrap intervals over networks.

Speed rules: pairwise (per axon, alpha_v = 1), glial A_i (receiver, alpha_v = 1), up/down (rho = 4, v_max = 1), and two controls without speed
plasticity: v = 0.14 and v = 0.5. The second matches the mean speed inside the assembly under the pairwise rule (0.46) and up/down (0.50).

## Results (recall noise D = 0.10, cue on)

| Rule | v in assembly | R, no cue | R gain from cue | Alignment | Lag behind cue (rad) | Unstored alignment |
|---|---|---|---|---|---|---|
| none, v = 0.14 | 0.14 | 0.39 | +0.15 | 0.48 [0.43, 0.53] | -0.13 [-0.26, 0.01] | 0.00 |
| none, v = 0.5 | 0.50 | 0.58 | +0.09 | 0.24 [0.19, 0.29] | -1.17 [-1.25, -1.08] | 0.00 |
| pairwise | 0.46 | 0.52 | +0.14 | 0.58 [0.54, 0.62] | -0.32 [-0.43, -0.21] | 0.10 |
| glial | 0.17 | 0.36 | +0.10 | 0.40 [0.36, 0.45] | -0.05 [-0.18, 0.09] | 0.01 |
| up/down | 0.50 | 0.49 | +0.17 | 0.38 [0.32, 0.44] | -0.87 [-0.99, -0.74] | 0.02 |

1. **Partial pattern completion happens under every rule, including no speed plasticity.** Untrained networks stay at chance (alignment -0.02).
   So the coupling is what makes recall possible; the speed rule changes its quality.
2. **The pairwise rule recalls best**, ahead of v = 0.14 (paired difference in alignment +0.10 [0.04, 0.16]). Glial is worse than v = 0.14
   (-0.08 [-0.11, -0.04]) and so is up/down (-0.10 [-0.19, -0.02]). The order pairwise > v = 0.14 > glial also holds at D = 0.14.
3. **Speed itself does not sharpen timing; uniform speed makes recall late.** With v = 0.5 everywhere the assembly locks about as tightly as with the pairwise rule
   (R 0.66 both) but about 1.2 rad behind the cue. Reason, checked without a cue: positive couplings with short non-zero delays slow the shared rhythm
   (by 0.071 for v = 0.5, 0.038 up/down, 0.011 pairwise, about 0 for v = 0.14 and glial), and a slower group trails its cue.
   The pairwise rule gets the same summed coupling into each member (0.19) with far less slowing, so it keeps the strength without most of the lag.
4. **Per-neuron rules can support selective recall of one group.** Unstored oscillators stay at chance under glial and up/down. The per-axon pairwise rule is the one that leaks:
   unstored oscillators align weakly with the cue (0.10; 0.16 at D = 0.05). **Corrected on Dec 29:** this holds only for the group average.
   Single unstored oscillators follow the cue under every rule, at scattered phases that cancel in the average (`../recall_sparse/README.md`, small-world point 7). This contradicts the simple prediction that per-neuron rules cannot be selective.
   With two separate stored groups, cueing A raises R of A by 0.12 to 0.15 and of B by at most 0.05.
5. **Learned speeds are part of the memory where they moved.** Keeping K but resetting v to 0.14 lowers alignment from 0.58 to 0.35 (pairwise) and from 0.38 to
   -0.11 (up/down). Glial does not change (0.40, 0.39), because its speeds hardly left 0.14.
6. **Recall is not a switch.** Below D of about 0.1 the group re-synchronises with no cue at all (R 0.84 to 0.88 at D = 0.05), so there the cue only sets its phase.
   At D = 0.18 and above little is left. After the cue ends, R falls back towards the no-cue level within about 40 units.
7. **If K and v keep learning after storage, the memory is mostly gone** by the time of the cue (alignment 0.08 to 0.14 at D = 0.10).
8. More cued members give better recall, with no threshold (`cuesize`: 3, 6, 10, 15 of 30).

No clear evidence that any plastic rule makes recall *faster*: the intervals for the rise time of pairwise (12.8 to 18.0) and v = 0.14 (15.1 to 21.4) overlap,
and rise times of strongly lagging conditions are not comparable.

## Choices that affect the result

- **eps_s = 0.02, not the project's 0.1.** With 0.1 noise is also learned. Repeating storage with 0.1 (`storefast`) keeps pairwise's lead over up/down, glial and v = 0.5, but
  pairwise and v = 0.14 become equal (0.58, 0.57) and the pairwise leak grows (0.25). So the advantage over v = 0.14 is not robust to this choice.
- **Storage noise D = 0.2.** With D of 0.1 or less the unstored oscillators also bind to each other during storage.
- **The 1/N in A_i.** A group of 30 in 100 gives A_i of at most about 0.3, so glial speeds stay near 0.17. The weak glial result is partly this scaling, not only the rule being per neuron.
- K and v are frozen after storage, as a stand-in for consolidation. `consolidation/` tests a slow reference weight instead.
- One value of alpha_v, rho, group size and group layout. In these runs the two stored groups do not overlap; overlap is tested below.
- Not included: a rule driven by the lateness of each input (S_ij = sin(Psi_i - theta_j')).

## Two memories that share cells (Dec 23)

Groups A and B have 30 oscillators each and share 0, 6, 12 or 15. The cue goes to 10 oscillators that belong to A only. 40 networks per point.
Same settings as above, with two changes that sharing forces:

- A shared cell cannot follow two rhythms at once, so A and B are driven **in turn** (10 units each, 15 turns each, new random drive phase every turn;
  which group is stored last alternates between networks).
- Each memory then gets half the storage time and is weaker, so recall is tested at lower noise (D = 0.05 and 0.07; at 0.10 a pilot gave almost no recall).

Score: **locking**, the size of the mean over networks of a group's order parameter relative to the cue. It ignores a constant lag, so rules with different lags are
comparable. Chance is about 0.05 (never below 0, so small values are inflated). D = 0.05:

| Rule | A, 0 shared | A, 15 shared | B, 0 shared | B, 15 shared | A minus B, 15 shared |
|---|---|---|---|---|---|
| none, v = 0.14 | 0.45 | 0.43 | 0.05 | 0.20 | 0.24 [0.14, 0.32] |
| none, v = 0.5 | 0.55 | 0.50 | 0.11 | 0.28 | 0.22 [0.10, 0.34] |
| pairwise | 0.50 | 0.40 | 0.20 | 0.22 | 0.19 [0.09, 0.29] |
| glial | 0.34 | 0.38 | 0.09 | 0.16 | 0.21 [0.12, 0.30] |
| up/down | 0.34 | 0.42 | 0.07 | 0.15 | 0.27 [0.16, 0.38] |
| glial, signal scaled (below) | 0.35 | 0.45 | 0.06 | 0.17 | 0.27 [0.17, 0.38] |

1. **Every rule recalls the right memory.** A locks to the cue more than B at every overlap and both noise levels (all intervals of A minus B are above 0).
2. **Every rule also drags in part of the other memory once cells are shared.** The shared cells follow the cue (0.35 to 0.45 at 15 shared) and pull B with them. The rise in B with
   overlap is clear without speed plasticity (+0.15 [0.04, 0.21] at 15 shared) and of similar size but at the edge of the noise for glial and up/down at D = 0.05
   (up/down is clear at D = 0.07). The coupling carries the leak, and no speed rule prevents it.
3. **The prediction that per-neuron rules fail when cells are shared is not supported.** Up/down and scaled glial are at least as selective as pairwise: difference in A minus B at 15 shared
   +0.08 [-0.01, 0.18] and +0.09 [-0.01, 0.18]. This is not evidence that they are better.
4. **The pairwise rule loses the most from overlap.** Its recall of A falls from 0.50 to 0.40 (-0.10 [-0.17, -0.02]; -0.07 [-0.14, 0.00] at D = 0.07), and B already follows a little with
   no shared cells (0.20), as do oscillators in neither memory (0.09). Its lead in the one-memory test is gone.
5. **As tested, the glial rule was barely plastic.** Its signal is divided by all 100 oscillators, so speeds sat at the floor (0.10). It was therefore rerun with the signal divided by the group
   size (alpha_v = 3.33, outside the project's 0 to 1 range): speeds become 0.23 and 0.48 in shared cells, and the conclusion stays the same. Only D = 0.05 was rerun.

Limits: differences between rules are small against the scatter over networks; all groups are scattered at random on the ring; at 15 shared only 5 A cells are left to score; a cue that
includes shared cells, which would be ambiguous between A and B, was not tested.

## Files

Scripts are here; numbers and figures are in `results/3_ring/recall_store_cue/`. The raw time courses (`raw/*.npz`, 190 MB) are not in the repository;
`run_recall.py` and `run_overlap.py` write them again, and the `analyse*.py` scripts and `figs.py` need them.

- `recall_model.py`: kernel (the `../figure_glial_perconn` one plus drive and noise). `python recall_model.py check`: with drive and noise off it matches that kernel for
  pairwise and glial to 3e-8. That older script (`Ring_glial_perconn.py`) is not in this repository, so set `PERCONN` to its folder to repeat the check. The up/down branch was not compared with its older kernel.
- `run_recall.py single|cuesize|plastic|storefast|pair`: the runs. `analyse.py intrinsic`, then `analyse.py`: statistics. `figs.py`: figures.
- `run_overlap.py`, `analyse_overlap.py`, `analyse_glial_scaled.py`: the two-memory runs, statistics and figures (`overlap_leak.png`, `overlap_phase_profiles.png`); `summary_overlap*.json`: numbers.
- `summary.json`: every number with its interval. `raw/`: time courses.
- `figures/`: `phase_profiles.png` (one network, chosen as the closest to the medians), `recall_traces.png`, `noise_sweep.png`, `controls.png`
