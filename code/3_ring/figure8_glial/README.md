# Figure 8 (Karimian et al. 2019) with the glial velocity rule (Dec 22, 2026)

Figure 8 is not a new simulation. It is the coupling matrix K_ij, averaged over the last 100 steps, from the same
runs as Figure 7 (Scenario III: K and v both plastic). Panel a is the state map, panels b to e show one K matrix per
state, and Fig. S3c shows the matrix at every grid point. Here Eq. 5 is replaced by the glial rule; nothing else changes.

    A_i(t)   = |(1/N) sum_j K_ij exp(i theta_j(t - tau_ij))|
    dv_ij/dt = eps_v (alpha_v A_i - v_ij),   v_ij >= 0.1

## Files

- `Ring_figure8_glial.py`: simulation, classification and figures (resumable; `--plot` redraws from saved files)
- `count_stripes.py DIR`: counts weak-coupling stripes in the saved matrices
- `results_sd0.01_sender/`: the A_j variant, 10 trials per point (last section)
- `results_sd0.01/`: main result, 50 trials per point. `results_sd0.1/`: the frequency spread of our Figure 7 reruns, 33 trials per point
  - `fig8_glial_main.png`: map, then K_ij, phase profile and cluster-sorted K_ij for each state
  - `fig8_glial_profile_grid.png`: phase profile at every grid point (S3b analogue)
  - `fig8_glial_K_grid.png`, `fig8_glial_K_sorted_grid.png`: K_ij at every grid point (S3c analogue), in ring order and sorted by cluster
  - `trials.jsonl`, `voting_paper.json`, `K_summary_by_state.json`, `K_representatives.npz` (one matrix per state and grid point)

## Constants

| Quantity | Value | Source |
|---|---|---|
| N, L, dt | 100, 1, 0.01 | paper |
| steps | 19000 coupled; the 1000 uncoupled steps enter as free-running phase history | paper |
| K rule | alpha_s = 1, eps_s = 0.1, K(0) = 1 | paper |
| v(0), floor | 0.14 (T = L/v about 7), 0.1, no ceiling | paper |
| omega | N(1, sd 0.01) | paper prints N(1, 0.01); see below |
| alpha_v | 0, 0.1, 0.14, 0.2 ... 1, then 2, 5, 10 | see below |
| eps_v | 0, 0.01 ... 0.10 | paper |
| trials, seeds | 50, seeds 5000 + k | same as Figure 7 reruns |
| classifier | m in {0, 0.5, 1, 1.5, 2}, both directions, r2 = abs(r' - r1), erratic below 0.3, 70 % / 50 % vote | same as Figure 7 reruns |

The network is all-to-all; the ring only sets the distances and so the delays. The delay buffer is written before it is read.

Two readings of the paper that matter:
- **omega spread.** N(1, 0.01) could be a standard deviation of 0.01 or a variance of 0.01 (sd 0.1). Our Figure 7 reruns used sd 0.1.
  sd 0.01 is used here, for all three rules, because it gives the clean stripes and zigzag profiles printed in the paper.
- **alpha_v axis.** The main-text maps label it 0 to 10, but the supplement labels the same 11 columns 0 to 1, and the velocities in
  Fig. 9 stay below 1. So 0 to 1 is most likely the real range. 2, 5 and 10 are included to cover the other reading.

Check: with sd 0.1, all 1,419 trials shared with `../figure7_myelin/results_glial` give identical labels and phase profiles.

## Findings (sd 0.01)

| Region (eps_v >= 0.03) | State | mean v | K_ij |
|---|---|---|---|
| eps_v = 0, any alpha_v | {1,d} | 0.14 | 2 weak stripes |
| alpha_v 0 to 0.2 | {1.5,d} | 0.10 to 0.14 | 3 weak stripes |
| alpha_v 0.3 to 0.4 | {1,d} | 0.21 to 0.25 | 2 weak stripes |
| alpha_v 0.5 to 0.9 | {0.5,d} | 0.35 to 0.59 | 1 weak stripe |
| alpha_v 1 | {0.5,d}, turning into {0,d} from eps_v = 0.07 | 0.72 | mixed |
| alpha_v 2 to 10 | {0,d} | about alpha_v | no stripes; two blocks at +1 and -1 |

1. **The paper's 2m rule for stripes holds.** m = 1.5, 1, 0.5, 0 gives 3, 2, 1, 0 stripes of weak coupling. Among the saved
   matrices this is 40/40 for {1.5,d}, 29/29 for {1,d}, 63/70 for {0.5,d} and 52/52 for {0,d}.
2. **K_ij is one-directional in the wave states and symmetric in {0,d}.** Mean |K_ij - K_ji| is about 1.0, 1.0 and 0.8 for m = 1.5, 1, 0.5,
   and 0.001 for {0,d}. The stripes sit only on the side where travel around the ring and delay do not cancel.
3. **In {0,d}, K_ij is just two clusters.** Coupling is +1 inside a cluster and -1 between clusters, and members of the two clusters are
   scattered along the ring. It looks like a plaid in ring order and a clean 2 x 2 block after sorting. Mean K is near 0 because
   the two signs cancel, not because the coupling is weak (mean |K| = 0.998).
4. **{0,s} is not a real single cluster here.** It is never the most frequent state (at most 17/50, at alpha_v = 10, eps_v = 0.10), and all 154 trials with
   that label still contain a second cluster (4 to 32 oscillators, median 19) with negative coupling to the first (median -1.0). They are uneven {0,d} states.
5. **No erratic trials** in 7,550 at sd 0.01. At sd 0.1 they appear at the borders (alpha_v 0.4, 0.9, 1).

## Compared with the paper's Figure 8

- Same: {1,d} at eps_v = 0, {1.5,d} at the lowest alpha_v, and their striped matrices.
- Different on the 0 to 1 axis: the paper goes from {1,d} at 0.1 to {0,d} at about 0.2 to 0.5, then {0,s}. The glial rule adds a wide
  {0.5,d} region and reaches {0,d} only at alpha_v of about 1 or more. The Figure 7 result that the glial rule "reproduces the red band"
  used the 0 to 10 labels, so it depends on which axis is right.
- Different at high alpha_v: no {0,s} region.
- Likely reason (interpretation, not tested separately): the paper gets {0,s} because v_ij is slow between clusters and fast within them,
  so opposite clusters can sit at nearly the same phase. The glial rule gives every connection in row i the same v, so it cannot
  treat the two clusters differently. Raising alpha_v only shortens all delays together, and the clusters stay pi apart.

## Which end of the axon drives the speed

The Figure 7 and 8 scripts call row i the "source axon", but in the phase equation oscillator i receives from j with delay d_ij / v_ij.
So A_i is the activity arriving at i, and it sets the speed of all connections coming into i. The main results here use that rule
unchanged, exactly as in the Figure 7 glial runs. The other option, v_ij driven by the sender's activity A_j, was run for comparison
(`DRIVE=sender`, `results_sd0.01_sender/`, first 10 of the same seeds):

- alpha_v 0 to 1: the same sequence of states and the same stripes. Only cells on the borders between states change.
- alpha_v 5 and 10: the most frequent label changes from {0,d} to {0,s} (for eps_v >= 0.03, 104/160 trials with A_j, 28/160 with A_i).
  These are still two anti-phase clusters, only more uneven: the smaller one has a median of 21 oscillators instead of 38, never fewer than 4,
  and coupling between the clusters stays at about -1.
- Overall 1,326 of 1,510 trials (88 %) keep the same label, and the most frequent state differs at 20 of 151 grid points.

## Where things are in this repo
- Code (this folder): `Ring_figure8_glial.py`, `count_stripes.py`.
- Results: `results/3_ring/figure8_glial/sd0.01/` (main, A_i), `sd0.1/` and `sd0.01_sender/` (A_j variant), called `results_*` above.
- `../figure7_myelin/results_glial` above refers to `results/3_ring/figure7_myelin/glial/` here.
- To redraw from the repo root: `python code/3_ring/figure8_glial/Ring_figure8_glial.py results/3_ring/figure8_glial/sd0.01 --plot`
