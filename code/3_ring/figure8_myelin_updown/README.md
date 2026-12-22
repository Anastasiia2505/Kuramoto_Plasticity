# Figure 8 (coupling matrices) with the myelination/demyelination rule

Karimian et al. 2019 (arXiv 1902.06272) Fig. 8 is not a separate experiment. It shows the
coupling matrix K_ij, averaged over the last 100 steps, for the Fig. 7 runs: the state map plus
one example matrix per state. Supplementary Fig. S3c shows a matrix for every cell.
These scripts do the same for the up/down velocity rule and put the phase profile with each matrix:

    dv_ij/dt = eps_up * A_i * (v_max - v_ij) - eps_down * (v_ij - v_min),   A_i = |(1/N) sum_j K_ij exp(i theta_j(t - tau_ij))|

## Files
- Ring_figure8_myelin_updown.py: runs the grid. `V_MAX=1 OMEGA_STD=0.01 python Ring_figure8_myelin_updown.py results_sd0.01_vmax1`
- Ring_figure8_plots.py: all figures. `python Ring_figure8_plots.py .` (sd 0.1) and `python Ring_figure8_plots.py . results_sd0.01`
- fig8_states.png, fig8_states_sd0.01.png: MAIN FIGURES. State maps; per state: profile, K, K sorted by phase, mean |K| against ring offset.
- results_*/fig8_K_atlas.png: K matrix + phase profile in every cell. results_*/trials.jsonl: per-trial data. results_*/matrices/: K, v, phases.
- k_summary*.json: K statistics and stripe counts per state.

## Constants
Same as ../figure7_myelin_updown/: N = 100, L = 1, omega mean 1, eps_s = 0.1, alpha_s = 1, K0 = 1, v0 = 0.14, v_min = 0.02,
dt = 0.01, 19000 steps, 50 trials per cell, seeds 5000-5049, paper r2, delay buffer written before it is read.
Grid: rho = eps_up/eps_down (0 to 10) by eps_v = eps_down (0 to 0.10); the eps_v = 0 row is run once.
At omega sd 0.1, all 3350 + 3350 trials at v_max = 0.5 and 5 reproduce the saved Fig. 7 labels and profiles exactly.

### Which v_max
All three are run. 0.5 is the existing up/down bound (50 in ring units of length 100). 5 is the raised ceiling from the Fig. 7 work.
1 was added because the v_ij colour bar of the paper's Fig. 9 runs 0 to 1, so 1 is the closest match to the paper's speeds.
Suggested default for comparison with the paper: v_max = 1. Use 5 when {0,s} is needed.

### Which omega spread
The paper writes N(1, 0.01), which can mean variance 0.01 (sd 0.1, used in all earlier reruns) or sd 0.01. Both are run.
sd 0.01 looks like the paper's Fig. 8c (three clean parallel stripes); sd 0.1 gives the same stripes, broken up and noisy.
This is evidence from appearance, not a statement in the paper.
Choice (Dec 22): sd 0.01 is the primary version for Figure 8, for all three velocity rules, so the figures stay comparable.
Main figure: fig8_states_sd0.01.png. The sd 0.1 results are kept for comparison with the Figure 7 reruns. This is a
working choice; easy to switch since both are here.

## Findings
1. Weak stripes follow the paper's 2m rule. States {m,d} with m > 0 have 2m diagonal stripes of weak K: 1 for {0.5,d}, 2 for {1,d},
   3 for {1.5,d}, 4 for {2,d}. An automatic count agrees for 87 of 94 stored matrices at sd 0.1 and 100 of 111 at sd 0.01
   (one stored matrix per state per cell; many share seeds, so these are not independent samples). Between stripes |K| is near 1.
2. {0,d} and {0,s} have no stripes. K is close to +1 inside a cluster and -1 between clusters (medians +0.99 / -0.98 at v_max = 5, sd 0.1),
   and nearly symmetric. Sorting by phase shows two clean blocks. The clusters interleave along the ring.
3. {0,s} is structurally two clusters, not one: the smaller one holds a median of 16 of 100 oscillators (40 for {0,d}).
   The paper also describes its {0,s} as structurally separate clusters.
4. Difference from the paper: its {0,s} and {0,d} matrices (Fig. 8d, e) still depend on ring position (strong near the diagonal);
   ours do not. Likely reason (not tested separately): the up/down rule gives all axons into oscillator i the same speed, so it cannot make
   some pairs fast and others slow as the pairwise rule does.
5. v_max decides which matrices exist. 0.5: stripes only (m = 0 never the most common state). 1: stripes at small rho, two-block {0,d} from
   rho of about 2-4 up; {0,s} never the most common state. 5: {0,d} from rho = 0.5, {0,s} most common only at large rho and eps_v, never above 32/50 (sd 0.1).
6. Changing omega sd from 0.1 to 0.01 moves some boundaries but keeps the order of states; it mainly cleans up the matrices and profiles.

## Where things are in this repo
- Code (this folder): `Ring_figure8_myelin_updown.py`, `Ring_figure8_plots.py`.
- Results: `results/3_ring/figure8_myelin_updown/`. The `results_*` folder names are kept there because the plotting script looks
  for them. To redraw from the repo root:
  `python code/3_ring/figure8_myelin_updown/Ring_figure8_plots.py results/3_ring/figure8_myelin_updown results_sd0.01`
