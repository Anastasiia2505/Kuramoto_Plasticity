# Figures 9 and 10 with the myelination/demyelination (up/down) rule

Karimian et al. 2019 (arXiv 1902.06272) Fig. 9 (conduction velocities v_ij) and Fig. 10 (functional connectivity D_ij)
are read out of the same runs as Figs. 7 and 8. So this folder adds no new experiment: it reads the Figure 8 runs in
`../figure8_myelin_updown/results_sd0.01_vmax1` (v_max = 1, omega sd 0.01, 50 trials per cell).

    dv_ij/dt = eps_up * A_i * (v_max - v_ij) - eps_down * (v_ij - v_min),   A_i = |(1/N) sum_j K_ij exp(i theta_j(t - tau_ij))|
    D_ij = < cos(theta_i(t) - theta_j(t)) >, last 100 steps (the paper's Eq. 8)

## Files
- `fig9_states.png`: MAIN Fig. 9. State map, mean final speed per cell, and per state: v_ij on the paper's 0 to 1 scale,
  the same matrix with its tiny differences magnified, and the speed into each oscillator.
- `fig10_states.png`: MAIN Fig. 10. Per state: D_ij in ring order, D_ij sorted by phase, K_ij in the same order, |D| and |K| against ring offset.
- `fig9_velocity_atlas.png`, `fig10_D_atlas.png`: one matrix for every map cell (the paper's supplementary Figs. S3d, S3e).
- `summary.json`: statistics per state, for v_max = 0.5, 1 and 5. `rerun_check.json`: output of the check below.
- `Ring_figure9_10_plots.py` makes everything above except the check. `check_against_rerun.py` is the check.
Both scripts need the Figure 8 code and results (see the last section).

Row i = receiver, column j = sender. The matrix shown is the first trial with the given label. {0,s} is never the most common
state at v_max = 1, so its panel comes from the cell where it is most frequent (13 of 50 trials).

## Check
The Figure 8 runs stored mean phase offsets, not every step, so D_ij is plotted as cos(offset_i - offset_j).
Rerunning all 137 stored v_max = 1 examples gives identical K and v, and D_ij within 0.002 of the exact time average.

## The axis
rho = eps_up/eps_down is not alpha_v, so it is not rescaled to 0..1. The quantity that does compare is the final speed, because
in the paper's rule the speed of an in-phase pair settles at alpha_v. Here the final speed runs from 0.02 to 0.91 as rho goes from 0 to 10.
The same argument supports 0..1 as the paper's real alpha_v range: in Fig. S3d the speed colours rise with an alpha_v axis labelled
0.0 to 1.0, and the Fig. 9 colour bar ends at 1. An alpha_v of 10 would give speeds near 10.

## Findings
Figure 9
1. The matrices are almost one flat colour. v_ij = v_i exactly (rows are constant), and v_i itself hardly differs between oscillators:
   the median max-min spread within a matrix is 0.002 for {0,d} and {0,s}, 0.008 for {1.5,d}, 0.03 for {1,d}, 0.05 for {0.5,d}.
   Exceptions are cells near a state boundary (largest spread 0.27).
2. The state follows the common speed: erratic 0.02 to 0.04, {1.5,d} 0.11, {1,d} 0.25 (or 0.14 when frozen), {0.5,d} mostly 0.4 to 0.6 (0.26 in two boundary cells),
   {0,d} from about 0.6 up. eps_v matters little once it is above 0.
3. Main difference from the paper: its Fig. 9d, e has fast connections inside clusters and slow ones between them.
   Here within-cluster and between-cluster speeds are the same (median ratio 1.000 in every state). The rule changes how fast the whole
   network conducts; it does not mark which pairs belong together.
4. The paper's {1.5,d} speeds fall to the bottom of the scale. Ours do too (0.11), slightly below the starting 0.14.

Figure 10
5. {1,d} and {1.5,d} show the paper's 4m bands of near-zero D: 4 and 6 in the main examples (2m ring offsets, each seen on both sides
   of the diagonal). {0.5,d}, not a main state in the paper, shows 2. This holds for 31 of the 37 stored {0.5,d}, {1,d}, {1.5,d} matrices.
6. {0,d}: D is +1 or -1 in a checkerboard, two anti-phase clusters scattered along the ring. The paper's Fig. 10e is less extreme and
   has a block structure in ring position.
7. {0,s}: the paper's Fig. 10d is almost all +1, one functional cluster. Ours is not: every one of the 104 {0,s} trials at v_max = 1 keeps a
   second anti-phase group (median 18.5 of 100 oscillators, never fewer than 8).
8. The paper's main point for Figs. 8 to 10, that K and v are split into clusters while D is one cluster, is therefore not reproduced.
   In {0,d} and {0,s} K and D carry the same information (correlation 0.999), and no in-phase pair has negative K in the median matrix.
9. Why: in a locked state K_ij settles at cos(theta_i - theta_j + Omega * d_ij / v_i). This predicts the stored K with correlation 0.998 or
   better in every state {m,d} and in {0,s} (0.96 for erratic). An in-phase pair gets negative K only if Omega * d / v > pi/2. With Omega about
   0.79 and the longest distance 0.5, that needs v below about 0.25, but {0,d} and {0,s} run at 0.6 or faster. In the pairwise
   rule, between-cluster connections can stay at the 0.1 floor, slow enough to flip the sign.
10. In {1,d} and {1.5,d}, K and D do differ (38% and 62% of in-phase pairs have negative K), from the delays alone, as in the
    paper's fixed-velocity scenario.

## Where things are in this repo
- Code (this folder): `Ring_figure9_10_plots.py`, `check_against_rerun.py`.
- Results: `results/3_ring/figure9_10_myelin_updown/` (figures, `summary.json`, `rerun_check.json`).
- The Figure 8 runs are read from `results/3_ring/figure8_myelin_updown/`, and the Figure 8 code from `code/3_ring/figure8_myelin_updown/`.
- To redraw: `python code/3_ring/figure9_10_myelin_updown/Ring_figure9_10_plots.py`
