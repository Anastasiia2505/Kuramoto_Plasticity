# Figure 7 protocol with the myelination/demyelination rule

Scripts
- Ring_figure7_myelin_updown.py: Karimian Fig. 7 protocol (copied from ../figure7/Ring_figure7_50trials.py, delay buffer written before read) with Eq. 5 replaced by
  dv_ij/dt = eps_up * A_i * (v_max - v_ij) - eps_down * (v_ij - v_min),  A_i = |(1/N) sum_j K_ij exp(i theta_j(t - tau_ij))|
- Ring_figure7_myelin_updown_profiles.py: profile atlas, profile points, velocity map from results_50trials/trials.jsonl (no new runs).

Constants (change at the top of the script or via env V_MIN / V_MAX)
- v_min = 0.02, v_max = 0.5 in L = 1 units = the existing up/down scripts' 2 and 50 (they measure distance in oscillator spacings, circumference N = 100). Round-trip T = L/v runs from 50 (bare) to 2 (fully myelinated). Ratio 25, close to the NEURON 0.34 -> 7.4 m/s range.
- v0 = 0.14 (Karimian, T ~ 7), inside the bounds.
- Grid: x = rho = eps_up/eps_down (same values as the alpha_v grid, incl. 0.14), y = eps_v = eps_down (same values as eps_v grid); eps_up = rho * eps_v. The older scripts' defaults (0.05, 0.02) and (0.02, 0.005) sit at rho = 2.5 and 4.
- Everything else as the 50-trial replication: N = 100, omega ~ N(1, 0.1), eps_s = 0.1, alpha_s = 1, K0 = 1, dt = 0.01, 19000 steps, last 100 steps, 50 trials, 70/50 % vote, r2 paper = | |r'| - r1 |.

Results (results_50trials/)
- fig7_map_paper.png / fig7_map_complex.png: state maps. profile_atlas_*.png: profiles on the map grid. profile_points_*.png: same 12 points as ../figure7/results_50trials/fig7_profile_points_*.png. velocity_map.png: final v and T.
- The state is set by the final transit time T alone (columns are almost uniform in eps_v): T ~ 47 and 18 (rho 0, 0.14) erratic; T ~ 8 (rho 0.5) {1.5,d}; T ~ 5 (rho 1) {1,d}; T ~ 2.4-3.4 (rho >= 2) {0.5,d}. eps_v = 0 row {1,d} as in Karimian.
- No {0,s} and no {0,d}: the ceiling v_max = 0.5 keeps T >= 2, while Karimian's large alpha_v drives v to ~alpha_v (T << 1).
- sensitivity_vmax5/: 10 trials at eps_v = 0.06 with v_max = 5 (T >= 0.2): rho 0.5 -> {0,d} 10/10, rho 1 -> {0,d} 9, rho 2 -> 8, rho 4 -> 7, rho 10 -> {0,d} 6 / {0,s} 4. So a higher ceiling gives Karimian's red {0,d} region and {0,s} starting at large rho.
- Every v in a row i is driven by the same A_i, so v_ij is uniform within a row: myelination here changes the global delay scale, not the delay pattern.

## Where things are in this repo
- Code (this folder): `Ring_figure7_myelin_updown.py`, `Ring_figure7_myelin_updown_profiles.py`, and `vmax_check.py` (the v_max = 5 sensitivity run; usage `V_MAX=5 python vmax_check.py Ring_figure7_myelin_updown.py <outdir>`).
- Results: `results/3_ring/figure7_myelin_updown/50trials/` (called `results_50trials/` above) and `results/3_ring/figure7_myelin_updown/sensitivity_vmax5/trials.jsonl`.
- `../figure7/results_50trials/` above refers to `results/3_ring/karimian_figure7/50trials/` here.
