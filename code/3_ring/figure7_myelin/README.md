# Figure 7 protocol with myelin velocity plasticity (Dec 21, 2026)

Script: `Ring_figure7_myelin.py` (numba; `RULE=glial` or `RULE=updown`; resumable; `--plot` re-plots from `trials.jsonl`).
Everything is the 50-trial Figure 7 rerun (`../karimian_figure7/Ring_figure7_50trials.py`) except the velocity rule:
same ring, K rule (Eq. 4), omega ~ N(1, 0.1), seeds 5000+k, classifier (m in {0, 0.5, 1, 1.5, 2}, both signs),
70 % / 50 % vote, erratic threshold 0.3, delay-buffer fix (theta(t) written before delayed phases are read).
The kernel stores cos/sin of past phases, so it runs ~1.3 s per trial (8x faster, same results).

Outputs per rule (`results_glial/`, `results_updown/` when run here; in this repo they are in `results/3_ring/figure7_myelin/glial/` and `updown/`); `paper` = r2 = |r' - r1| (Eq. 7), `complex` = the alternative:
- `fig7_profile_grid_paper.png`: a phase profile |dphi_1,i| in every grid cell, laid out like the map (main figure)
- `fig7_profile_points_paper.png`: larger profiles for chosen points, with final v vs ring distance under each
- `fig7_map_paper.png`, `voting_paper.json`: Figure 7 style state map and vote counts
- `trials.jsonl`: every trial (scores, labels, profile, K/v/A means, v by distance)

## Constants

Shared with the paper: N = 100, L = 1, dt = 0.01, 19000 coupled steps, last 100 steps classified,
alpha_s = 1, eps_s = 0.1, K(0) = 1, v(0) = 0.14 (T = L/v ~ 7), 50 trials per point.

A_i (both rules, from Jude's glial scripts) = |(1/N) sum_j K_ij exp(i theta_j(t - tau_ij))|, applied to all v_ij of row i.

| Rule | Equation | Bounds | Grid |
|---|---|---|---|
| glial (single-rate myelin) | dv/dt = eps_v (alpha_v A_i - v) | v >= 0.1 (paper floor), no cap | paper's: alpha_v 0..10, eps_v 0..0.1 |
| updown (myelination / demyelination) | dv/dt = eps_up A_i (v_max - v) - eps_down (v - v_min) | v_min = 0.02, v_max = 0.5 | x: rho = eps_up/eps_down 0..20, y: eps_down 0..0.1 |

Why these choices:
- glial keeps the paper's floor and axes so only Eq. 5 changes; the map is directly comparable to Fig 7.
- updown bounds: Jude's v_min = 2, v_max = 50 are in ring units where the ring length is N = 100; the paper has L = 1, so they become 0.02 and 0.5
  (max delays 25 and 1). The paper's v(0) = 0.14 sits inside. Ratio 25x is close to the NEURON 0.34 -> 7.4 m/s range (~22x).
- rho plays the role of alpha_v (it sets the target speed), eps_down plays the role of eps_v (it sets the rate).
  Fixed point v* = (rho A v_max + v_min)/(rho A + 1). With A = 1, rho = 1/3 gives v* = 0.14. In practice A ~ 0.5-0.6,
  so rho = 1/3 ends at v ~ 0.10 and rho ~ 0.6 is what keeps v at 0.14.
- eps = 0 row is frozen v = 0.14 for both rules (the paper's bottom row), run once and copied across.

## Results (r2 = paper)

glial: eps_v = 0 {1,d}; alpha_v <= 0.14 {1.5,d} (v sits on the 0.1 floor); alpha_v = 0.5 {0.5,d} (v ~ 0.32);
alpha_v >= 1-2 {0,d} everywhere, with a {0,s} minority growing to ~25 % at alpha_v = 10 (secondary at eps_v >= 0.08).
The {0,d} profiles are two anti-phase clusters (|dphi| at 0 and pi) interleaved along the ring, not blocks; mean K drops to ~0.01-0.2.
Versus Karimian Fig 7: the red {0,d} region that our pairwise rerun could not reproduce is now the dominant state, but the
blue {0,s} region at large alpha_v is almost gone. No erratic column at alpha_v = 0.14.

updown: the wave mode follows the final speed like a ladder: v ~ 0.02-0.07 (L/v 15-50) erratic; v ~ 0.1 (L/v ~ 10) {1.5,d};
v ~ 0.19 (L/v ~ 5) {1,d}; v ~ 0.3-0.43 (L/v 2.3-3.4) {0.5,d}; v ~ 0.46 (rho = 20, eps_down >= 0.02) {0,d} with {0.5,d} secondary.
The rate eps_down mostly does not matter, apart from the slowest row (eps_down = 0.005) which has not finished moving.
Versus Fig 7: no {0,s} anywhere (v_max = 0.5 caps the speed, so delays never vanish), an erratic region at low rho
(the paper's erratic column has a counterpart here), and {0.5,d} / {2,d} states the paper does not show.
