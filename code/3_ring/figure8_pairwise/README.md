# Figure 8 with the pairwise Hebbian velocity rule (Dec 22, 2026)

Karimian et al. 2019 (arXiv 1902.06272), Figure 8: the coupling matrix K_ij when coupling (Eq. 4) and
conduction velocity (Eq. 5, the paper's own rule) are both plastic. It is the Figure 7 experiment seen through
K_ij instead of phase offsets: panel a is the same state map, panels b-e show one K_ij per state, averaged over
the last 100 steps.

## Files
- `Ring_figure8_pairwise.py`: the sweep (resumable). `Ring_figure8_pairwise_plots.py`: all figures.
- `results_sd0.01_50trials/`: **main result**, omega sd 0.01. `results_sd0.1_50trials/`: same grid at omega sd 0.1
  (the setting of our Figure 7 reruns), with extra columns alpha_v = 2, 5, 10.

In each results folder:
- `fig8_layout.png`: the paper's Figure 8 layout
- `fig8_phase_profiles.png`: phase profile in every grid cell
- `fig8_K_grid.png`: K_ij in every grid cell (compare the paper's Fig. S3c)
- `fig8_state_details.png`: profile, K_ij, v_ij and functional D_ij side by side for 8 points
- `fig8_K_stripes.png`: |K_ij| against ring offset, all trials of {1,d} and {1.5,d}
- `fig8_state_map.png`: state map, plus a check with another r2 definition
- `trials.jsonl`, `summary.csv`, `voting.json`, `representatives.npz`, `config.json`: data

Matrices and profiles shown per cell are from the lowest-numbered trial with the cell's majority label.

## Constants
N = 100 (all-to-all, ring sets the delays only), L = 1, omega ~ N(1, sd 0.01), theta(0) uniform, K(0) = alpha_s = 1,
eps_s = 0.1, v(0) = 0.14 (T ~ 7), v >= 0.1, no ceiling on v, dt = 0.01, 19000 coupled steps after a free-running
history, 50 trials per point, seeds 5000-5049. Grid: alpha_v = 0, 0.1, 0.14, 0.2 ... 1.0; eps_v = 0 ... 0.10 in
steps of 0.01 (eps_v = 0 freezes v, so that row is run once and copied across).
Classifier as in the Figure 7 reruns: best of r1 and r2 = |r' - r1| (Eq. 7) over m = 0, 0.5, 1, 1.5, 2 and both signs,
erratic below 0.3 (our threshold; the paper gives none), 70 % / 50 % vote.
Delay buffer is written before it is read. The code was checked against `../figure7/results_50trials`: all 2,150
trials the two sweeps share (sd 0.1) have the same label and phase profile.

## Two settings read differently from our Figure 7 reruns
1. **alpha_v runs 0 to 1, not 0 to 10.** The main-text Figures 7-10 print 0..10, but the supplement (Fig. S3b-e)
   prints 0.0..1.0 for the same 11 columns, and Figure 9's v_ij colour bar ends at 1 with v near 0.9 in the {0,s}
   example, although v can only approach alpha_v. Our Figure 7 grid (0, 0.14, 0.5, 1, 2 ... 10) therefore had one
   point (0.5) inside the paper's red {0,d} band, which sits at about 0.2-0.5 on the 0..1 axis.
2. **omega sd = 0.01, not 0.1.** "N(1, 0.01)" is ambiguous. With sd 0.01 the stripes and zigzag profiles are as
   clean as the paper's; with sd 0.1 they are noisy. This is inferred from the look of the figures, not stated in the paper.

## Findings (sd 0.01)
| Region | Paper Fig. 8 | Here |
|---|---|---|
| eps_v = 0 | {1,d}, 2 stripes in K | {1,d} 47/50, 2 stripes (ring offsets 12 and 36) |
| alpha_v = 0, eps_v >= 0.02 | {1.5,d}, 3 stripes | {1.5,d} 50/50, 3 stripes (offsets 8, 25, 41) |
| alpha_v = 0, eps_v = 0.01 | {1,d} | {1.5,d} 50/50 |
| alpha_v = 0.1 | {1,d}, mostly with erratic as secondary | {1.5,d} 50/50 |
| alpha_v about 0.2-0.5 | {0,d} (red) | {1,s} at 0.2-0.3; mixed at 0.4; {0,s} at 0.5 |
| alpha_v >= 0.6 | {0,s}, banded K | {0,s} 49-50 of 50, banded K |

- **{0,s} is one functional cluster on a split structure**, as the paper claims (Figs. 8d, 12). For alpha_v 0.6-1.0,
  39 % of the couplings are negative while mean D_ij is 0.62. Velocity follows the sign of K: mean v = 0.55 where
  K > 0, and 0.10 (the floor) where K < 0. In the example matrices K is mostly positive between ring neighbours
  and turns negative or weak at longer distances.
- **{0,d} never appears** (0 of 6,050 trials). In the band where the paper reports it, the profiles are blocks of
  oscillators at different phases, similar to the paper's panel 7e, which the authors say "appears to not fit any
  state particularly well". At alpha_v 0.2-0.3 these score as {1,s} (mean r1 = 0.72 for m = 1).
  So the matrices look alike but the labels differ. The cause is not known.
- Replacing r2 by sqrt(|r' - r1|) does not bring the red band back at sd 0.01 (`fig8_state_map.png`, right).

At sd 0.1 the picture is the same with more noise: the 0.2-0.3 columns become erratic, {0,s} starts at 0.4, and alpha_v = 2, 5,
10 stay {0,s}. {0,d} appears in 16 of 7,550 trials.

## Where things are in this repo
- Code (this folder): `Ring_figure8_pairwise.py`, `Ring_figure8_pairwise_plots.py`.
- Results: `results/3_ring/figure8_pairwise/sd0.01_50trials/` (main) and `sd0.1_50trials/`, called `results_*` above.
- `../figure7/results_50trials` above refers to `results/3_ring/karimian_figure7/50trials/` here.
- To redraw from the repo root: `python code/3_ring/figure8_pairwise/Ring_figure8_pairwise_plots.py results/3_ring/figure8_pairwise/sd0.01_50trials`
