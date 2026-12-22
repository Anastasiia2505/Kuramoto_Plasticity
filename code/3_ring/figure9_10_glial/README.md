# Figures 9 and 10 (Karimian et al. 2019) with the glial velocity rule (Dec 22, 2026)

Neither figure is a new experiment. Both are read out of the runs behind Figures 7 and 8 (K and v both plastic),
with the paper's Eq. 5 replaced by the glial rule:

    dv_ij/dt = eps_v (alpha_v A_i - v_ij),  v_ij >= 0.1,   A_i = |(1/N) sum_j K_ij exp(i theta_j(t - tau_ij))|

- **Figure 9**: conduction velocity v_ij, averaged over the last 100 steps.
- **Figure 10**: functional connectivity D_ij = mean of cos(theta_i - theta_j) over the last 100 steps (paper's Eq. 8). +1 in phase, -1 anti-phase.

`../figure8_glial` stored K_ij but only the mean of v_ij and absolute phase offsets, so the trials drawn there (one per
grid point and state) were replayed with the same code and seeds. All 272 replays (231 for the A_j variant) give the
stored label, and K_ij agrees to 0.0002 (`replay_check.txt`). The state maps still use all 50 trials per point (10 for A_j).

## Files

- `Ring_figure9_10_glial.py`: replay, check, summary and figures. It imports the kernel from `../figure8_glial/Ring_figure8_glial.py`.
  `python Ring_figure9_10_glial.py results_sd0.01 --fig8 ../figure8_glial/results_sd0.01` (add `--plot` to redraw only)
- `results_sd0.01/`: main result, speed driven by the receiver's A_i. `results_sd0.01_sender/`: driven by the sender's A_j
  - `fig9_glial_main.png`: map, v_ij per state, speed per oscillator, and K_ij of the same trial
  - `fig10_glial_main.png`: map, D_ij per state, K_ij of the same trial, and D_ij sorted by cluster
  - `fig9_glial_v_grid.png`, `fig10_glial_D_grid.png`, `fig10_glial_D_sorted_grid.png`: every grid point (S3d and S3e analogues)
  - `v_D_representatives.npz` (v_ij and D_ij), `v_D_summary_by_state.json`

Settings are those of Figure 8: N = 100, dt = 0.01, 19000 coupled steps, v(0) = 0.14, omega ~ N(1, sd 0.01), seeds 5000 + k.

## The alpha_v axis is 0 to 1

The main-text maps print 0 to 10, but Fig. S3d rules that out. Under the paper's Eq. 5 a connection between two in-phase
oscillators settles at v = alpha_v, so the fastest speed in a panel should equal alpha_v. In S3d the panel labelled 0.5 tops out
at about 0.5 and the panel labelled 1.0 at about 1.0 (read by eye from the colours). With 0 to 10 the speeds would reach 10.
The columns 2, 5 and 10 are kept here only as an extension. They lie outside the paper's range.

## Findings (A_i, sd 0.01)

Speeds are medians over all stored trials with eps_v >= 0.03.

| alpha_v | main state | mean v | v / alpha_v |
|---|---|---|---|
| 0.1 | {1.5,d} | 0.10 (at the floor) | - |
| 0.2 | {1.5,d} | 0.14 | 0.68 |
| 0.3, 0.4 | {1,d} | 0.21, 0.25 | 0.69, 0.62 |
| 0.5 to 0.9 | {0.5,d} | 0.36 to 0.58 | 0.71 to 0.64 |
| 1 | {0.5,d} / {0,d} | 0.63 (range 0.59 to 0.95) | 0.63 |
| 2, 5, 10 | {0,d} | 1.96, 4.94, 9.89 | 0.98 to 0.99 |

1. **v_ij has no cluster structure.** All connections into one oscillator have exactly the same speed, so the matrix can only show
   horizontal bands. Speeds within and between clusters differ by 0.02 % (median; 3.5 % at most). Matrices look flat.
2. **Speed measures how coordinated the arriving input is.** A_i is about 0.62 to 0.71 in the wave states and about 0.98 in {0,d}.
   That is why v jumps at alpha_v = 1 when the state changes from {0.5,d} (about 0.6) to {0,d} (about 0.9).
3. **D_ij follows the paper's 4m stripe rule** in the regular wave states. Counted once per ring offset that is 2m bands, each appearing twice across
   the square. Matrices with 2m bands: 40/40 for {1.5,d}, 29/29 for {1,d}, 65/70 for {0.5,d}, 52/52 (none) for {0,d}.
4. **{0,d}: function equals structure.** D_ij and K_ij are nearly the same matrix (median difference 0.009): +1 within a cluster, -1 between.
5. **{0,s} is not one functional cluster.** In all 27 matrices the smaller cluster stays in anti-phase (mean D between clusters -0.76 or lower).
6. **In {1,d} and {1.5,d}, structure and function differ.** Among strongly linked pairs, K_ij and D_ij have opposite signs in 44 % ({1,d}) and
   67 % ({1.5,d}) of cases (medians; 0 % for {0.5,d} and {0,d}). K_ij follows the delayed phase and D_ij the actual phase.

## Compared with the paper

| | Paper (pairwise rule) | Glial rule |
|---|---|---|
| {1,d}, eps_v = 0 | v = 0.14; striped D | same |
| {1.5,d}, lowest alpha_v | v at the floor; 6 stripes in D | same |
| {0,d} v_ij | fast within, slow between clusters, clearest near the diagonal | flat, about 0.9 at alpha_v = 1 |
| {0,d} D_ij | clusters less than pi apart, intermediate values | clusters pi apart, only +1 and -1 |
| high alpha_v | {0,s}: two clusters in K and v, but D near +1 almost everywhere | never the most frequent state; D as split as K |

The paper's main point, two structural clusters merging into one functional cluster, does not occur with the glial rule.
The likely reason (interpretation, not tested separately): it needs short delays within clusters and long delays between them,
which the pairwise rule creates and a single speed per oscillator cannot.

## Receiver (A_i) or sender (A_j)

A_i sets one speed for all connections into i; A_j one speed for all connections out of j (vertical instead of horizontal bands).
For alpha_v from 0 to 1 the sequence of states, speeds (within 0.002) and stripes are the same, and only some border cells change.
The {0,s} region that A_j shows at alpha_v = 5 and 10 is outside the paper's range, and its D_ij is still two anti-phase clusters.

## Limits

- Matrix statistics use one trial per grid point and state, not all trials. Border cells (e.g. alpha_v = 0.5, eps_v = 0.02) can look irregular.
- At eps_v = 0.01 and 0.02 the speeds have not fully settled after 19000 steps, e.g. 1.26 instead of 1.96 at alpha_v = 2, eps_v = 0.01.

## Where things are in this repo
- Code (this folder): `Ring_figure9_10_glial.py`.
- Results: `results/3_ring/figure9_10_glial/sd0.01/` (main, A_i) and `sd0.01_sender/` (A_j variant), called `results_*` above.
- `../figure8_glial/results_sd0.01` above refers to `results/3_ring/figure8_glial/sd0.01/` here.
- To redraw from the repo root (one command):
  `python code/3_ring/figure9_10_glial/Ring_figure9_10_glial.py results/3_ring/figure9_10_glial/sd0.01 --fig8 results/3_ring/figure8_glial/sd0.01 --plot`
- For the A_j variant, use the two `sd0.01_sender` folders and put `DRIVE=sender` in front.
