# Figures 9 and 10 with the pairwise Hebbian velocity rule (Dec 22, 2026)

Karimian et al. 2019 (arXiv 1902.06272). Figure 9 is the conduction velocity matrix v_ij, Figure 10 the functional
connectivity D_ij = time average of cos(theta_i - theta_j) (Eq. 8), both averaged over the last 100 steps.
**No new simulations**: both matrices were stored by the Figure 8 runs (`../figure8_pairwise/results_sd0.01_50trials`),
so each panel is the same trial as in our Figure 8. Settings are in that README (alpha_v 0..1, omega sd 0.01, 50 trials).

## Files
- `fig9_layout.png`, `fig10_layout.png`: the paper's layout, state map plus panels b-e at its parameter points.
  Panels f and g are extra, for states we get and the paper does not show.
- `fig9_v_grid.png`, `fig10_D_grid.png`: the matrix at every grid point (compare Figs. S3d and S3e)
- `fig9_v_vs_paper.png`, `fig10_D_vs_paper.png`: our values against values read off the paper's figures
- `summary.csv`: numbers per grid point. `*_50trials` = mean over all trials, `*_example` = the trial shown,
  `D_in_Kpos` / `D_in_Kneg` = mean D over pairs with positive / negative coupling
- `Ring_figure9_10_pairwise.py`: makes everything. `digitise_paper_S3.py`: reads the paper's colours from the PDF
  into `paper_S3_digitised.csv`

## Figure 9 (velocity)
| State | Paper | Here |
|---|---|---|
| {1,d}, eps_v = 0 | near the initial value | 0.14 everywhere (frozen by definition) |
| {1.5,d}, alpha_v = 0 | "decayed to zero" (the text sets a floor of 0.1) | 0.10 everywhere, the floor |
| {0,s}, alpha_v = 0.9 | fast blocks near 0.9, the rest at the floor | the same: 0.9 and 0.1 |
| alpha_v = 0.5, eps_v = 0.01 | {0,d}, weak blocks, fast links about 0.40 | {0,s}, weak blocks, fast links 0.39 |

**The alpha_v axis is 0..1.** By Eq. 5 a connection between synchronised oscillators settles at v = alpha_v. In the
paper's Fig. S3d the fast connections read 0.27, 0.38, 0.48, 0.59, 0.70, 0.82 in the rows labelled 0.3 to 0.8. If the
axis really ran 0..10, those rows would hold velocities of 3 to 8, off a colour bar that ends at 1.
One loose end: the paper's row "0.1" shows some velocities above the floor, which alpha_v = 0.1 cannot produce, so that
row may have used a slightly larger value (the text mentions 0.14).

## Figure 10 (functional connectivity)
| State | Paper | Here |
|---|---|---|
| {1,d}, eps_v = 0 | diagonal stripes in S3e (Fig. 10b itself is a blockier example) | 4 stripes of D near 0 (= 4m) |
| {1.5,d}, alpha_v = 0 | 4m = 6 stripes of D near 0 | 6 stripes |
| {0,s}, alpha_v = 0.9 | almost uniformly 1 with a few stray lines | mostly near 1, more stray lines, mean D 0.65 |
| alpha_v = 0.2-0.3 | {0,d}, mostly in phase | {1,s}, in-phase and anti-phase blocks that cancel, mean D 0.0 |

- **One functional cluster on a split structure holds.** At alpha_v = 0.9 about 39 % of couplings are negative, yet pairs
  with negative K are as in phase (mean D 0.68) as pairs with positive K (0.62). This is the paper's Fig. 12 claim.
- **The paper's networks are more in phase than ours from alpha_v = 0.2 up**, in 80 of 81 grid points with
  eps_v >= 0.02. Mean D read from the printed colours, paper against ours read the same way: 0.49 / 0.05 at
  alpha_v = 0.2, 0.69 / 0.11 at 0.3, 0.76 / 0.41 at 0.5, 0.95 / 0.73 at 0.9.
- So the missing red {0,d} band is **not only a labelling difference**: in that band the paper's oscillators really are
  more synchronised, although the fast velocities match. The cause is not known.

## How far to trust the paper's numbers
They are read from a compressed picture. Fine red/blue stripes blur in it and bias D, so our matrices were drawn in the
same colours and size, compressed and read back the same way before comparing. At alpha_v = 0, where both show the same
stripes, the readings agree (0.12 and 0.14). The difference above alpha_v = 0.3 also survived other colour tolerances and
another JPEG quality. The paper's S3 panels are one simulation each, and ours are one example trial each.
Velocities below about 0.2 read too low (known 0.14 reads 0.03) and should not be used.

## Where things are in this repo
- Code (this folder): `Ring_figure9_10_pairwise.py`, `digitise_paper_S3.py`.
- Results: `results/3_ring/figure9_10_pairwise/` (figures, `summary.csv`, `paper_S3_digitised.csv`).
- `../figure8_pairwise/results_sd0.01_50trials` above refers to `results/3_ring/figure8_pairwise/sd0.01_50trials/` here.
- To redraw: `python code/3_ring/figure9_10_pairwise/Ring_figure9_10_pairwise.py`
