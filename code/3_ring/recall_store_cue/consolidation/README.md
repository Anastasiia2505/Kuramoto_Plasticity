# A slow reference weight for K instead of the freeze (Dec 29, 2026)

The recall test in `..` freezes K and v after storage, because the memory washes out if they keep learning. Here K keeps learning but is pulled to a slowly
changing copy of itself. Does recall survive without the freeze? Exploratory test.

## Model

    dK/dt     = eps_s (cos(theta_i - theta_j') - K) - g eps_s (K - K_ref)        fast weight
    dK_ref/dt = (K - K_ref) / tau                                                 slow (consolidated) weight

g is the pull relative to the learning rate, tau the slow time constant. The speeds v can have the same slow copy (same g and tau, with eps_v). g = 0 is the old model.
Because K follows quickly, a stored pattern fades with a time constant of about tau (1 + g), so g = 4, tau = 300 means about 1500 time units.

Everything else is as in `..`: N = 100, store 30, cue 10, score the 20 uncued; store 300, rest 60, cue 80; noise 0.2 in storage and 0.10 afterwards; eps_s = 0.02,
eps_v = 0.05, alpha_v = 1 (up/down rho = 4, v_max = 1). Same 32 networks, noise and cells. Alignment and lag: last 40 units of the cue, 95 % bootstrap intervals over networks.
Frozen and fully plastic recall reproduce the earlier numbers (alignment 0.578, 0.403, 0.376 frozen; 0.138, 0.080, 0.084 plastic).

Two ways to write K_ref:
- **written at the end of storage**: storage as before, then K_ref := K once. After that nothing is frozen and K_ref also drifts. This needs a signal saying "keep this now".
- **no signal**: K_ref starts at 0 and the same equations run all the time.

## Results

Alignment of the uncued cells, all-to-all, K_ref written at the end of storage, v with its own slow copy (lag in rad in brackets):

| | Pairwise | Glial | Up/down |
|---|---|---|---|
| K, v frozen | 0.58 [0.54, 0.62] (-0.33) | 0.40 [0.36, 0.45] (-0.05) | 0.38 [0.32, 0.44] (-0.88) |
| fully plastic | 0.14 [0.10, 0.17] (-0.45) | 0.08 [0.03, 0.13] (-0.38) | 0.08 [0.03, 0.13] (-0.60) |
| g = 1, tau = 300 | 0.21 [0.16, 0.25] (-0.51) | 0.16 [0.10, 0.22] (-0.54) | 0.18 [0.11, 0.24] (-0.86) |
| g = 4, tau = 30 | 0.19 [0.14, 0.24] (-0.58) | 0.13 [0.08, 0.18] (-0.90) | 0.18 [0.13, 0.23] (-0.93) |
| g = 4, tau = 100 | 0.28 [0.22, 0.33] (-0.52) | 0.27 [0.21, 0.32] (-0.52) | 0.26 [0.21, 0.32] (-0.91) |
| g = 4, tau = 300 | 0.33 [0.28, 0.39] (-0.50) | 0.32 [0.26, 0.37] (-0.37) | 0.29 [0.24, 0.35] (-0.91) |
| g = 4, tau = 1000 | 0.36 [0.30, 0.41] (-0.50) | 0.34 [0.28, 0.39] (-0.31) | 0.30 [0.25, 0.36] (-0.92) |
| g = 16, tau = 300 | 0.46 [0.40, 0.51] (-0.51) | 0.38 [0.34, 0.43] (-0.13) | 0.34 [0.28, 0.40] (-0.89) |
| g = 16, tau = 1000 | 0.47 [0.42, 0.52] (-0.50) | 0.39 [0.34, 0.43] (-0.10) | 0.35 [0.29, 0.41] (-0.89) |

1. **Yes, if K_ref is written once when storage ends and the pull is several times the learning rate.** With g = 4 and tau of 300 or more, recall keeps about 60 % (pairwise) to 80 % (glial, up/down)
   of the frozen alignment; with g = 16 about 80 % and 90 to 95 %. g = 1 is too weak at any tau. Above tau = 300 little changes, up to a reference that never moves (`rigid` in `summary.json`).
2. **How long it lasts follows tau (1 + g).** With a rest of 1000 instead of 60 (16 networks), g = 4 gives chance for tau = 30 and 100, 0.05 to 0.13 for tau = 300, and 0.35 / 0.18 / 0.22
   (pairwise / glial / up/down) for tau = 1000. g = 16, tau = 300 gives 0.39 / 0.31 / 0.24. So the memory fades slowly; it is not permanent unless K_ref is.
3. **The speeds need it too.** With the pull on K only and v fully plastic (tau = 1000), alignment falls to 0.24 / 0.05 / 0.09 at g = 16, although K stays at 0.99 correlation with the stored pattern.
   With v frozen and g = 16 on K it is 0.57 / 0.40 / 0.35, about the frozen level. So the loss that is left for pairwise comes from its speeds.
4. **Without a "keep this now" signal it does not work in this form.** Alignment is 0.02 to 0.16 for g = 1 and 4 and all tau, about the same as fully plastic. A slow reference is
   also slow to write. Five times longer storage (1500, g = 4, 16 networks) raises it only to 0.14 to 0.25. If that network is frozen after storage it recalls 0.53 / 0.40 / 0.27 at tau = 30,
   so a fast reference is written well and then lost; at tau = 300 it recalls 0.32 / 0.23 / 0.14, so a slow one is already written badly.
5. **The pull that protects a memory blocks the next one.** After storing A, a second group B was stored with the pull on (tau = 1000). A is kept (0.30, 0.29, 0.30 at g = 4), B is not learned
   (at most 0.01). Switching the pull off while B is stored and then moving K_ref halfway to K gives both, but weakly: at g = 16, A 0.16 / 0.07 / 0.09 and B 0.27 / 0.16 / 0.16.
6. **Small-world wiring behaves the same** (10 connections per cell, 32 networks, 2 recalls each; g = 4, tau = 300): random wiring keeps 0.36 / 0.26 / 0.23 of 0.46 / 0.32 / 0.27 frozen, local wiring
   0.42 / 0.53 / 0.57 of 0.46 / 0.56 / 0.62. New: on the local ring part of the memory survives with no reference at all (0.21 / 0.38 / 0.40).
   Networks that never stored the group give 0.01 to 0.04 there, so this is memory, not general synchrony.

## Read with care

- **A strong pull is close to a soft freeze.** During the 80 units of the cue, K moves by 0.12 (rms) at g = 4 and 0.05 at g = 16, against 0.30 to 0.35 without a pull. g = 4 is the fairer
  example of "still adapting"; g = 16 recalls better because it adapts less.
- The end-of-storage signal is put in by hand. It stands for something like a neuromodulator or synaptic tag, which the model does not contain.
- The pull is one simple form. Nonlinear forms (for example a K_ref that only changes when K moves far) were not tested and could behave differently without a signal.
- One noise level at recall (0.10), one group size, one cue size. v uses the same g and tau as K. The runs with long rest, long storage and no signal have 16 networks.
- Alignment also drops when recall is late. The glial lag grows from -0.05 to -0.37 at g = 4, tau = 300, so part of its loss is timing.
- The gate in point 5 was tried with one setting only (halfway, tau = 1000).

## Files

Scripts are here; numbers and figures are in `results/3_ring/recall_store_cue/consolidation/`.

- `consol_model.py`: kernel. `python consol_model.py check`: with g = 0 equal to `../../recall_sparse/sparse_model.py` to 1e-13 for all rules; K and K_ref equal to the exact solution to 1e-6.
- `run_consol.py NAME [networks]`: runs (names in `EXPS`, plus `second`, `second_gated`, `nostore`). `runall.sh` runs all; about 1.5 hours on 4 cores. `analyse.py`: `summary.json`. `figs.py`: figures.
- `figures/timescale_sweep.png`, `figures/small_world.png`, `figures/second_memory.png`. `raw/`: scores per network.
