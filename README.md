# Kuramoto oscillators with coupling and conduction-velocity plasticity

Simulations of Kuramoto phase oscillators with Hebbian coupling plasticity (K_ij),
fixed conduction delays, and activity-dependent conduction-velocity (myelin) plasticity
on a ring (tau_ij = d_ij / v_ij). Builds on Niyogi & English (2009) and Karimian et al. (2019).

## Layout

```
code/                         Python scripts (numpy + matplotlib)
  1_coupling_plasticity/      Hebbian K_ij plasticity, no delays (Niyogi & English replication)
    sweeps/                   parameter sweeps and phase diagrams
  2_fixed_delay/              coupling plasticity with a fixed time delay
    sweeps/
  3_ring/                     oscillators on a ring, distance-dependent delays
    simulations/              single ring runs and real-time visualisations
    sweeps/                   K / v phase diagrams on the ring
    small_world/              Watts-Strogatz and distance-biased networks on the ring with the three velocity rules
    velocity_plasticity_pairwise/       pairwise Hebbian velocity rule (Karimian)
    velocity_plasticity_glial_myelin/   glial source-axon rule and myelination/demyelination split
    karimian_figure1/         Karimian et al. Figure 1 replication
    karimian_figure7/         Karimian et al. Figure 7 replication, state classification, profiles
    figure7_myelin/           Figure 7 protocol with glial and myelination/demyelination velocity rules
    figure8_pairwise/         Karimian et al. Figure 8 (K_ij matrices), pairwise Hebbian velocity rule
    figure8_glial/            Figure 8 matrices with the glial velocity rule
    figure8_myelin_updown/    Figure 8 matrices with the myelination/demyelination rule
    figure9_10_pairwise/      Karimian et al. Figures 9 and 10 (v_ij and D_ij matrices), pairwise Hebbian velocity rule
    figure9_10_glial/         Figures 9 and 10 with the glial velocity rule
    figure9_10_myelin_updown/ Figures 9 and 10 with the myelination/demyelination rule
    recall_store_cue/         store a group, cue part of it: recall under each velocity rule, all-to-all; two overlapping groups
      consolidation/          the same test without the freeze: K and v are pulled to a slow reference weight
    recall_sparse/            the same recall test on small-world and modular networks, plus ring pictures and animations
  4_neuron_basics/            first steps in NEURON: one cell, two cells with a delay, a six-cell ring (has its own README)

results/                      figures (.png) and saved data (.npz/.json), same structure as code/
```

## Running

```
pip install -r requirements.txt
python code/3_ring/simulations/Ring_simulation.py
```

The scripts in `code/4_neuron_basics/` also need NEURON: `pip install neuron`.

Scripts write their figures and `.npz` files to the current directory; move them into the
matching `results/` folder to keep things tidy.
