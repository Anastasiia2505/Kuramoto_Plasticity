"""
Step 2: two cells joined by a synapse with an axonal delay.

    current pulse -> [cell A] --- delay = distance / velocity ---> [cell B]

Cell A is the cell from step 1. Cell B gets no current of its own, so if it
fires, the message from A must have caused it.

Run it with:   python 02_two_cells_with_delay.py
"""

from neuron import h
from neuron.units import ms, mV
import matplotlib.pyplot as plt

h.load_file("stdrun.hoc")

# ---------------------------------------------------------------------------
# SETTINGS (the numbers to play with)
# ---------------------------------------------------------------------------
DISTANCE = 5.0       # length of the imagined axon from A to B, in mm
VELOCITY = 1.0       # conduction velocity, in mm/ms (the same number as m/s)
WEIGHT = 0.02        # synapse strength, in microsiemens (uS)

# The same formula as tau_ij = d_ij / v_ij in the ring model.
DELAY = DISTANCE / VELOCITY      # in ms


# ---------------------------------------------------------------------------
# THE CELLS
# ---------------------------------------------------------------------------
# Same steps as in script 1, put in a function because we need two of them.
def make_cell(name):
    soma = h.Section(name=name)
    soma.L = soma.diam = 20      # um
    soma.insert("hh")
    return soma


cell_a = make_cell("cell_a")
cell_b = make_cell("cell_b")

# Only A gets a current pulse.
stim = h.IClamp(cell_a(0.5))
stim.delay, stim.dur, stim.amp = 5, 1, 0.3      # ms, ms, nA

# ---------------------------------------------------------------------------
# THE CONNECTION: two objects, a synapse and a NetCon
# ---------------------------------------------------------------------------
# (a) The synapse sits on the RECEIVING cell. ExpSyn is the simplest built-in
#     one: when a message arrives, its conductance g jumps up by the weight and
#     then decays exponentially. The current it makes is  i = g * (v - e).
syn = h.ExpSyn(cell_b(0.5))
syn.tau = 2          # decay time of the conductance, in ms
syn.e = 0            # reversal potential, in mV. 0 is excitatory: it pulls the
                     # voltage up towards 0. About -80 would make it inhibitory.

# (b) The NetCon ("network connection") is the wire. It watches a voltage in the
#     SENDING cell. When that voltage rises past a threshold, it sends one
#     message ("event") to the synapse, which arrives "delay" ms later.
#     Arguments: what to watch, where to deliver, and which section the watched
#     voltage belongs to.
nc = h.NetCon(cell_a(0.5)._ref_v, syn, sec=cell_a)
nc.threshold = 0     # in mV. Crossing it upwards counts as a spike.
nc.delay = DELAY     # in ms
nc.weight[0] = WEIGHT    # a list, because some synapses need several numbers

# There is no axon here. The delay is a number on the NetCon, and nothing
# travels between the cells. That is the same simplification as tau_ij in the
# ring model. A real axon would be another Section with its own voltage.

# ---------------------------------------------------------------------------
# RECORD
# ---------------------------------------------------------------------------
t_vec = h.Vector().record(h._ref_t)
va_vec = h.Vector().record(cell_a(0.5)._ref_v)
vb_vec = h.Vector().record(cell_b(0.5)._ref_v)
g_vec = h.Vector().record(syn._ref_g)      # synapse conductance, in uS

# A NetCon can also write down spike times. This one delivers to nobody (None),
# so it only listens. We use the existing nc for A and a listener for B.
spikes_a, spikes_b = h.Vector(), h.Vector()
nc.record(spikes_a)
listen_b = h.NetCon(cell_b(0.5)._ref_v, None, sec=cell_b)
listen_b.threshold = 0
listen_b.record(spikes_b)

# ---------------------------------------------------------------------------
# RUN
# ---------------------------------------------------------------------------
# Same loop as before. While it steps forward, NEURON also keeps a queue of
# messages and delivers each one when its arrival time comes.
h.dt = 0.025 * ms
h.finitialize(-65 * mV)
h.continuerun(40 * ms)

# ---------------------------------------------------------------------------
# LOOK AT THE RESULT
# ---------------------------------------------------------------------------
t, g = t_vec.as_numpy(), g_vec.as_numpy()
ta, tb = list(spikes_a), list(spikes_b)
print(f"delay = {DISTANCE} mm / {VELOCITY} mm/ms = {DELAY:.2f} ms")
print("A spikes at (ms):", [round(x, 2) for x in ta])
if ta:
    print("message reaches B at (ms):", [round(x + DELAY, 2) for x in ta])
print("B spikes at (ms):", [round(x, 2) for x in tb])
if ta and tb:
    print(f"from A's spike to B's spike: {tb[0] - ta[0]:.2f} ms "
          f"= {DELAY:.2f} ms delay + {tb[0] - ta[0] - DELAY:.2f} ms for B to respond")

fig, (ax_v, ax_g) = plt.subplots(
    2, 1, sharex=True, figsize=(7, 4.5), height_ratios=[3, 1], layout="constrained")
ax_v.plot(t, va_vec.as_numpy(), color="#257de0", lw=2, label="cell A (sender)")
ax_v.plot(t, vb_vec.as_numpy(), color="#eb6834", lw=2, label="cell B (receiver)")
ax_v.set_ylabel("voltage (mV)")
ax_v.set_title(f"A drives B through a synapse with a {DELAY:g} ms delay", loc="left")
ax_v.legend(frameon=False, loc="upper right")
ax_g.plot(t, g, color="#666666", lw=2)
ax_g.set_ylabel("synapse g (uS)")
ax_g.set_xlabel("time (ms)")
for ax in (ax_v, ax_g):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.2)
fig.savefig("02_two_cells_with_delay.png", dpi=150)
print("saved 02_two_cells_with_delay.png")

plt.show()           # opens the picture in a window. Close it to end the script
