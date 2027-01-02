"""
Step 3: a small ring of cells, where every pair has its own delay.

            cell 0
        5           1        Every cell is connected to every other cell.
        4           2        Cells further apart on the ring have a longer
            cell 3           delay, because delay = distance / velocity.

Cell 0 gets one current pulse. All other cells only hear about it through their
synapses, so the order in which they fire shows the delays.

There is one new idea here: building MANY cells and connections with loops, and
keeping them in lists. The NEURON parts are the same as in script 2.

Run it with:   python 03_small_ring.py
"""

from neuron import h
from neuron.units import ms, mV
import matplotlib.pyplot as plt
import numpy as np

h.load_file("stdrun.hoc")

# ---------------------------------------------------------------------------
# SETTINGS (the numbers to play with)
# ---------------------------------------------------------------------------
N = 6                # number of cells
SPACING = 2.0        # distance between neighbours along the ring, in mm
VELOCITY = 1.0       # conduction velocity, in mm/ms
WEIGHT = 0.02        # strength of every synapse, in uS
T_END = 30.0         # length of the run, in ms
THRESHOLD = 0        # voltage that counts as a spike, in mV

# ---------------------------------------------------------------------------
# DISTANCES AND DELAYS (plain numpy, no NEURON yet)
# ---------------------------------------------------------------------------
# d[i, j] is the distance from cell j to cell i, the short way round the ring.
# tau[i, j] is the delay from j to i. As in the ring model, the first index is
# the receiver and the second is the sender.
d = np.zeros((N, N))
for i in range(N):
    for j in range(N):
        steps = abs(i - j)
        d[i, j] = SPACING * min(steps, N - steps)
tau = d / VELOCITY

print("delays in ms (row = receiver, column = sender):")
print(tau)


# ---------------------------------------------------------------------------
# THE CELLS
# ---------------------------------------------------------------------------
# A small class keeps everything that belongs to one cell together, so that
# cells[3].soma is the soma of cell 3.
class Cell:
    def __init__(self, number):
        self.soma = h.Section(name=f"soma{number}")
        self.soma.L = self.soma.diam = 20       # um
        self.soma.insert("hh")

        # One synapse per cell is enough, even with many senders. Each message
        # that arrives adds its weight to the same conductance g.
        self.syn = h.ExpSyn(self.soma(0.5))
        self.syn.tau = 2                        # ms
        self.syn.e = 0                          # mV, excitatory

        # A NetCon that delivers to nobody and only writes down spike times.
        self.spikes = h.Vector()
        self.listener = h.NetCon(self.soma(0.5)._ref_v, None, sec=self.soma)
        self.listener.threshold = THRESHOLD     # mV
        self.listener.record(self.spikes)


cells = [Cell(n) for n in range(N)]

# ---------------------------------------------------------------------------
# THE CONNECTIONS
# ---------------------------------------------------------------------------
# One NetCon for every ordered pair: j sends, i receives.
#
# Keep the NetCons somewhere. Python deletes an object that nothing refers to,
# and a deleted NetCon is a cut wire: the run still works, but no message
# arrives and there is no error. This is the most common NEURON mistake.
netcons = {}
for i in range(N):
    for j in range(N):
        if i == j:
            continue                            # no connection to itself
        sender, receiver = cells[j], cells[i]
        nc = h.NetCon(sender.soma(0.5)._ref_v, receiver.syn, sec=sender.soma)
        nc.threshold = THRESHOLD                # mV
        nc.delay = tau[i, j]                    # ms, different for each pair
        nc.weight[0] = WEIGHT                   # uS, the same for all pairs
        netcons[i, j] = nc

print("number of connections:", len(netcons))

# ---------------------------------------------------------------------------
# START IT, RECORD, RUN
# ---------------------------------------------------------------------------
# Only cell 0 gets a pulse.
stim = h.IClamp(cells[0].soma(0.5))
stim.delay, stim.dur, stim.amp = 5, 1, 0.3      # ms, ms, nA

t_vec = h.Vector().record(h._ref_t)
v_vecs = [h.Vector().record(c.soma(0.5)._ref_v) for c in cells]

h.dt = 0.025 * ms
h.finitialize(-65 * mV)
h.continuerun(T_END * ms)

# ---------------------------------------------------------------------------
# LOOK AT THE RESULT
# ---------------------------------------------------------------------------
spikes = [list(c.spikes) for c in cells]
t0 = spikes[0][0]
print(f"\ncell 0 fires first, at {t0:.2f} ms")
print("cell  delay from 0  first spike after cell 0  all spike times (ms)")
for n in range(N):
    after = f"{spikes[n][0] - t0:.2f} ms" if spikes[n] else "never fired"
    print(f"{n:3d}   {tau[n, 0]:8.2f} ms   {after:>18}   ",
          [round(float(s), 1) for s in spikes[n]])

# Cell 0 has a second entry, although it got only one pulse. The other cells are
# connected back to it, and their messages return before it has recovered. The
# result is a weak, partial spike that only just touches 0 mV (see the picture).
# Whether it counts as a spike depends on THRESHOLD, and so does everything that
# happens after it. The first wave around the ring does not depend on it.

# One row per cell, so the pattern on the ring can be seen.
fig, axes = plt.subplots(N, 1, sharex=True, sharey=True, figsize=(7, 6),
                         layout="constrained")
for n, ax in enumerate(axes):
    ax.plot(t_vec.as_numpy(), v_vecs[n].as_numpy(), color="#257de0", lw=2)
    ax.set_ylabel(f"cell {n}", rotation=0, ha="right", va="center")
    ax.axvline(t0, color="#666666", lw=1, ls="--")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.2)
axes[0].set_title("Voltage (mV) of each cell. Dashed line: cell 0 fires", loc="left")
axes[-1].set_xlabel("time (ms)")
fig.savefig("03_small_ring.png", dpi=150)
print("saved 03_small_ring.png")

plt.show()           # opens the picture in a window. Close it to end the script
