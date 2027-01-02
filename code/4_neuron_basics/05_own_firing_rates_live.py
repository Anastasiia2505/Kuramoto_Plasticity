"""
Step 5: every cell fires on its own, at its own rate.

This is the live ring from script 4. There, one cell got one short pulse and the
others only answered. The one new idea here is that EVERY cell gets a current
that never stops, so every cell fires again and again by itself. A stronger
current gives a faster cell. This is the NEURON version of omega_i, the natural
frequency of oscillator i in the Kuramoto model.

Start with WEIGHT = 0, so the cells ignore each other and you see their own
rates. Then switch the connections on and see what happens to those rates.

Run it from a terminal:   python 05_own_firing_rates_live.py
"""

from neuron import h
from neuron.units import ms, mV
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

h.load_file("stdrun.hoc")

# ---------------------------------------------------------------------------
# SETTINGS (the numbers to play with)
# ---------------------------------------------------------------------------
# One constant current per cell, in nA: cell 0, cell 1, ... cell 5.
# They are mixed up on purpose, so neighbours on the ring differ.
CURRENTS = [0.10, 0.16, 0.12, 0.20, 0.14, 0.18]

WEIGHT = 0           # strength of every synapse, in uS   <- then 0.0002, 0.002
VELOCITY = 1.0       # conduction velocity, in mm/ms      <- later, try 4
THRESHOLD = 0        # voltage that counts as a spike, in mV
T_END = 150.0        # length of the run, in ms

N = len(CURRENTS)    # number of cells
SPACING = 2.0        # distance between neighbours along the ring, in mm

STEP = 0.5           # NEURON runs this many ms between two pictures
PAUSE = 40           # wait between two pictures, in real milliseconds.
                     # Bigger = slower film. Real spikes are far too fast to
                     # see: here 1 ms of cell time lasts at least 0.08 seconds.
SAVE_GIF = False     # True saves a film to a file instead of opening a window


# ---------------------------------------------------------------------------
# THE RING (the same as in scripts 3 and 4)
# ---------------------------------------------------------------------------
class Cell:
    def __init__(self, number):
        self.soma = h.Section(name=f"soma{number}")
        self.soma.L = self.soma.diam = 20
        self.soma.insert("hh")
        self.syn = h.ExpSyn(self.soma(0.5))
        self.syn.tau, self.syn.e = 2, 0
        self.spikes = h.Vector()
        self.listener = h.NetCon(self.soma(0.5)._ref_v, None, sec=self.soma)
        self.listener.threshold = THRESHOLD
        self.listener.record(self.spikes)


cells = [Cell(n) for n in range(N)]

netcons = {}
for i in range(N):                # i receives
    for j in range(N):            # j sends
        if i != j:
            steps = min(abs(i - j), N - abs(i - j))
            nc = h.NetCon(cells[j].soma(0.5)._ref_v, cells[i].syn,
                          sec=cells[j].soma)
            nc.threshold = THRESHOLD
            nc.delay = SPACING * steps / VELOCITY
            nc.weight[0] = WEIGHT
            netcons[i, j] = nc

# ---------------------------------------------------------------------------
# THE NEW PART: A CURRENT THAT NEVER STOPS, ONE FOR EACH CELL
# ---------------------------------------------------------------------------
# The same IClamp electrode as before. Only two things change: every cell has
# one, and "dur" is so long that it never switches off during the run.
# The electrodes go in a list for the usual reason: Python deletes what nobody
# keeps, and a deleted electrode injects nothing.
stims = []
for n in range(N):
    stim = h.IClamp(cells[n].soma(0.5))
    stim.delay = 0               # start at once, in ms
    stim.dur = 1e9               # "forever", in ms
    stim.amp = CURRENTS[n]       # in nA. This sets the cell's own rate
    stims.append(stim)

t_vec = h.Vector().record(h._ref_t)
v_vecs = [h.Vector().record(c.soma(0.5)._ref_v) for c in cells]


def firing_rate(cell, last=4):
    """Spikes per second (Hz), from the last few gaps between spikes."""
    s = list(cell.spikes)[-(last + 1):]
    if len(s) < 2:
        return 0.0
    # Times are in ms, so 1000 turns "per ms" into "per second".
    return 1000 * (len(s) - 1) / (s[-1] - s[0])


# ---------------------------------------------------------------------------
# THE EMPTY PICTURE (only matplotlib, no NEURON)
# ---------------------------------------------------------------------------
fig, (ax_ring, ax_v) = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")


def place(position_mm):
    """Turn a distance along the ring into x, y. 0 is the top, clockwise."""
    angle = 2 * np.pi * np.asarray(position_mm) / (N * SPACING)
    return np.sin(angle), np.cos(angle)


ax_ring.plot(*place(np.linspace(0, N * SPACING, 200)), color="#cccccc", lw=1.5)
x, y = place(np.arange(N) * SPACING)
# The colour of each dot follows voltage: pale at rest, orange in a spike.
dots = ax_ring.scatter(x, y, s=900, c=[-65] * N, cmap="Oranges", vmin=-80, vmax=90,
                       edgecolors="#666666", zorder=3)
for n in range(N):
    ax_ring.text(x[n], y[n], str(n), ha="center", va="center", zorder=4)
messages, = ax_ring.plot([], [], "o", color="#191919", ms=7, zorder=2)
ax_ring.set(xlim=(-1.3, 1.3), ylim=(-1.3, 1.3), aspect="equal")
ax_ring.axis("off")

# All voltages share one plot. Each cell is moved down by GAP so they don't overlap.
GAP = 130
lines = []
for n in range(N):
    ax_v.axhline(THRESHOLD - n * GAP, color="#999999", lw=0.8, ls=":")
    line, = ax_v.plot([], [], color="#257de0", lw=1.5)
    lines.append(line)
# The rate of each cell, written at the right edge and updated as it runs.
rate_texts = [ax_v.text(1.01, -65 - n * GAP, "0 Hz ", transform=ax_v.get_yaxis_transform(),
                        va="center") for n in range(N)]
ax_v.set(xlim=(0, T_END), ylim=(-90 - (N - 1) * GAP, 60), xlabel="time (ms)")
ax_v.set_yticks([-65 - n * GAP for n in range(N)], [f"cell {n}\n{CURRENTS[n]:.2f} nA" for n in range(N)])
ax_v.set_title("Voltage of each cell, and its firing rate now", loc="left")
ax_v.spines[["top", "right"]].set_visible(False)

# Arrange the two halves once, then leave them alone. Redoing it for every
# picture would make the film slow.
fig.canvas.draw()
fig.set_layout_engine("none")


# ---------------------------------------------------------------------------
# RUN A LITTLE, DRAW, REPEAT (the same as in script 4)
# ---------------------------------------------------------------------------
def start():
    """Called once, before the first picture."""
    h.dt = 0.025 * ms
    h.finitialize(-65 * mV)


def next_picture(frame):
    """Called again and again. Each call moves NEURON on by STEP ms."""
    # continuerun means "run until this time", and NEURON carries on from
    # where it stopped last time. That is why it can be called many times.
    h.continuerun((frame + 1) * STEP * ms)

    # NEURON is now paused, so we can read the voltages as plain numbers.
    dots.set_array([c.soma(0.5).v for c in cells])

    # Draw the messages, as in script 4. With WEIGHT = 0 they have no effect, so
    # they are not drawn.
    places = []
    for n, c in enumerate(cells if WEIGHT > 0 else []):
        for t_spike in c.spikes:
            travelled = VELOCITY * (h.t - t_spike)
            if travelled <= N * SPACING / 2:
                places += [n * SPACING + travelled, n * SPACING - travelled]
    messages.set_data(*place(places))

    # Add the newest piece of each voltage trace.
    for n in range(N):
        lines[n].set_data(t_vec.as_numpy(), v_vecs[n].as_numpy() - n * GAP)
        rate_texts[n].set_text(f"{firing_rate(cells[n]):.0f} Hz")

    ax_ring.set_title(f"t = {h.t:.1f} ms     weight {WEIGHT:g} uS     velocity {VELOCITY:g} mm/ms", loc="left")


# FuncAnimation is matplotlib's film maker: it calls next_picture with
# frame = 0, 1, 2, ... Keep it in a variable, or Python deletes it and the film
# stops (the same trap as with the NetCons).
film = FuncAnimation(fig, next_picture, init_func=start, interval=PAUSE,
                     frames=round(T_END / STEP), repeat=False)

if SAVE_GIF:
    film.save("05_ring.gif", writer="pillow", dpi=70)
    print("saved 05_ring.gif")
else:
    plt.show()       # opens the window and plays the film

print(f"weight = {WEIGHT} uS, velocity = {VELOCITY} mm/ms")
for n, c in enumerate(cells):
    print(f"cell {n}: current {CURRENTS[n]:.2f} nA, rate at the end {firing_rate(c):.1f} Hz")
