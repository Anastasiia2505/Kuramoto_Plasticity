"""
Step 7: conduction-velocity plasticity. Now the DELAYS change, not the weights.

In script 6 the synapse weights learned. Here the weights are fixed and the
conduction velocities change instead. This stands for myelination: a real axon
conducts faster when glial cells wrap more myelin around it, and that wrapping
depends on activity (Fields 2015; Pajevic et al. 2017).

The rule tunes each axon so its message arrives at the RIGHT TIME, lined up with
when the receiver fires:

    message arrives too late (just after the receiver's spike) -> speed it up
    message arrives too early (well before the spike)          -> slow it down

So each axon is nudged towards delivering in step with its target. When all the
axons do this, the whole ring ends up firing together. Velocity is kept between
V_MIN and V_MAX, because myelin can only do so much.

What you see:
    left    the ring. The black dots are messages; watch some of them speed up.
            "R" in the title is a synchrony score: 0 = scattered, 1 = together.
    right   the velocity of every axon, as a grid that changes as it learns.

One NEURON point worth knowing: you are ALLOWED to change a connection's delay
while the simulation runs (we tested it). The new delay applies to every spike
sent after the change; spikes already on their way keep the delay they left with.

Run it from a terminal:   python 07_velocity_plasticity_live.py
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
CURRENTS = [0.10, 0.12, 0.14, 0.16, 0.18, 0.20]   # nA, one per cell

WEIGHT = 0.002       # every synapse, fixed this time, in uS
V0 = 1.0             # starting velocity of every axon, in mm/ms
V_MIN, V_MAX = 0.5, 5.0     # velocity can only move between these, in mm/ms
EPS_V = 0.06         # how fast the velocity learns
LAG_SCALE = 3.0      # "too late" and "too early" are measured against this, in ms

THRESHOLD = 0        # voltage that counts as a spike, in mV
T_END = 500.0        # length of the run, in ms (needs longer than script 6)

N = len(CURRENTS)
SPACING = 2.0        # distance between neighbours along the ring, in mm

STEP = 2.0           # ms of cell time between two pictures
PAUSE = 30           # wait between pictures, in real ms
SAVE_GIF = False     # True saves a film to a file instead of opening a window


# ---------------------------------------------------------------------------
# THE RING (cells and drive as before; weights fixed)
# ---------------------------------------------------------------------------
class Cell:
    def __init__(self, number):
        self.soma = h.Section(name=f"soma{number}")
        self.soma.L = self.soma.diam = 20
        self.soma.insert("hh")
        self.syn = h.ExpSyn(self.soma(0.5))
        self.syn.tau, self.syn.e = 2, 0
        self.stim = h.IClamp(self.soma(0.5))
        self.stim.delay, self.stim.dur, self.stim.amp = 0, 1e9, CURRENTS[number]
        self.spikes = h.Vector()
        self.listener = h.NetCon(self.soma(0.5)._ref_v, None, sec=self.soma)
        self.listener.threshold = THRESHOLD
        self.listener.record(self.spikes)


cells = [Cell(n) for n in range(N)]

# distance[i, j] is fixed. V[i, j] is the velocity, and changes. The delay that
# NEURON uses is distance / V, so a faster axon has a shorter delay.
distance = np.zeros((N, N))
V = np.zeros((N, N))
step_of = np.zeros((N, N), dtype=int)   # signed ring direction from j to i
netcons = {}
for i in range(N):
    for j in range(N):
        if i == j:
            continue
        raw = i - j
        # shorter way round the ring, as a signed number of steps
        s = raw if abs(raw) <= N - abs(raw) else raw - np.sign(raw) * N
        step_of[i, j] = s
        distance[i, j] = SPACING * abs(s)
        V[i, j] = V0
        nc = h.NetCon(cells[j].soma(0.5)._ref_v, cells[i].syn, sec=cells[j].soma)
        nc.threshold = THRESHOLD
        nc.delay = distance[i, j] / V0
        nc.weight[0] = WEIGHT
        netcons[i, j] = nc

V_start = V.copy()

# ---------------------------------------------------------------------------
# THE NEW PART: THE MYELINATION RULE
# ---------------------------------------------------------------------------
next_arrival = {key: 0 for key in netcons}


def learn_up_to(now):
    """For each message that has arrived, compare its arrival with the receiver's
    nearest spike and nudge that axon's velocity."""
    spikes = [np.asarray(c.spikes) for c in cells]
    while True:
        event, when = None, np.inf
        for (i, j) in netcons:
            q = next_arrival[i, j]
            if q < len(spikes[j]):
                arrive = spikes[j][q] + distance[i, j] / V[i, j]
                if arrive <= now and arrive < when:
                    when, event = arrive, (i, j)
        if event is None:
            break
        i, j = event
        si = spikes[i]
        if len(si):
            nearest = si[np.argmin(np.abs(si - when))]
            lag = when - nearest          # + = arrived after the spike (too late)
            # tanh keeps the nudge between -EPS_V and +EPS_V.
            V[i, j] = min(max(V[i, j] + EPS_V * np.tanh(lag / LAG_SCALE),
                              V_MIN), V_MAX)
            netcons[i, j].delay = distance[i, j] / V[i, j]
        next_arrival[i, j] += 1


def order_parameter(now):
    """Synchrony R at time 'now', from each cell's phase between its spikes."""
    ph = []
    for c in cells:
        s = np.asarray(c.spikes)
        k = np.searchsorted(s, now) - 1
        if 0 <= k < len(s) - 1:
            ph.append(2 * np.pi * (k + (now - s[k]) / (s[k + 1] - s[k])))
    if len(ph) < N:
        return 0.0
    return abs(np.mean(np.exp(1j * np.array(ph))))


# ---------------------------------------------------------------------------
# THE PICTURE
# ---------------------------------------------------------------------------
fig, (ax_ring, ax_v) = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")


def place(position_mm):
    angle = 2 * np.pi * np.asarray(position_mm) / (N * SPACING)
    return np.sin(angle), np.cos(angle)


ax_ring.plot(*place(np.linspace(0, N * SPACING, 200)), color="#cccccc", lw=1.5)
x, y = place(np.arange(N) * SPACING)
dots = ax_ring.scatter(x, y, s=900, c=[-65] * N, cmap="Oranges", vmin=-80, vmax=90,
                       edgecolors="#666666", zorder=3)
for n in range(N):
    ax_ring.text(x[n], y[n], str(n), ha="center", va="center", zorder=4)
messages, = ax_ring.plot([], [], "o", color="#191919", ms=6, zorder=2)
ax_ring.set(xlim=(-1.3, 1.3), ylim=(-1.3, 1.3), aspect="equal")
ax_ring.axis("off")

heat = ax_v.imshow(V, cmap="viridis", vmin=V_MIN, vmax=V_MAX)
ax_v.set_xticks(range(N)); ax_v.set_yticks(range(N))
ax_v.set_xlabel("sender  j"); ax_v.set_ylabel("receiver  i")
ax_v.set_title("velocity of axon j -> i", loc="left")
fig.colorbar(heat, ax=ax_v, shrink=0.8, label="velocity (mm/ms)")


def start():
    h.dt = 0.025 * ms
    h.finitialize(-65 * mV)


def next_picture(frame):
    h.continuerun((frame + 1) * STEP * ms)
    learn_up_to(h.t)

    dots.set_array([c.soma(0.5).v for c in cells])

    # A dot for each message on its way, placed with THIS axon's velocity, so
    # messages on faster axons visibly move quicker.
    places = []
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            for t_spike in cells[j].spikes:
                travelled = V[i, j] * (h.t - t_spike)
                if 0 <= travelled <= distance[i, j]:
                    places.append(j * SPACING + step_of[i, j] * travelled)
    messages.set_data(*place(places))

    heat.set_array(V)
    ax_ring.set_title(f"t = {h.t:.0f} ms     synchrony R = {order_parameter(h.t - 15):.2f}",
                      loc="left")


film = FuncAnimation(fig, next_picture, init_func=start, interval=PAUSE,
                     frames=round(T_END / STEP), repeat=False)

if SAVE_GIF:
    film.save("07_ring.gif", writer="pillow", dpi=70)
    print("saved 07_ring.gif")
else:
    plt.show()

np.set_printoptions(precision=2, suppress=True)
print("velocity at the start (all the same):\n", V_start)
print("\nvelocity at the end (mm/ms):\n", V)
print(f"\nvelocities now range {V[V > 0].min():.2f} to {V.max():.2f} mm/ms")
print(f"synchrony R: early {order_parameter(60):.2f}  ->  late {order_parameter(T_END - 30):.2f}")
