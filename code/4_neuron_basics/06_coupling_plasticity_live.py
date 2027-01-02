"""
Step 6: coupling plasticity. The synapse weights change while the ring runs.

Until now the weights were fixed. Here each synapse follows a simple, biological
learning rule called STDP (spike-timing-dependent plasticity, Bi & Poo 1998):

    if the sender fires just BEFORE the receiver   -> the synapse STRENGTHENS
    if the sender fires just AFTER the receiver    -> the synapse WEAKENS

So a connection grows when it actually helped to fire the receiver, and shrinks
when it arrived too late to matter. This is the spiking, timing-based cousin of
the Hebbian K rule in your Kuramoto model. One difference: the K rule is
symmetric (it strengthens any in-phase pair both ways), while STDP is one-sided
(it tells apart "before" from "after"), so it picks a direction for each pair.

What you see:
    left    the ring, cells lighting up as they fire (as in script 5)
    right   the weight of every synapse, as a grid that changes as it learns.
            Row i, column j is the strength of the connection from cell j to
            cell i. It starts flat and grey, then some squares darken.

Run it from a terminal:   python 06_coupling_plasticity_live.py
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
# Currents rise around the ring, so cell 0 is the slowest and cell 5 the
# fastest. With this order the learned pattern is easy to read. Scramble the
# order and the pattern is messier (the README says more about this).
CURRENTS = [0.10, 0.12, 0.14, 0.16, 0.18, 0.20]   # nA, one per cell

W0 = 0.0008          # starting weight of every synapse, in uS
WMAX = 0.002         # the most a synapse can grow to, in uS
A_PLUS = 0.0009      # how much a "before" pairing strengthens a synapse
A_MINUS = 0.00099    # how much an "after" pairing weakens it (a bit more)
TAU_STDP = 20.0      # how close in time two spikes must be to matter, in ms

VELOCITY = 1.0       # conduction velocity, in mm/ms
THRESHOLD = 0        # voltage that counts as a spike, in mV
T_END = 250.0        # length of the run, in ms

N = len(CURRENTS)
SPACING = 2.0        # distance between neighbours along the ring, in mm

STEP = 2.0           # ms of cell time between two pictures
PAUSE = 40           # wait between pictures, in real ms (bigger = slower film)
SAVE_GIF = False     # True saves a film to a file instead of opening a window


# ---------------------------------------------------------------------------
# THE RING (the same cells, synapses and drive as in script 5)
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

# Delays, and one NetCon per ordered pair. W holds the current weights so we can
# both draw them and change them. netcons[i, j] is the connection from j to i.
delay = np.zeros((N, N))
W = np.zeros((N, N))
netcons = {}
for i in range(N):
    for j in range(N):
        if i == j:
            continue
        steps = min(abs(i - j), N - abs(i - j))
        delay[i, j] = SPACING * steps / VELOCITY
        nc = h.NetCon(cells[j].soma(0.5)._ref_v, cells[i].syn, sec=cells[j].soma)
        nc.threshold = THRESHOLD
        nc.delay = delay[i, j]
        nc.weight[0] = W0
        netcons[i, j] = nc
        W[i, j] = W0

W_start = W.copy()

# ---------------------------------------------------------------------------
# THE NEW PART: THE LEARNING RULE
# ---------------------------------------------------------------------------
# STDP is usually written with "traces". Each cell leaves a memory of its recent
# spikes that fades away with time constant TAU_STDP:
#   pre_trace[i, j]  remembers spikes from j that have ARRIVED at cell i
#   post_trace[i]    remembers cell i's own spikes
# When cell i fires, we add A_PLUS * pre_trace to each incoming weight: a sender
# that fired recently gets credit. When a message ARRIVES at i, we subtract
# A_MINUS * post_trace: if i has just fired, that message came too late.
# The (WMAX - w) and (w) factors are "soft bounds": they slow a weight down as
# it nears the top or the bottom, so weights stay graded instead of slamming to
# 0 or WMAX.
pre_trace = np.zeros((N, N))
pre_time = np.zeros((N, N))
post_trace = np.zeros(N)
post_time = np.zeros(N)
next_arrival = {key: 0 for key in netcons}   # how many of j's spikes we have used
next_post = [0] * N


def decay(value, last_time, now):
    return value * np.exp(-(now - last_time) / TAU_STDP)


def learn_up_to(now):
    """Handle every spike arrival and every spike that happened up to time 'now',
    in the order they occurred, and change the weights."""
    spikes = [np.asarray(c.spikes) for c in cells]
    while True:
        # Find the earliest event we have not dealt with yet.
        event, when, kind = None, np.inf, None
        for (i, j) in netcons:
            q = next_arrival[i, j]
            if q < len(spikes[j]):
                arrive = spikes[j][q] + delay[i, j]      # message reaches i here
                if arrive <= now and arrive < when:
                    when, event, kind = arrive, (i, j), "arrival"
        for i in range(N):
            q = next_post[i]
            if q < len(spikes[i]) and spikes[i][q] <= now and spikes[i][q] < when:
                when, event, kind = spikes[i][q], i, "spike"
        if event is None:
            break

        if kind == "arrival":
            i, j = event
            o = decay(post_trace[i], post_time[i], when)
            W[i, j] = min(max(W[i, j] - A_MINUS * o * (W[i, j] / WMAX), 0.0), WMAX)
            pre_trace[i, j] = decay(pre_trace[i, j], pre_time[i, j], when) + 1.0
            pre_time[i, j] = when
            netcons[i, j].weight[0] = W[i, j]
            next_arrival[i, j] += 1
        else:
            i = event
            for j in range(N):
                if i == j:
                    continue
                a = decay(pre_trace[i, j], pre_time[i, j], when)
                W[i, j] = min(max(W[i, j] + A_PLUS * a * ((WMAX - W[i, j]) / WMAX),
                                  0.0), WMAX)
                netcons[i, j].weight[0] = W[i, j]
            post_trace[i] = decay(post_trace[i], post_time[i], when) + 1.0
            post_time[i] = when
            next_post[i] += 1


# ---------------------------------------------------------------------------
# THE PICTURE
# ---------------------------------------------------------------------------
fig, (ax_ring, ax_w) = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")


def place(position_mm):
    angle = 2 * np.pi * np.asarray(position_mm) / (N * SPACING)
    return np.sin(angle), np.cos(angle)


ax_ring.plot(*place(np.linspace(0, N * SPACING, 200)), color="#cccccc", lw=1.5)
x, y = place(np.arange(N) * SPACING)
dots = ax_ring.scatter(x, y, s=900, c=[-65] * N, cmap="Oranges", vmin=-80, vmax=90,
                       edgecolors="#666666", zorder=3)
for n in range(N):
    ax_ring.text(x[n], y[n], str(n), ha="center", va="center", zorder=4)
messages, = ax_ring.plot([], [], "o", color="#191919", ms=7, zorder=2)
ax_ring.set(xlim=(-1.3, 1.3), ylim=(-1.3, 1.3), aspect="equal")
ax_ring.axis("off")

# The weight grid. imshow draws a matrix as coloured squares.
heat = ax_w.imshow(W, cmap="Blues", vmin=0, vmax=WMAX)
ax_w.set_xticks(range(N)); ax_w.set_yticks(range(N))
ax_w.set_xlabel("sender  j"); ax_w.set_ylabel("receiver  i")
ax_w.set_title("synapse weight from j to i", loc="left")
fig.colorbar(heat, ax=ax_w, shrink=0.8, label="weight (uS)")


def start():
    h.dt = 0.025 * ms
    h.finitialize(-65 * mV)


def next_picture(frame):
    h.continuerun((frame + 1) * STEP * ms)
    learn_up_to(h.t)

    dots.set_array([c.soma(0.5).v for c in cells])
    places = []
    for n, c in enumerate(cells):
        for t_spike in c.spikes:
            travelled = VELOCITY * (h.t - t_spike)
            if travelled <= N * SPACING / 2:
                places += [n * SPACING + travelled, n * SPACING - travelled]
    messages.set_data(*place(places))

    heat.set_array(W)
    ax_ring.set_title(f"t = {h.t:.0f} ms", loc="left")


film = FuncAnimation(fig, next_picture, init_func=start, interval=PAUSE,
                     frames=round(T_END / STEP), repeat=False)

if SAVE_GIF:
    film.save("06_ring.gif", writer="pillow", dpi=70)
    print("saved 06_ring.gif")
else:
    plt.show()

np.set_printoptions(precision=4, suppress=True)
print("weights at the start (all the same):\n", W_start)
print("\nweights at the end:\n", W)
print("\nFor each pair, the two directions now differ. Biggest gaps:")
pairs = sorted(((abs(W[i, j] - W[j, i]), i, j) for i in range(N) for j in range(i + 1, N)),
               reverse=True)
for gap, i, j in pairs[:4]:
    strong = f"{j}->{i}" if W[i, j] > W[j, i] else f"{i}->{j}"
    print(f"  cells {i} and {j}: the {strong} direction won "
          f"({W[i, j]:.4f} vs {W[j, i]:.4f})")
