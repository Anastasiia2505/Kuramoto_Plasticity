"""
Step 8: both kinds of plasticity at once.

Script 6 changed the weights (STDP). Script 7 changed the delays (myelination).
Here BOTH rules run together, in the same loop, on the same ring:

    weights follow the STDP rule from script 6   (before -> stronger, after -> weaker)
    delays  follow the myelin rule from script 7  (late -> faster, early -> slower)

There is no new NEURON idea here. It is the two engines you already know, side
by side. The point is to see how they interact: the weights sort themselves into
a one-sided pattern AND the velocities tune themselves, and the ring still pulls
together into synchrony.

What you see:
    left     the ring, cells lighting up. "R" is the synchrony score.
    middle   the synapse weights (STDP)
    right    the axon velocities (myelination)

A word of honesty: two learning rules at once is more delicate than either alone.
With these settings the ring synchronises (R climbs to about 0.85), but nudge the
numbers and the two rules can pull against each other. That is a real feature of
combining plasticity rules, not a bug.

Run it from a terminal:   python 08_both_plasticities_live.py
"""

from neuron import h
from neuron.units import ms, mV
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

h.load_file("stdrun.hoc")

# ---------------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------------
CURRENTS = [0.10, 0.12, 0.14, 0.16, 0.18, 0.20]   # nA, one per cell

# weight rule (as in script 6)
W0 = 0.0008
WMAX = 0.002
A_PLUS = 0.0009
A_MINUS = 0.00099
TAU_STDP = 20.0

# velocity rule (as in script 7)
V0 = 1.0
V_MIN, V_MAX = 0.5, 5.0
EPS_V = 0.06
LAG_SCALE = 3.0

THRESHOLD = 0
T_END = 600.0        # ms (both rules together need a little longer)

N = len(CURRENTS)
SPACING = 2.0
STEP = 2.0
PAUSE = 30
SAVE_GIF = False


# ---------------------------------------------------------------------------
# THE RING (stores stim and listener so they are not garbage-collected)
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

distance = np.zeros((N, N))
W = np.zeros((N, N))
V = np.zeros((N, N))
step_of = np.zeros((N, N), dtype=int)
netcons = {}
for i in range(N):
    for j in range(N):
        if i == j:
            continue
        raw = i - j
        s = raw if abs(raw) <= N - abs(raw) else raw - np.sign(raw) * N
        step_of[i, j] = s
        distance[i, j] = SPACING * abs(s)
        W[i, j] = W0
        V[i, j] = V0
        nc = h.NetCon(cells[j].soma(0.5)._ref_v, cells[i].syn, sec=cells[j].soma)
        nc.threshold = THRESHOLD
        nc.delay = distance[i, j] / V0
        nc.weight[0] = W0
        netcons[i, j] = nc

W_start, V_start = W.copy(), V.copy()

# ---------------------------------------------------------------------------
# THE TWO RULES, IN ONE EVENT LOOP
# ---------------------------------------------------------------------------
pre_trace = np.zeros((N, N)); pre_time = np.zeros((N, N))
post_trace = np.zeros(N); post_time = np.zeros(N)
next_arrival = {key: 0 for key in netcons}
next_post = [0] * N


def decay(value, last_time, now):
    return value * np.exp(-(now - last_time) / TAU_STDP)


def learn_up_to(now):
    spikes = [np.asarray(c.spikes) for c in cells]
    while True:
        event, when, kind = None, np.inf, None
        for (i, j) in netcons:
            q = next_arrival[i, j]
            if q < len(spikes[j]):
                arrive = spikes[j][q] + distance[i, j] / V[i, j]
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
            # (a) weight rule: a message arriving after the receiver fired is "late"
            o = decay(post_trace[i], post_time[i], when)
            W[i, j] = min(max(W[i, j] - A_MINUS * o * (W[i, j] / WMAX), 0.0), WMAX)
            pre_trace[i, j] = decay(pre_trace[i, j], pre_time[i, j], when) + 1.0
            pre_time[i, j] = when
            # (b) velocity rule: same "late -> faster" idea on the delay
            si = spikes[i]
            if len(si):
                lag = when - si[np.argmin(np.abs(si - when))]
                V[i, j] = min(max(V[i, j] + EPS_V * np.tanh(lag / LAG_SCALE),
                                  V_MIN), V_MAX)
            netcons[i, j].weight[0] = W[i, j]
            netcons[i, j].delay = distance[i, j] / V[i, j]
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


def order_parameter(now):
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
# THE PICTURE (three panels)
# ---------------------------------------------------------------------------
fig, (ax_ring, ax_w, ax_v) = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")


def place(position_mm):
    angle = 2 * np.pi * np.asarray(position_mm) / (N * SPACING)
    return np.sin(angle), np.cos(angle)


ax_ring.plot(*place(np.linspace(0, N * SPACING, 200)), color="#cccccc", lw=1.5)
x, y = place(np.arange(N) * SPACING)
dots = ax_ring.scatter(x, y, s=700, c=[-65] * N, cmap="Oranges", vmin=-80, vmax=90,
                       edgecolors="#666666", zorder=3)
for n in range(N):
    ax_ring.text(x[n], y[n], str(n), ha="center", va="center", zorder=4)
messages, = ax_ring.plot([], [], "o", color="#191919", ms=6, zorder=2)
ax_ring.set(xlim=(-1.3, 1.3), ylim=(-1.3, 1.3), aspect="equal")
ax_ring.axis("off")

heat_w = ax_w.imshow(W, cmap="Blues", vmin=0, vmax=WMAX)
ax_w.set_xticks(range(N)); ax_w.set_yticks(range(N))
ax_w.set_xlabel("sender  j"); ax_w.set_ylabel("receiver  i")
ax_w.set_title("weights (STDP)", loc="left")
fig.colorbar(heat_w, ax=ax_w, shrink=0.8, label="weight (uS)")

heat_v = ax_v.imshow(V, cmap="viridis", vmin=V_MIN, vmax=V_MAX)
ax_v.set_xticks(range(N)); ax_v.set_yticks(range(N))
ax_v.set_xlabel("sender  j"); ax_v.set_ylabel("receiver  i")
ax_v.set_title("velocities (myelination)", loc="left")
fig.colorbar(heat_v, ax=ax_v, shrink=0.8, label="velocity (mm/ms)")


def start():
    h.dt = 0.025 * ms
    h.finitialize(-65 * mV)


def next_picture(frame):
    h.continuerun((frame + 1) * STEP * ms)
    learn_up_to(h.t)

    dots.set_array([c.soma(0.5).v for c in cells])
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

    heat_w.set_array(W)
    heat_v.set_array(V)
    ax_ring.set_title(f"t = {h.t:.0f} ms     synchrony R = {order_parameter(h.t - 25):.2f}",
                      loc="left")


film = FuncAnimation(fig, next_picture, init_func=start, interval=PAUSE,
                     frames=round(T_END / STEP), repeat=False)

if SAVE_GIF:
    film.save("08_ring.gif", writer="pillow", dpi=70)
    print("saved 08_ring.gif")
else:
    plt.show()

np.set_printoptions(precision=3, suppress=True)
print("weights:   start all", W0, "  end range %.4f to %.4f uS" % (W[W > 0].min(), W.max()))
print("velocity:  start all", V0, "  end range %.2f to %.2f mm/ms" % (V[V > 0].min(), V.max()))
print(f"synchrony R: early {order_parameter(60):.2f}  ->  late {order_parameter(T_END - 30):.2f}")
