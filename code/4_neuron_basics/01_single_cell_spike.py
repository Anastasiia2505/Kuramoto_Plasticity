"""
Step 1: one cell, one current pulse, one spike.

Read this file from top to bottom. The numbered comments follow the five things
almost every NEURON script does:

    1. load NEURON    2. build a cell    3. stimulate it
    4. record from it    5. run, then look at the result

Run it with:   python 01_single_cell_spike.py
"""

# ---------------------------------------------------------------------------
# 1. LOAD NEURON
# ---------------------------------------------------------------------------
# "h" is the doorway to the simulator. NEURON is an older program written in C,
# with its own small language called hoc. Everything we ask it to do goes
# through h: h.Section, h.IClamp, h.Vector, and so on.
from neuron import h
from neuron.units import ms, mV      # these only label numbers (ms = 1, mV = 1)
import matplotlib.pyplot as plt

# NEURON's standard run system. h.continuerun() below lives in this file.
h.load_file("stdrun.hoc")

# ---------------------------------------------------------------------------
# 2. BUILD A CELL
# ---------------------------------------------------------------------------
# A "Section" is a piece of cable: a cylinder with a length and a diameter.
# Whole neurons are made of many sections joined together (soma, dendrites,
# axon). Here the cell is a single section, so it has no spatial structure.
soma = h.Section(name="soma")
soma.L = 20          # length, in micrometres (um)
soma.diam = 20       # diameter, in um
soma.nseg = 1        # number of pieces ("segments") NEURON cuts it into.
                     # 1 piece = one voltage for the whole cell.
soma.cm = 1          # membrane capacitance, in uF/cm2 (1 is the default)

# A bare section only has capacitance. It becomes excitable when we insert a
# "mechanism", which is a set of ion channels. "hh" is the built-in
# Hodgkin-Huxley mechanism: sodium channels, potassium channels and a leak.
soma.insert("hh")

# soma(0.5) means "the point halfway along the section". A position always runs
# from 0 (one end) to 1 (other end). With nseg = 1 it is the only segment.
# Channel densities belong to the segment and are given in S/cm2.
print("sodium density   :", soma(0.5).hh.gnabar, "S/cm2")
print("potassium density:", soma(0.5).hh.gkbar, "S/cm2")
print("leak density     :", soma(0.5).hh.gl, "S/cm2")

# ---------------------------------------------------------------------------
# 3. STIMULATE IT
# ---------------------------------------------------------------------------
# IClamp is an electrode that injects current. It sits at one point of the cell,
# so NEURON calls it a "point process". ("hh" is spread over the whole membrane,
# so that is a "density mechanism".)
stim = h.IClamp(soma(0.5))
stim.delay = 5       # when the pulse starts, in ms
stim.dur = 1         # how long it lasts, in ms
stim.amp = 0.3       # how strong it is, in nanoamps (nA)

# ---------------------------------------------------------------------------
# 4. RECORD FROM IT
# ---------------------------------------------------------------------------
# NEURON forgets each value as soon as it moves on, unless we ask it to keep it.
# "soma(0.5).v" is the voltage NOW, a plain number.
# "soma(0.5)._ref_v" is a pointer to WHERE the voltage is stored, so NEURON can
# read it again at every time step. Recording always needs the _ref_ form.
t_vec = h.Vector().record(h._ref_t)
v_vec = h.Vector().record(soma(0.5)._ref_v)
i_vec = h.Vector().record(stim._ref_i)

# ---------------------------------------------------------------------------
# 5. RUN
# ---------------------------------------------------------------------------
# h.dt is the time step, like dt in the Kuramoto scripts. The difference is that
# there we wrote the update line ourselves. Here NEURON holds the equations and
# does the update for every channel and every section.
h.dt = 0.025 * ms

# finitialize sets t = 0, puts every voltage at -65 mV and sets the channels to
# their resting state for that voltage. Without it the run has no clean start.
h.finitialize(-65 * mV)

# continuerun repeats "advance one dt" until this time is reached.
h.continuerun(30 * ms)

# ---------------------------------------------------------------------------
# LOOK AT THE RESULT
# ---------------------------------------------------------------------------
t = t_vec.as_numpy()
v = v_vec.as_numpy()
i = i_vec.as_numpy()
spiked = v.max() > 0
print(f"peak voltage     : {v.max():.1f} mV at t = {t[v.argmax()]:.2f} ms")
print("spike?           :", "yes" if spiked else "no")

fig, (ax_v, ax_i) = plt.subplots(
    2, 1, sharex=True, figsize=(7, 4.5), height_ratios=[3, 1], layout="constrained")
ax_v.plot(t, v, color="#257de0", lw=2)
ax_v.set_ylabel("voltage (mV)")
ax_v.set_title("One Hodgkin-Huxley cell, one current pulse", loc="left")
ax_i.plot(t, i, color="#666666", lw=2)
ax_i.set_ylabel("current (nA)")
ax_i.set_xlabel("time (ms)")
for ax in (ax_v, ax_i):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.2)
fig.savefig("01_single_cell_spike.png", dpi=150)
print("saved 01_single_cell_spike.png")

plt.show()           # opens the picture in a window. Close it to end the script
