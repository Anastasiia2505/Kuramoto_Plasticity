# First steps in NEURON

Eight small scripts. Each runs on its own. Scripts 1 to 3 take about a second, print a few numbers, save one picture and open it in a window. Scripts 4 and 5 play a film.

| Script | What it shows |
|---|---|
| `01_single_cell_spike.py` | One cell gets a current pulse and fires one spike |
| `02_two_cells_with_delay.py` | That cell's spike travels to a second cell, with a delay, and makes it fire |
| `03_small_ring.py` | Six cells on a ring. Every pair is connected, with a delay set by its distance |
| `04_watch_ring_live.py` | The same ring, drawn while NEURON is running |
| `05_own_firing_rates_live.py` | The live ring again, but every cell fires by itself at its own rate |
| `06_coupling_plasticity_live.py` | The same ring, but now the synapse weights learn by a timing rule (STDP) |
| `07_velocity_plasticity_live.py` | The same ring, but now the axon delays adapt (myelination), and the ring tunes itself to fire together |
| `08_both_plasticities_live.py` | Both rules at once: the weights and the delays learn together |

## How to run

Tested with NEURON 9.0.2 on Python 3.13 on Linux. Ready-made Mac versions exist for Python 3.10 to 3.14.

```
pip install neuron matplotlib
python 01_single_cell_spike.py
python 02_two_cells_with_delay.py
python 03_small_ring.py
python 04_watch_ring_live.py
python 05_own_firing_rates_live.py
python 06_coupling_plasticity_live.py
python 07_velocity_plasticity_live.py
python 08_both_plasticities_live.py
```

Run them from inside this folder. The pictures are saved wherever you run from. Close a window to end the script. Run scripts 4 and 5 from a terminal: in Spyder or Jupyter the film may show up as a still picture.

## The idea behind the library

In the Kuramoto scripts we wrote the equations and the update loop ourselves. In NEURON we *describe* the cell and NEURON holds the equations and runs the loop. So a script is mostly a list of parts, then one "run" command.

## Script 1: the parts

| Code | Meaning |
|---|---|
| `h` | The doorway to the simulator. Everything goes through it |
| `h.Section` | A cylinder of membrane. One section is our whole cell |
| `soma(0.5)` | The point halfway along the section |
| `soma.insert("hh")` | Adds Hodgkin-Huxley sodium, potassium and leak channels |
| `h.IClamp` | An electrode that injects current |
| `h.Vector().record(..._ref_v)` | Keeps the voltage at every time step. `_ref_v` means "where v is stored", and `v` is only its value now |
| `h.finitialize(-65)` | Sets t = 0 and puts the cell at rest |
| `h.continuerun(30)` | Steps forward by `h.dt` until t = 30 ms |

You should see a peak of 40.2 mV at 6.43 ms.

## Script 2: what is new

| Code | Meaning |
|---|---|
| `h.ExpSyn` | The synapse, placed on the receiving cell. Its conductance jumps when a message arrives, then decays |
| `h.NetCon` | The wire. It watches cell A and sends a message to the synapse when A spikes |
| `nc.threshold` | The voltage that counts as a spike |
| `nc.delay` | How long the message takes, in ms |
| `nc.weight[0]` | How far the conductance jumps, in uS |

You should see A spike at 6.20 ms, the message arrive at 11.20 ms, and B spike at 11.85 ms. The extra 0.65 ms is the time B needs to charge up to a spike.

### Link to the ring model

| Ring model | NEURON |
|---|---|
| oscillator i | a cell |
| `tau_ij = d_ij / v_ij` | `nc.delay` |
| `K_ij` (when positive) | `nc.weight[0]` |
| phase | not stored. It has to be worked out from spike times |

There is no real axon yet. The delay is only a number on the NetCon.

## Script 3: what is new

No new NEURON parts. The new idea is building many of them with loops.

| Code | Meaning |
|---|---|
| `class Cell` | Keeps one cell's soma, synapse and spike times together |
| `cells = [Cell(n) for n in range(N)]` | A list of cells, so `cells[3]` is cell 3 |
| `tau[i, j]` | The delay matrix. Row = receiver, column = sender |
| `netcons[i, j] = nc` | Stores each connection. Without this line Python deletes the connection and its messages never arrive |

You should see cells 1 and 5 fire 2.65 ms after cell 0, cells 2 and 4 after 4.65 ms, and cell 3 after 6.65 ms. Each time is the delay (2, 4 or 6 ms) plus the same 0.65 ms response as in script 2.

Cell 0 is also listed a second time, at 12.6 ms. Messages come back from the other cells before it has recovered, so it makes a weak, partial spike that only just touches 0 mV. With `THRESHOLD = 0` it counts, and the ring then goes quiet.

**Be careful with this part.** The first wave is solid, but what happens after it at this velocity depends on the threshold, because partial spikes sit right around 0 mV. Exercise 11 shows it.

## Script 4: what is new

`h.continuerun(time)` means "run until this time", and NEURON carries on from where it stopped. So we can let it run 0.2 ms, read the voltages, draw them, and repeat. That loop is the whole idea of the script. Later steps can use the same loop to change something while the model runs.

A cell turns orange as its voltage goes up. The black dots are messages on their way. NEURON only stores when a message arrives, so the script works out where to draw it: `velocity * time since the spike`.

The film is slowed down: 1 ms in the model lasts at least 0.2 seconds on screen. Make `PAUSE` bigger to slow it further. `SAVE_GIF = True` saves a file instead of opening a window.

Exercises 8, 9 and 11 can be watched here too, by changing `VELOCITY` and `THRESHOLD` at the top.

## Script 5: what is new

Every cell gets its own `IClamp` whose current never stops (`stim.dur = 1e9`). A steady current makes a cell fire again and again, and a stronger current makes it fire faster.

| Cell | Current (nA) | Own rate (Hz) |
|---|---|---|
| 0 | 0.10 | 62.3 |
| 1 | 0.16 | 74.2 |
| 2 | 0.12 | 67.0 |
| 3 | 0.20 | 79.9 |
| 4 | 0.14 | 70.9 |
| 5 | 0.18 | 77.2 |

**Link to the ring model:** the own rate plays the part of `omega_i`, and `WEIGHT` plays the part of the coupling `K`. One difference: in the Kuramoto model we choose `omega_i` directly. Here we choose a current, and the rate comes out of the channels. These cells also cannot fire slowly. At 0.07 nA the cell does not keep firing, and at 0.08 nA it already fires at 54 Hz.

The number at the right edge of the film is each cell's rate now, from its last few spikes.

## Script 6: what is new

Until now the weights were fixed numbers. Here each weight changes while the ring runs, by a rule called **STDP** (spike-timing-dependent plasticity, Bi & Poo 1998):

- the sender fires just **before** the receiver → the synapse **strengthens**
- the sender fires just **after** the receiver → the synapse **weakens**

A connection grows when it helped to fire the receiver and shrinks when it arrived too late. The right panel is the whole weight grid: row `i`, column `j` is the weight from cell `j` to cell `i`. It starts flat and pale, and you watch squares darken as it learns.

**Link to the ring model:** this is the spiking, timing-based cousin of the Hebbian `K` rule. One honest difference: the `K` rule is **symmetric** (it strengthens any in-phase pair in both directions), while STDP is **one-sided** (it tells "before" from "after"), so for each pair it strengthens one direction and weakens the other. If you'd rather see the symmetric `cos(phase)` version that matches the `K` rule exactly, ask and I'll add it as script 6b.

**What is robust, and what is not.** The robust result is that every connection becomes **one-sided**: after learning, the weight from `j` to `i` and the weight from `i` to `j` are very different. This happens fast, within about 40 ms. *Which* direction wins for a pair depends on the exact spike timing between those two cells, which comes from both their rates and the delay between them. With the currents rising around the ring (the default), the winner is easy to read: the faster cell drives the slower one. Scramble the currents (exercise 17) and the winners are still one-sided but no longer line up with the rates.

A practical note: the weights use **soft bounds** (`A_PLUS` is scaled by `(WMAX - w)` and `A_MINUS` by `w`), which slow a weight as it nears the top or bottom so it stays graded instead of slamming to 0 or `WMAX`. Without them, strong excitation can push a cell into depolarisation block, where it is held depolarised and stops spiking.

## Script 7: what is new

In script 6 the weights changed. Here the weights are **fixed** and the **conduction velocities** change instead. This stands for **myelination**: a real axon conducts faster when glial cells wrap more myelin around it, and how much they wrap depends on activity (Fields 2015; Pajevic et al. 2017).

The delay NEURON uses is `distance / velocity`, so a faster axon has a shorter delay. The rule tunes each axon so its message lands in step with the receiver:

- the message arrives **too late** (just after the receiver's spike) → **speed it up**
- the message arrives **too early** (well before the spike) → **slow it down**

Velocity is kept between `V_MIN` and `V_MAX`, because myelin can only do so much.

**The result:** with fixed, uniform delays the cells stay scattered. When the delays are allowed to adapt, the ring tunes itself and ends up firing together. The synchrony score `R` in the title (0 = scattered, 1 = together) climbs from about 0.2 to about 0.95 over the run. The right panel shows the velocity of every axon changing from flat to varied. I checked the control: with the rule off (`EPS_V = 0`), `R` stays near 0.25 the whole time, so the synchrony really comes from the velocity tuning, not from time passing.

**A NEURON point worth knowing.** Earlier I wasn't sure NEURON would let a connection's delay change in the middle of a run (it will not let the older ring scripts do some things mid-run). I tested it: you **can** set `nc.delay` while the simulation runs. The new delay applies to every spike sent after the change; a spike already travelling keeps the delay it left with. So velocity plasticity works the same way as the weight plasticity in script 6, just changing `nc.delay` instead of `nc.weight[0]`.

**Link to the ring model:** this is a spiking, timing-based version of the velocity rules in your Kuramoto work (`v_ij`, with `tau_ij = d_ij / v_ij`). The tuning-for-coincident-arrival idea is the myelination-for-synchrony hypothesis from the Fields and Pajevic papers.

## Script 8: both at once

This runs the weight rule from script 6 and the delay rule from script 7 together, in the same loop, on the same ring. There is no new NEURON idea; it is the two engines you already know side by side. The picture has three panels: the ring, the weight grid (STDP), and the velocity grid (myelination).

With the default settings both patterns form and the ring still synchronises (`R` climbs to about 0.85). But two learning rules at once is more delicate than either alone: nudge the numbers and the two rules can pull against each other, and the synchrony can fail to appear. That is a real feature of combining plasticity rules, worth knowing before trusting a big model that stacks several of them.

One thing the combination taught me, which the single-rule scripts hid: if the weights start too weak, the fastest cell can drive the slower cells into **depolarisation block** (held depolarised, so they stop firing). The soft weight bounds and the starting weight in this script are chosen to avoid that. It is the same trap as forgetting to keep a Python reference to a NetCon: easy to miss, and the cells just go quiet with no error.

## Try these

Change one number, guess what will happen, then run it.

Script 1:
1. `stim.amp = 0.05`. Is it still a spike?
2. `stim.amp = 0.6`. Is the spike twice as tall?
3. `stim.amp = 0.1` and `stim.dur = 20`. How many spikes?

Script 2:

4. `VELOCITY = 0.5`. When does B fire now?
5. `WEIGHT = 0.002`. The delay is the same, so why is B later?
6. `WEIGHT = 0.0005`. Does B fire?
7. `syn.e = -80`. What kind of synapse is this now?

Script 3:

8. `VELOCITY = 2.0`. When does cell 3 fire?
9. `VELOCITY = 0.5` and `T_END = 200`. Does the ring still go quiet?
10. Replace `netcons[i, j] = nc` with `pass`. What happens, and is there an error?
11. `T_END = 300`, then try `THRESHOLD = -20` and `THRESHOLD = 10`. Compare the spike counts.

Script 5 (the script starts with `WEIGHT = 0`, so run it like that first):

12. `WEIGHT = 0.0002`. Do the cells still have different rates?
13. `WEIGHT = 0.002`. What happens to the rates? Do the cells also fire at the same moment?
14. Keep `WEIGHT = 0.002` and set `VELOCITY = 4`. What changes?

Script 6 (watch the right panel, the weight grid):

15. Run it as it is. Does the grid stay flat, or does a pattern appear?
16. `A_PLUS = 0` (turn off strengthening). What happens to every weight?
17. Scramble `CURRENTS`, e.g. `[0.10, 0.18, 0.12, 0.20, 0.14, 0.16]`. Is the grid still one-sided?

Script 7 (watch the `R` score in the left title and the velocity grid on the right):

18. Run it as it is. Does `R` climb? Roughly how high by the end?
19. `EPS_V = 0` (turn the rule off). Does the ring still synchronise?
20. `V_MAX = 1.2` (barely above the start). Can it still synchronise with so little room to speed up?

Script 8:

21. Run it. Do both grids change? Roughly where does `R` end up?
22. `EPS_V = 0` (only the weights learn). Does it still synchronise as well?
23. `A_PLUS = 0` and `A_MINUS = 0` (only the delays learn). How does that compare to script 7?

<details>
<summary>Answers (from running each one)</summary>

1. No. The voltage only reaches -61.7 mV.
2. No. The peak is 41.8 mV instead of 40.2. A spike is all or nothing.
3. Two.
4. At 16.85 ms. The delay doubled from 5 to 10 ms.
5. B fires at 13.68 ms. A weaker synapse charges B more slowly.
6. No. The message still arrives, but the push is too small to reach threshold.
7. Inhibitory. B does not fire.
8. 3.65 ms after cell 0. The delay from cell 0 halves from 6 to 3 ms.
9. No. One pulse keeps it firing to the end of the run. A cell that has just fired cannot fire a full spike again straight away. In the slow ring the messages come back later, after the cells have recovered. Cells 0, 2, 4 end up firing together and cells 1, 3, 5 about 4 ms later. The ring kept going for every threshold I tried from -30 to 20 mV.
10. Only cell 0 fires, and there is no error message.
11. At `VELOCITY = 1.0`, a threshold of 10 gives one spike per cell. A threshold of -20 counts the partial spikes, and the activity lasts until about 46 ms. The first wave shifts by only about 0.1 ms.
12. Yes, from about 66 to 81 Hz at the end of the film. The messages nudge the cells but are too weak to bring them together.
13. All six fire at 87.9 Hz, which is faster than any of them alone, most likely because the messages arrive while the receiver is getting ready for its next spike and push it over early. They share a rate but not a moment: the spikes are spread over several ms.
14. They still share one rate, now 67.7 Hz, and they fire nearly together, within about 2.5 ms. The cell with the strongest current goes first and the weakest last. With shorter delays most messages probably arrive just after the receiver has fired, when they cannot speed it up.
15. A pattern appears. The grid starts flat and within about 40 ms becomes one-sided: for most pairs, one of the two directions is dark and the other is pale.
16. Every weight drifts down towards 0, because only weakening is left. The cells fall back to their own separate rates.
17. Yes, still one-sided, but the dark squares no longer follow the cell numbers. The winning direction for each pair now depends on where the cells sit on the ring as well as their rates.
18. Yes. It starts near 0.2 and reaches about 0.95. Most of the rise happens in the second half, once the velocities have spread out (the velocities are about 80% of the way by 390 ms).
19. No. With fixed delays `R` stays near 0.25 and even drifts down a little. The velocity grid stays one flat colour.
20. Much less well. With almost no room to change the delays, the ring can only tune a little, so `R` stays low. The freedom to re-time the axons is what lets it synchronise.
21. Yes, both grids change: the weight grid becomes one-sided and the velocity grid spreads from flat to varied. `R` ends near 0.85.
22. Less well, and it depends on the numbers. The weight rule alone does not re-time the axons, so the main driver of synchrony here is the delay rule.
23. It is close to script 7, because the delay rule is doing most of the work. The extra weight learning mostly reshapes which connections are strong while the ring synchronises.

</details>
