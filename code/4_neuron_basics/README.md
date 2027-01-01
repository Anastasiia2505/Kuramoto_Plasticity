# First steps in NEURON

Three small scripts. Each runs on its own in about a second, prints a few numbers and saves one picture.

| Script | What it shows |
|---|---|
| `01_single_cell_spike.py` | One cell gets a current pulse and fires one spike |
| `02_two_cells_with_delay.py` | That cell's spike travels to a second cell, with a delay, and makes it fire |
| `03_small_ring.py` | Six cells on a ring. Every pair is connected, with a delay set by its distance |

## How to run

Tested with NEURON 9.0.2 on Python 3.13 on Linux. Ready-made Mac versions exist for Python 3.10 to 3.14.

```
pip install neuron matplotlib
python 01_single_cell_spike.py
python 02_two_cells_with_delay.py
python 03_small_ring.py
```

Run them from inside this folder. The pictures are saved wherever you run from. Saved copies are in `results/4_neuron_basics/`.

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

</details>
