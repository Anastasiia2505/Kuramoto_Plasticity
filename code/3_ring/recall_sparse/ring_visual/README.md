# Ring pictures of memory formation and recall (Dec 29, 2026)

100 oscillators coloured by phase, three speed rules (rows), for all-to-all and small-world coupling (k = 10, p = 0.1).

The pictures are in `results/3_ring/recall_sparse/ring_visual/`.

- `ring_recall_all_to_all.png/.pdf`, `ring_recall_small_world.png/.pdf`: before learning, learning, stored, scrambled, recalled, and the time course.
- `ring_recall_*.gif`: the same runs as animations.
- `ring_recall_visual.py`: `python ring_recall_visual.py [stills|gif] [full|k10_p0.1]`.

Illustration only, no new statistics. Settings and seeds are those of `../run_sparse.py`: store 300 (D = 0.2), rest 60, cue 80 (D = 0.10), 30 stored, 10 cued,
glial unscaled (alpha_v = 1). The runs reproduce the saved recall scores.

**Which run is shown.** Network 20, recall 3, the same for all six cases. Of the 192 saved recalls, 12 have a cued alignment within 0.12 of the 48-network mean
in all six cases; this is the one whose run without a cue is also closest to its mean. The snapshot in column 5 is the moment late in the cue whose alignment is closest
to that run's late mean. Rules should be compared with the 48-network means printed in the panels, not with this one run.

**Links.** Drawn only between memory cells; width = |K|, darkness = speed, grey K > 0, blue K < 0 (long slow links, delay near half a cycle).
Links to and from the other 70 cells exist and also learn, but are left out.
