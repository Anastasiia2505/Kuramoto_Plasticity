"""
Read approximate v_ij and D_ij values off the paper's own supplement (Fig. S3d and S3e), so our matrices
can be compared with the paper's in numbers. Colours are matched to the printed colour bars of
Figures 9 (0..1) and 10 (-1..1). These are values read from a JPEG, not the authors' data.

Per panel (alpha_v, eps_v):
  v_p90      90th percentile of v_ij, i.e. the level the fast connections settle at. Blurred edge pixels
             (navy mixed with orange gives brown, which is not on the bar) are dropped
  D_mean     mean of D_ij
  D_mean_ours_same_reading   our own D_ij, drawn in the paper's colours at the paper's panel size, JPEG
             compressed and read back the same way. Fine red/blue stripes blur when printed that small, which
             biases the reading, so the paper's D_mean must be compared with this column and not with our raw
             values. Check: at alpha_v = 0, where both show the same stripes, the two readings agree.

Usage: python digitise_paper_S3.py paper.pdf      (needs pdfimages, scipy, pillow) -> paper_S3_digitised.csv
"""
import csv
import glob
import io
import os
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "..", "..", "results", "3_ring")
ALPHA = [1, .9, .8, .7, .6, .5, .4, .3, .2, .1, 0]              # rows of Fig. S3, top to bottom
EPS = [.10, .09, .08, .07, .06, .05, .04, .03, .02, .01, 0]     # columns, left to right
ON_BAR = 25                                                     # max RGB distance for a colour to count as on the bar


def page_image(pdf, page, tmp):
    stem = os.path.join(tmp, f"p{page}")
    subprocess.run(["pdfimages", "-png", "-f", str(page), "-l", str(page), pdf, stem], check=True)
    return np.array(Image.open(sorted(glob.glob(stem + "*"))[0]).convert("RGB")).astype(float)


def colour_bar(img):
    return np.median(img[613:626, 468:924], axis=0)


def runs(profile):
    lab, _ = ndimage.label(ndimage.binary_closing(profile > 150, iterations=2))
    return [(s[0].start, s[0].stop) for s in ndimage.find_objects(lab) if s[0].stop - s[0].start > 50]


def panels(img):
    coloured = (img.max(2) - img.min(2)) > 60
    rows, cols = runs(coloured.sum(1)), runs(coloured.sum(0))
    assert len(rows) == len(cols) == 11, "expected the 11 x 11 grid of Fig. S3"
    for a, r in zip(ALPHA, rows):
        for e, c in zip(EPS, cols):
            yield (a, e), img[r[0] + 6:r[1] - 6, c[0] + 6:c[1] - 6].reshape(-1, 3)


def read_D(px, bar):
    _, i = cKDTree(bar).query(px)
    return float((2 * i / (len(bar) - 1) - 1).mean())


def as_printed(D, bar, size=81, pad=16, quality=75):
    """Our matrix as it would look in Fig. S3e; returns the pixels a panel reading would use."""
    k = np.clip(((D + 1) / 2 * (len(bar) - 1)).round().astype(int), 0, len(bar) - 1)
    page = Image.new("RGB", (size + 2 * pad,) * 2, "white")
    page.paste(Image.fromarray(bar[k].astype(np.uint8)[::-1]).resize((size, size), Image.BOX), (pad, pad))
    f = io.BytesIO()
    page.save(f, "JPEG", quality=quality)
    a = pad + 6
    return np.array(Image.open(f)).astype(float)[a:a + size - 12, a:a + size - 12].reshape(-1, 3)


def main():
    pdf = sys.argv[1]
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        bar_v, bar_d = colour_bar(page_image(pdf, 18, tmp)), colour_bar(page_image(pdf, 19, tmp))
        for key, px in panels(page_image(pdf, 35, tmp)):
            dist, i = cKDTree(bar_v).query(px)
            out[key] = [np.percentile(i[dist < ON_BAR] / (len(bar_v) - 1), 90)]
        for key, px in panels(page_image(pdf, 36, tmp)):
            out[key].append(read_D(px, bar_d))
    z = np.load(os.path.join(RESULTS, "figure8_pairwise", "sd0.01_50trials", "representatives.npz"))
    for (a, e, _), D in zip(z["jobs"], z["D"]):
        val = read_D(as_printed(D.astype(float), bar_d), bar_d)
        for key in out:
            if np.isclose(key[1], e) and (e == 0 or np.isclose(key[0], a)):      # eps_v = 0: same run for all alpha_v
                out[key].append(val)
    with open(os.path.join(RESULTS, "figure9_10_pairwise", "paper_S3_digitised.csv"), "w",
              newline="") as f:
        w = csv.writer(f)
        w.writerow(["alpha_v", "eps_v", "v_p90", "D_mean", "D_mean_ours_same_reading"])
        for (a, e), vals in sorted(out.items()):
            w.writerow([a, e] + [round(float(x), 3) for x in vals])


if __name__ == "__main__":
    main()
