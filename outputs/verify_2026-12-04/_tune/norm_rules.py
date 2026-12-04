# -*- coding: utf-8 -*-
"""Does illumination normalisation let the ENGINE find the rules it misses on a phone photo?

The engine's rule op is `gray,morph_h:len=35`. On an unevenly lit phone photo a global threshold
drops the faint rules, so snapping has nothing to snap to and the VLM boxes keep their 20-60 px
vertical error. This measures whether dividing the page by a large-blur background estimate (a
preprocessing step on the INPUT of the same engine op, not a second detector) recovers them.
"""
import os
import subprocess
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LOC = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
ENG = os.path.dirname(LOC)
sys.path.insert(0, os.path.join(LOC, "cloud"))
from qwen_locator import rules as RL  # noqa: E402

IMGPROC = (r"C:\Users\MAAZ MUNAWER\Documents\Qoder\2026-10-06\47b23f59"
           r"\mid2_work\pdc-openmp-image-processing-review\build-msvc\imgproc.exe")
PAGE = os.path.join(ENG, "data", "drive-download-20261001T164348Z-1-001", "Anonymous 02", "Anonymous 02_1.jpg")
OUT = os.path.join(LOC, "outputs", "verify_2026-12-04", "_rule_sweep")
os.makedirs(OUT, exist_ok=True)

TRUE_RULES = [2297, 2413, 2527, 2641, 2754, 2868, 2984, 3100, 3217, 3326, 3440]


def engine_rules(src, dst, spec="gray,morph_h:len=35"):
    rc = subprocess.run([IMGPROC, "--mode", "omp", "--threads", "4", "--ops", spec, src, dst],
                        capture_output=True, text=True)
    if rc.returncode != 0 or not os.path.isfile(dst):
        raise SystemExit("engine failed: %s %s" % (rc.stdout[-300:], rc.stderr[-300:]))
    return dst


def normalize(src, dst, sigma):
    g = cv2.imread(src, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    bg = cv2.GaussianBlur(g, (0, 0), sigma)
    n = np.clip(g / np.maximum(bg, 1.0) * 255.0, 0, 255).astype(np.uint8)
    cv2.imwrite(dst, n)
    return dst


def report(tag, rules_png):
    for span in (0.35, 0.15):
        rows, _ = RL.load_rule_positions(rules_png, axis="rows", min_span=span)
        hit = [y for y in TRUE_RULES if any(abs(y - r) <= 6 for r in rows)]
        print("  %-18s span=%.2f rows=%3d  true rules found %2d/%d  missing=%s"
              % (tag, span, len(rows), len(hit), len(TRUE_RULES),
                 [y for y in TRUE_RULES if y not in hit]))
    return rows


base = engine_rules(PAGE, os.path.join(OUT, "sweep_base_h.png"))
print("original page:")
report("orig", base)

for sigma in (25, 50, 90):
    norm = normalize(PAGE, os.path.join(OUT, "sweep_norm_s%d.png" % sigma), sigma)
    r = engine_rules(norm, os.path.join(OUT, "sweep_norm_s%d_h.png" % sigma))
    print("normalised sigma=%d:" % sigma)
    report("norm_s%d" % sigma, r)
