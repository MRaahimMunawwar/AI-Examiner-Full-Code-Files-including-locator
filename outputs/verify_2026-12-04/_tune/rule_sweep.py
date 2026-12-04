# -*- coding: utf-8 -*-
"""Sweep rule-detection settings on the Anonymous 02 phone photo and count straddling crops.

Metric: how many snapped boxes still contain a printed row boundary in their interior, measured on
the PAGE image with an Otsu + longest-horizontal-run test (a QC heuristic, never used for snapping).
A crop that contains a row boundary feeds the reader a slice of the neighbouring answer.
"""
import csv
import os
import subprocess
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
LOC = os.path.abspath(os.path.join(HERE, "..", "..", ".."))          # FYP/locator_engine
ENG = os.path.dirname(LOC)                                            # FYP
PAGE = os.path.join(ENG, "data", "drive-download-20261001T164348Z-1-001", "Anonymous 02", "Anonymous 02_1.jpg")
BOXES = os.path.join(LOC, "pages", "boxes_cells_anon02.json")
OUT = os.path.join(LOC, "outputs", "verify_2026-12-04", "_rule_sweep")

page = cv2.imread(PAGE, cv2.IMREAD_GRAYSCALE)


def longest_run(row):
    best = cur = 0
    for v in row:
        if v:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def interior_lines(box, frac=0.5, clearance=8):
    x1, y1, x2, y2 = box
    roi = page[y1:y2, x1:x2]
    if roi.size == 0:
        return []
    _, bw = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    m = bw > 0
    out = []
    for i in range(m.shape[0]):
        if clearance < i < (y2 - y1) - clearance and longest_run(m[i]) >= frac * m.shape[1]:
            out.append(y1 + i)
    return out


CONFIGS = [
    ("baseline  rh35 span0.35", ["--morph-h-len", "35", "--rule-span", "0.35"]),
    ("rh35 span0.20", ["--morph-h-len", "35", "--rule-span", "0.20"]),
    ("rh35 span0.10", ["--morph-h-len", "35", "--rule-span", "0.10"]),
    ("rh35 span0.15 tol60", ["--morph-h-len", "35", "--rule-span", "0.15", "--snap-tol", "60"]),
    ("rh35 span0.15 tol75", ["--morph-h-len", "35", "--rule-span", "0.15", "--snap-tol", "75"]),
    ("rh35 span0.20 tol60", ["--morph-h-len", "35", "--rule-span", "0.20", "--snap-tol", "60"]),
    ("rh25 span0.35", ["--morph-h-len", "25", "--rule-span", "0.35"]),
    ("rh25 span0.15", ["--morph-h-len", "25", "--rule-span", "0.15"]),
    ("rh51 span0.20", ["--morph-h-len", "51", "--rule-span", "0.20"]),
    ("rh15 span0.20", ["--morph-h-len", "15", "--rule-span", "0.20"]),
]

print("%-26s %8s %8s %10s %10s" % ("config", "rules_h", "identical", "straddle", "ans_strad"))
for name, extra in CONFIGS:
    out = os.path.join(OUT, name.split()[0] + "_" + extra[-1].replace(".", ""))
    cmd = [sys.executable, os.path.join(LOC, "crop_pages.py"),
           "--pages", PAGE, "--boxes", BOXES, "--out", out, "--threads", "4",
           "--snap-tol", "45", "--col-span", "0.06"] + extra
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        print("%-26s FAILED rc=%d %s" % (name, p.returncode, (p.stderr or p.stdout)[-200:]))
        continue
    stem_dir = os.path.join(out, "Anonymous 02_1")
    log = os.path.join(out, "batch_log.csv")
    with open(log, newline="", encoding="utf-8-sig") as fh:
        row = list(csv.DictReader(fh))[-1]
    rows = list(csv.DictReader(open(os.path.join(stem_dir, "crops.csv"), newline="", encoding="utf-8-sig")))
    strad = ans_strad = 0
    for r in rows:
        b = [int(float(r[k])) for k in ("x1", "y1", "x2", "y2")]
        if interior_lines(b):
            strad += 1
            if str(r.get("kind", "")).lower() == "answer":
                ans_strad += 1
    print("%-26s %8s %8s %10d %10d" % (name, row["rules_h"], row["identical"], strad, ans_strad))
