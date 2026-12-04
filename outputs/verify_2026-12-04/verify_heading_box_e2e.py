# -*- coding: utf-8 -*-
"""Prove the newly requested question-heading box is safe for the crop pipeline and the mapping.

    python verify_heading_box_e2e.py

The notebook now asks the locator for ONE box on the printed question heading line
(kind=question, q="Q1"), because scheme_index.map_answer_boxes ties a table to a scheme question
through exactly such a box. That is a new kind of box flowing into a pipeline that was proven on
the 54-box Anonymous 02 pass, so this checks the two things that could go wrong:

  1. cropping - crop_pages.py crops EVERY box, so the heading box becomes a 55th crop. It must not
     change the crop-quality gate's answer counts or flags.
  2. mapping - a second marker box must not change which scheme question the answers map to, and a
     ROGUE marker (a heading box for a different question that lands below the real marker) must
     not silently re-assign the table.

Run from FYP/locator_engine.
"""
import csv
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LOC = os.path.abspath(os.path.join(HERE, "..", ".."))
FYP = os.path.abspath(os.path.join(LOC, ".."))
CODE = os.path.join(FYP, "code")
CLOUD = os.path.join(LOC, "cloud")
for p in (CODE, CLOUD):
    if p not in sys.path:
        sys.path.insert(0, p)

from scheme_index import (SchemeIndex, map_answer_boxes, question_markers,  # noqa: E402
                          SchemeMapError)

SCHEME = os.path.join(FYP, "data", "marking", "mark_scheme.json")
REAL = os.path.join(LOC, "pages", "boxes_cells_anon02.json")
PAGE = os.path.join(FYP, "data", "drive-download-20261001T164348Z-1-001",
                    "Anonymous 02", "Anonymous 02_1.jpg")
STEM = "Anonymous 02_1"
ROOT = os.path.join(HERE, "_heading_box")

results = []


def check(cond, label):
    results.append((cond, label))
    print(("  PASS  " if cond else "  FAIL  ") + label)


def signature(recs):
    return sorted((r["qid"], r["column"], r["idx"], r["row"], r["col"]) for r in recs)


def map_boxes(boxes):
    try:
        return map_answer_boxes(boxes, index), None
    except SchemeMapError as e:
        return None, str(e)


doc = json.load(open(REAL, encoding="utf-8"))
boxes = doc["boxes"]
meta = doc.get("meta") or {}
W, H = int(meta.get("width") or 0), int(meta.get("height") or 0)
index = SchemeIndex(json.load(open(SCHEME, encoding="utf-8")))

print("=== the genuine pass as stored ===")
base_recs, base_err = map_boxes(boxes)
check(base_err is None, "the stored 54 boxes map cleanly (%s)" % (base_err or "ok"))
base_sig = signature(base_recs or [])
marks = question_markers(boxes)
print("    markers: %s" % [(m["qid"], m["y1"]) for m in marks])
print("    answers mapped: %d" % len(base_recs or []))

top = min(b["y1"] for b in boxes)
ans_top = min(b["y1"] for b in boxes if str(b.get("kind", "")).lower() == "answer")
if not W or not H:
    from PIL import Image
    with Image.open(PAGE) as im:
        W, H = im.size


def heading(q, y1, y2, bid="question_heading"):
    return {"id": bid, "kind": "question", "q": q, "label": "heading",
            "x1": int(0.06 * W), "y1": int(y1), "x2": int(0.94 * W), "y2": int(y2)}


hy2 = max(1, top - 6)
hy1 = max(0, hy2 - int(0.035 * H))

print("=== a heading box for the SAME question, above the table ===")
same = boxes + [heading("Q1", hy1, hy2)]
recs, err = map_boxes(same)
check(err is None, "the 55-box page still maps (%s)" % (err or "ok"))
check(signature(recs or []) == base_sig,
      "the (qid, column, idx, row, col) assignment is unchanged")
check(len(question_markers(same)) == len(marks) + 1, "the heading box is recognised as a marker")

print("=== a ROGUE heading box for a DIFFERENT question, below the real marker ===")
m_y1 = min(m["y1"] for m in marks)
ry1 = m_y1 + 1
ry2 = ry1 + 20
rogue = boxes + [heading("Q2", ry1, ry2, bid="question_heading_q2")]
r_recs, r_err = map_boxes(rogue)
if r_err is not None:
    print("    refusal: %s" % r_err)
check(r_err is not None or signature(r_recs) == base_sig,
      "a rogue marker cannot silently re-assign the table (%s)"
      % (("refused: " + r_err.split(".")[0]) if r_err else "mapped identically"))

print("=== the engine: does the extra box perturb the crop gate? ===")
if not os.path.isfile(PAGE):
    check(False, "the Anonymous 02 page image is present")
else:
    shutil.rmtree(ROOT, ignore_errors=True)
    rows = {}
    for name, blist in (("base", boxes), ("heading", same)):
        bdir = os.path.join(ROOT, name, "boxes")
        out = os.path.join(ROOT, name, "out")
        os.makedirs(bdir)
        json.dump({"boxes": blist, "meta": meta},
                  open(os.path.join(bdir, STEM + ".json"), "w", encoding="utf-8"))
        proc = subprocess.run([sys.executable, os.path.join(LOC, "crop_pages.py"),
                               "--pages", PAGE, "--boxes", bdir, "--out", out,
                               "--threads", "4"],
                              capture_output=True, text=True)
        log = os.path.join(out, "batch_log.csv")
        row = {}
        if os.path.isfile(log):
            with open(log, newline="", encoding="utf-8-sig") as fh:
                for r in csv.DictReader(fh):
                    row = r
        rows[name] = row
        print("    %-8s rc=%d status=%s boxes=%s crops=%s answers=%s/%s/%s"
              % (name, proc.returncode, row.get("status"), row.get("n_boxes"),
                 row.get("n_crops"), row.get("n_answer"), row.get("n_answer_straddle"),
                 row.get("n_answer_blank")))
        print("    %-8s flags=%s" % (name, row.get("flags") or "-"))

    b, h = rows.get("base", {}), rows.get("heading", {})
    # FLAGGED is the quality gate speaking, not a pipeline failure - and it is the KNOWN state of
    # this page at the current MAX_SIDE (11 of 24 answer crops carry a printed row boundary). What
    # must not happen is the extra box turning a working run into a broken one.
    FAIL_STATES = {"ERROR", "SNAP_FAILED", "RULES_FAILED", "PAGE_MISMATCH", "BAD_BOXES", "NO_BOXES"}
    check(b.get("status") == h.get("status") and b.get("status") not in FAIL_STATES,
          "both runs reach the same status and neither fails (%s / %s)"
          % (b.get("status"), h.get("status")))
    check(int(h.get("n_boxes") or 0) == int(b.get("n_boxes") or 0) + 1,
          "the heading box adds exactly one box (%s -> %s)" % (b.get("n_boxes"), h.get("n_boxes")))
    check(int(h.get("n_crops") or 0) == int(b.get("n_crops") or 0) + 1,
          "and exactly one crop (%s -> %s)" % (b.get("n_crops"), h.get("n_crops")))
    for field in ("n_answer", "n_answer_straddle", "n_answer_blank", "flags"):
        check(h.get(field) == b.get(field),
              "%s is unchanged (%s)" % (field, b.get(field)))
    crops = os.path.join(ROOT, "heading", "out", STEM, "crops")
    check(os.path.isdir(crops) and any("heading" in f for f in os.listdir(crops)),
          "the heading crop exists and is named after the box id")
    shutil.rmtree(ROOT, ignore_errors=True)

bad = [w for ok, w in results if not ok]
print("")
print("%d checks, %d failed" % (len(results), len(bad)))
for w in bad:
    print("  FAILED: " + w)
sys.exit(1 if bad else 0)
