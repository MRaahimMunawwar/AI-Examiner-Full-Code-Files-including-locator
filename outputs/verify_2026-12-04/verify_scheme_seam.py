# -*- coding: utf-8 -*-
"""Prove the boxes -> mark-scheme seam survives `--ids-include-page`.

The Kaggle locator run the user is about to pay for passes `--ids-include-page`, so every box id
comes back prefixed with the page stem (`anonymous_02_1_answer_r13c4` instead of `answer_r13c4`).
Every earlier end-to-end proof on this machine used an UNPREFIXED boxes file, so the mapping that
turns crops into marks has never been run against the ids the new run will actually produce.

This runs `scheme_index.map_answer_boxes` on the genuine 54-box Anonymous 02 pass twice - once as
stored, once with ids rebuilt by the real `qwen_locator.boxes.make_id` + `dedupe_ids` with the page
stem - and requires the (qid, column, idx, row, col) assignment to be identical. It also re-runs the
fixture the earlier proof used, so a regression in either direction shows up.

Run from FYP/locator_engine:
    python outputs/verify_2026-12-04/verify_scheme_seam.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LOC = os.path.abspath(os.path.join(HERE, "..", ".."))
FYP = os.path.abspath(os.path.join(LOC, ".."))
CODE = os.path.join(FYP, "code")
CLOUD = os.path.join(LOC, "cloud")
for p in (CODE, CLOUD):
    if p not in sys.path:
        sys.path.insert(0, p)

from scheme_index import SchemeIndex, map_answer_boxes, question_markers, parse_cell, SchemeMapError  # noqa: E402
from qwen_locator.boxes import make_id, dedupe_ids  # noqa: E402

SCHEME = os.path.join(FYP, "data", "marking", "mark_scheme.json")
REAL = os.path.join(LOC, "pages", "boxes_cells_anon02.json")
FIXTURE = os.path.join(HERE, "_fixture_boxes", "Anonymous 01_1.json")

results = []


def check(cond, label):
    results.append((bool(cond), label))
    print(("  PASS  " if cond else "  FAIL  ") + label)


def load(path):
    doc = json.load(open(path, encoding="utf-8"))
    return doc["boxes"] if isinstance(doc, dict) else doc


def prefixed(boxes, stem):
    """Rebuild ids exactly as `to_pixel_boxes(items, W, H, page=stem)` would."""
    out = []
    for i, b in enumerate(boxes):
        b = dict(b)
        qnum = b.get("q")
        key = ("q%s" % qnum) if qnum is not None else (b.get("label") or b.get("kind") or "")
        b["id"] = make_id(key, stem, i, b.get("kind", "cell"))
        out.append(b)
    return dedupe_ids(out)


def signature(recs):
    return sorted((r["qid"], r["column"], r["idx"], r["row"], r["col"]) for r in recs)


scheme = json.load(open(SCHEME, encoding="utf-8"))
index = SchemeIndex(scheme)
print("scheme objective questions: %s" % sorted(index.by_q))

print("=== the genuine Anonymous 02 pass, ids as stored ===")
real = load(REAL)
markers = question_markers(real)
check(len(markers) >= 1, "at least one Q-marker box (%s)" % [m["qid"] for m in markers])
cells = [b for b in real if parse_cell(b) is not None]
answers = [b for b in cells if str(b.get("kind", "")).lower() == "answer"]
check(len(answers) == 24, "24 answer boxes carry an r<row>c<col> id/label (got %d)" % len(answers))
try:
    base = map_answer_boxes(real, index)
    base_err = None
except SchemeMapError as e:
    base, base_err = None, e
check(base_err is None, "the stored ids map onto the scheme (%s)" % (base_err or "ok"))
if base:
    check(len(base) == len(answers), "one record per answer box (%d)" % len(base))
    print("    columns: %s" % sorted({(r["qid"], r["column"]) for r in base}))

print("=== the same boxes with --ids-include-page ids ===")
stem = "Anonymous 02_1"
pre = prefixed(real, stem)
check(all(b["id"].startswith(stem.lower().replace(" ", "_")) for b in pre),
     "every id is prefixed with the page stem (e.g. %s)" % pre[0]["id"])
check(len({b["id"] for b in pre}) == len(pre), "ids stay unique after the prefix (%d)" % len(pre))
check(all(parse_cell(b) is not None for b in pre if str(b.get("kind")).lower() == "answer"),
     "the r<row>c<col> still parses out of a prefixed id")
check(len(question_markers(pre)) == len(markers),
     "the Q-marker survives the prefix (%d marker(s))" % len(question_markers(pre)))
try:
    pre_recs = map_answer_boxes(pre, index)
    pre_err = None
except SchemeMapError as e:
    pre_recs, pre_err = None, e
check(pre_err is None, "prefixed ids map onto the scheme (%s)" % (pre_err or "ok"))
if base and pre_recs:
    check(signature(base) == signature(pre_recs),
         "the (qid, column, idx, row, col) assignment is identical with and without the prefix")
    check(all(r["box_id"].startswith(stem.lower().replace(" ", "_")) for r in pre_recs),
         "each record carries the prefixed box_id the crops will be named after")
    check(all(r["prompt_box_id"] for r in pre_recs) == all(r["prompt_box_id"] for r in base),
         "prompt pairing is unchanged by the prefix")

print("=== the crop-gate fixture must still be REFUSED, not guessed ===")
# The 48-box rule-grid fixture exists for the crop-quality gate, not for grading: its q values are
# 'r01'..'r12', which never match ^Q\d+$. Mapping it must therefore fail loudly rather than align
# the table to a scheme question by guesswork - that refusal is the behaviour being guarded.
fix = load(FIXTURE)
check(len(question_markers(fix)) == 0,
     "the crop-gate fixture carries no Q-marker (q='r01'.. never matches ^Q\\d+$)")
try:
    map_answer_boxes(fix, index)
    fix_err = None
except SchemeMapError as e:
    fix_err = str(e)
check(fix_err is not None and "no question-number marker" in fix_err,
     "mapping it raises the documented refusal instead of guessing (%s)"
     % (fix_err or "MAPPED - regression"))

bad = [w for ok, w in results if not ok]
print("\n%d checks, %d failed" % (len(results), len(bad)))
for w in bad:
    print("  FAILED: " + w)
sys.exit(1 if bad else 0)
