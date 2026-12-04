# -*- coding: utf-8 -*-
"""Prove stage_bundle.py warns about a missing question-heading box without changing its refusals.

    python verify_stage_marker.py

The Kaggle notebook already warns before the user leaves the GPU session. This is the laptop-side
equivalent: the marking step (scheme_index.map_answer_boxes) ties a table to a scheme question only
through a box whose q/label/id matches ^Q\\s*0*(\\d+)$, so a bundle that lacks one must say so while
re-staging is still free. It is a WARNING, not a refusal - cropping works without the marker, and
not every page carries an objective question - so every existing refusal must survive untouched.
"""
import io
import json
import os
import shutil
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.abspath(os.path.join(HERE, "..", ".."))
if ENGINE not in sys.path:
    sys.path.insert(0, ENGINE)

import stage_bundle  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = os.path.join(HERE, "_stage_marker")
fails = []
total = []


def check(cond, label):
    total.append(label)
    print(("  PASS  " if cond else "  FAIL  ") + label)
    if not cond:
        fails.append(label)


print("=== the marker predicate ===")
check(stage_bundle.has_question_marker([{"id": "x", "q": "Q1"}]), "q='Q1' counts as a marker")
check(stage_bundle.has_question_marker([{"id": "x", "label": "Q 02"}]), "label='Q 02' counts")
check(stage_bundle.has_question_marker([{"id": "q3", "kind": "question"}]),
      "id='q3' counts (the test is case-insensitive, as in scheme_index)")
check(not stage_bundle.has_question_marker([{"id": "question_r1c1", "label": "r1c1"},
                                            {"id": "answer_r1c2", "label": "r1c2"}]),
      "r<row>c<col> ids are not markers")
check(not stage_bundle.has_question_marker([]), "an empty box list is not a marker")

MARKED = [{"id": "question_heading", "kind": "question", "q": "Q1", "label": "r0c1",
           "x1": 10, "y1": 10, "x2": 100, "y2": 40},
          {"id": "answer_r1c2", "kind": "answer", "label": "r1c2",
           "x1": 110, "y1": 10, "x2": 200, "y2": 40}]
MARKLESS = [{"id": "question_r1c1", "kind": "question", "label": "r1c1",
             "x1": 10, "y1": 10, "x2": 100, "y2": 40},
            {"id": "answer_r1c2", "kind": "answer", "label": "r1c2",
             "x1": 110, "y1": 10, "x2": 200, "y2": 40}]


def run(name, stems, meta=None):
    """Build a bundle + matching pages for `stems` ({stem: boxes}) and stage it."""
    work = os.path.join(ROOT, name)
    shutil.rmtree(work, ignore_errors=True)
    pages = os.path.join(work, "pages")
    os.makedirs(pages)
    bundle = os.path.join(work, "bundle.zip")
    with zipfile.ZipFile(bundle, "w") as zf:
        for stem, boxes in stems.items():
            Image.new("RGB", (400, 600), "white").save(os.path.join(pages, stem + ".png"))
            doc = {"boxes": boxes, "meta": meta if meta is not None else {"width": 400,
                                                                          "height": 600}}
            zf.writestr("%s/boxes.json" % stem, json.dumps(doc))
            zf.writestr("%s/overlay.png" % stem, "not-a-real-png")
    buf = io.StringIO()
    real = sys.stdout
    sys.stdout = buf
    try:
        rc = stage_bundle.main(["--bundle", bundle, "--stage", os.path.join(work, "stage"),
                                "--pages", pages])
    except SystemExit as e:
        rc = e.code
    finally:
        sys.stdout = real
    return rc, buf.getvalue()


print("=== a bundle whose pages all carry a heading box ===")
rc, out = run("marked", {"PageA": MARKED})
check(rc == 0, "staging succeeds (rc=%s)" % rc)
check("WARNING" not in out, "no warning is printed")

print("=== a bundle with no heading box anywhere ===")
rc, out = run("markless", {"PageB": MARKLESS})
check(rc == 0, "staging still succeeds - cropping does not need the marker (rc=%s)" % rc)
check('WARNING: 1 stem(s) carry no question-heading box (q/label like "Q1"): PageB' in out,
      "the warning names the page")
check("map_answer_boxes" in out and "heading line" in out,
      "the warning explains the consequence and the fix")

print("=== a mixed bundle ===")
rc, out = run("mixed", {"PageA": MARKED, "PageB": MARKLESS})
check(rc == 0, "staging succeeds (rc=%s)" % rc)
check("carry no question-heading box (q/label like \"Q1\"): PageB" in out,
      "only the marker-less page is named")
check("PageA" not in out.split("WARNING")[1], "the marked page is not accused")

print("=== the existing refusals survive the new warning ===")
rc, out = run("mismatch", {"PageB": MARKLESS}, meta={"width": 999, "height": 999})
check(rc == 1, "a page-size mismatch still REFUSES (rc=%s)" % rc)
check("PAGE_MISMATCH" in out and "REFUSED" in out, "the provenance refusal is unchanged")
check("no question-heading box" in out, "the marker warning is printed before the refusal")

rc, out = run("empty", {"PageC": []})
check(rc == 1, "an empty boxes.json still REFUSES (rc=%s)" % rc)
check("NO boxes" in out, "the empty-page refusal is unchanged")

rc, out = run("nopage", {"PageD": MARKED}, meta=None)
check(rc == 0, "a bundle whose page image is absent still stages (rc=%s)" % rc)

shutil.rmtree(ROOT, ignore_errors=True)
print("")
print("%d checks, %d failed" % (len(total), len(fails)))
for f in fails:
    print("  FAILED: " + f)
sys.exit(1 if fails else 0)
