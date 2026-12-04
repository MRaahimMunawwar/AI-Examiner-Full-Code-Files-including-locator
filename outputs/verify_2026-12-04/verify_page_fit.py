# -*- coding: utf-8 -*-
"""Checks for the page-fit guard (crop_pages.page_fit_problems) and its two call sites.

    python verify_page_fit.py

The guard exists because a boxes file produced for a different scan is the failure that looks like
a crop problem but is a provenance problem. It is checked at three levels here:

  * the helper itself, against the real boxes files and the real page images;
  * the driver, which must refuse before any engine work (status PAGE_MISMATCH, no crops);
  * the end-to-end pipeline, which must not grade such a page.

It also records, honestly, what the guard CANNOT catch: boxes that were rescaled to match the page
they are mislabelled for (that is the real `boxes_cells_anon01.json` case), where the crop-quality
gate is what fires instead.
"""
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.abspath(os.path.join(HERE, "..", ".."))
CODE = os.path.abspath(os.path.join(ENGINE, "..", "code"))
sys.path.insert(0, ENGINE)
import crop_pages  # noqa: E402

PAGE01 = os.path.join(ENGINE, "pages", "Anonymous 01_1.jpg")
BOXES01 = os.path.join(ENGINE, "pages", "boxes_cells_anon01.json")
BOXES02 = os.path.join(ENGINE, "pages", "boxes_cells_anon02.json")
PAGE02 = os.path.abspath(os.path.join(
    ENGINE, "..", "data", "drive-download-20261001T164348Z-1-001",
    "Anonymous 02", "Anonymous 02_1.jpg"))

fails = []
total = []


def check(cond, label):
    total.append(label)
    print(("  PASS  " if cond else "  FAIL  ") + label)
    if not cond:
        fails.append(label)


def load(path):
    doc = json.load(open(path, encoding="utf-8"))
    return doc.get("boxes", []), doc.get("meta") or {}


print("=== the helper ===")
boxes02, meta02 = load(BOXES02)
boxes01, meta01 = load(BOXES01)
check(os.path.isfile(PAGE02), "the real Anonymous 02 page is present")
if os.path.isfile(PAGE02):
    probs = crop_pages.page_fit_problems(boxes02, meta02, PAGE02)
    check(probs == [], "the genuine Anonymous 02 boxes fit their own page (%s)" % probs)
probs = crop_pages.page_fit_problems(boxes02, meta02, PAGE01)
check(probs and probs[0][0] == "PAGE_MISMATCH",
      "Anonymous 02 boxes against the Anonymous 01 page are PAGE_MISMATCH")
check(probs and "2344x3512" in probs[0][1] and "2668x3824" in probs[0][1],
      "the message names both sizes")
probs = crop_pages.page_fit_problems(boxes01, meta01, PAGE01)
check(probs == [], "the mislabelled anon01 file passes the size check - it was rescaled to fit, "
                   "so the crop-quality gate is what catches it (documented limit)")
outside = [dict(b) for b in boxes01]
outside[0]["x2"] = 99999
probs = crop_pages.page_fit_problems(outside, meta01, PAGE01)
check(probs and probs[0][0] == "BAD_BOXES" and "outside" in probs[0][1],
      "a box outside the image is BAD_BOXES")
probs = crop_pages.page_fit_problems(boxes01, {}, PAGE01)
check(probs == [], "a boxes file with no recorded page size is not refused on size")

print("=== the driver refuses before any engine work ===")
tmp = tempfile.mkdtemp(prefix="page_fit_")
try:
    boxes_dir = os.path.join(tmp, "boxes")
    os.makedirs(boxes_dir)
    # name Anonymous 02's boxes as if they were Anonymous 01's - the mistake a user actually makes
    shutil.copy2(BOXES02, os.path.join(boxes_dir, "Anonymous 01_1.json"))
    out = os.path.join(tmp, "out")
    p = subprocess.run([sys.executable, os.path.join(ENGINE, "crop_pages.py"),
                        "--pages", PAGE01, "--boxes", boxes_dir, "--out", out, "--threads", "4"],
                       capture_output=True, text=True)
    log = os.path.join(out, "batch_log.csv")
    row = {}
    if os.path.isfile(log):
        with open(log, newline="", encoding="utf-8-sig") as fh:
            row = list(csv.DictReader(fh))[-1]
    check(row.get("status") == "PAGE_MISMATCH", "batch_log status is PAGE_MISMATCH (got %r)"
          % row.get("status"))
    check("produced for a 2344x3512 page" in (row.get("stderr_tail") or ""),
          "the log tail explains the provenance error")
    crops = os.path.join(out, "Anonymous 01_1", "crops")
    check(not os.path.isdir(crops) or not os.listdir(crops), "no crop was written")
    check(row.get("n_crops") in ("", "0"), "n_crops is empty/0 (got %r)" % row.get("n_crops"))

    print("=== the end-to-end pipeline does not grade it ===")
    res = os.path.join(tmp, "e2e")
    p = subprocess.run([sys.executable, os.path.join(CODE, "end_to_end_exam_pipeline.py"),
                        "--image", PAGE01, "--boxes", os.path.join(boxes_dir, "Anonymous 01_1.json"),
                        "--student_id", "PAGEMISMATCH", "--out_dir", res],
                       capture_output=True, text=True)
    check(p.returncode != 0, "end_to_end_exam_pipeline.py exits non-zero (rc=%d)" % p.returncode)
    check(not any(f.endswith(".result.json") for f in os.listdir(res))
          if os.path.isdir(res) else True,
          "no grading report was written")
    check("PAGE_MISMATCH" in (p.stdout + p.stderr),
          "the pipeline says why it stopped")

    print("=== no regression on the clean path ===")
    fixture = os.path.join(HERE, "_fixture_boxes", "Anonymous 01_1.json")
    out_ok = os.path.join(tmp, "out_ok")
    p = subprocess.run([sys.executable, os.path.join(ENGINE, "crop_pages.py"),
                        "--pages", PAGE01, "--boxes", fixture, "--out", out_ok, "--threads", "4"],
                       capture_output=True, text=True)
    row = {}
    with open(os.path.join(out_ok, "batch_log.csv"), newline="", encoding="utf-8-sig") as fh:
        row = list(csv.DictReader(fh))[-1]
    check(row.get("status") == "OK", "a correctly paired page still runs (status=%r)"
          % row.get("status"))
    check(row.get("identical") == "true" and row.get("n_crops") == "48",
          "48 crops, identical=true (%s crops, identical=%s)"
          % (row.get("n_crops"), row.get("identical")))
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("")
print("%d checks, %d failed" % (len(total), len(fails)))
if fails:
    print("FAILURES:")
    for f in fails:
        print("  - " + f)
sys.exit(1 if fails else 0)
