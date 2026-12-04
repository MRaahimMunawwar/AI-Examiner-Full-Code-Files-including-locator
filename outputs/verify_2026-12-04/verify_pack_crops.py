# -*- coding: utf-8 -*-
"""Checks for pack_crops.py against real crop_pages.py output from 2026-12-04.

    python verify_pack_crops.py

Fixtures are real runs already on disk: an OK page, a FLAGGED page and a NO_RULES page. The
strongest check extracts a packed zip and asks the actual Kaggle worker
(FYP\\code\\transcribe_crops.py) to find its pages and resolve every crop path, which is what
would otherwise only fail after the GPU session started.
"""
import csv
import io
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.abspath(os.path.join(HERE, "..", ".."))
CODE = os.path.abspath(os.path.join(ENGINE, "..", "code"))
sys.path.insert(0, ENGINE)
sys.path.insert(0, CODE)
import transcribe_crops  # noqa: E402  (no torch at import time - argparse/csv/os only)

OK_RUN = os.path.join(HERE, "_gate_fixture")
FLAGGED_RUN = os.path.join(HERE, "_gate_anon02")
NORULES_RUN = os.path.join(HERE, "_norules", "out")

fails = []
total = []


def check(cond, label):
    total.append(label)
    print(("  PASS  " if cond else "  FAIL  ") + label)
    if not cond:
        fails.append(label)


def run(*argv):
    p = subprocess.run([sys.executable, os.path.join(ENGINE, "pack_crops.py")] + list(argv),
                       capture_output=True, text=True)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


tmp = tempfile.mkdtemp(prefix="pack_crops_")
try:
    print("=== scenario A: an OK page packs, and the Kaggle worker can read the zip ===")
    out_zip = os.path.join(tmp, "ok.zip")
    rc, text = run("--run", OK_RUN, "--out", out_zip)
    check(rc == 0, "exit 0 on an OK run")
    check(os.path.isfile(out_zip), "the zip was written")
    with zipfile.ZipFile(out_zip) as zf:
        names = zf.namelist()
    check("Anonymous 01_1/crops.csv" in names, "crops.csv is at <stem>/crops.csv")
    check("_pack_manifest.csv" in names, "a manifest travels with the crops")
    check(all("\\" not in n for n in names), "every member uses forward slashes (Kaggle is Linux)")
    extracted = os.path.join(tmp, "extracted")
    with zipfile.ZipFile(out_zip) as zf:
        zf.extractall(extracted)
    pages = transcribe_crops.find_pages(extracted)
    check(pages == [os.path.join(extracted, "Anonymous 01_1")],
          "transcribe_crops.find_pages finds exactly the packed page")
    rows = transcribe_crops.read_rows(os.path.join(pages[0], "crops.csv"))
    check(len(rows) == 48, "all 48 crop rows survived (%d)" % len(rows))
    unresolved = [r["id"] for r in rows
                  if not os.path.isfile(transcribe_crops.resolve_crop(pages[0], r.get("crop", "")))]
    check(not unresolved, "transcribe_crops.resolve_crop resolves every crop (%d unresolved)"
          % len(unresolved))
    n_answer = sum(1 for r in rows if str(r.get("kind", "")).lower() == "answer")
    check(n_answer == 24, "the 24 answer crops are the ones the reader will see (%d)" % n_answer)
    with zipfile.ZipFile(out_zip) as zf:
        man = list(csv.DictReader(io.StringIO(zf.read("_pack_manifest.csv").decode("utf-8"))))
    check(man and man[0]["status"] == "OK" and man[0]["identical"] == "true",
          "the manifest records status=OK and identical=true")

    print("=== scenario B: a FLAGGED page is refused and nothing is written ===")
    bad_zip = os.path.join(tmp, "flagged.zip")
    rc, text = run("--run", FLAGGED_RUN, "--out", bad_zip)
    check(rc == 1 and "FLAGGED" in text, "refuses a FLAGGED page with the flags quoted")
    check(not os.path.exists(bad_zip), "no zip is written when a page is refused")

    print("=== scenario C: --allow-flagged packs it and records the contamination ===")
    rc, text = run("--run", FLAGGED_RUN, "--out", bad_zip, "--allow-flagged")
    check(rc == 0, "--allow-flagged packs the page")
    with zipfile.ZipFile(bad_zip) as zf:
        man = list(csv.DictReader(io.StringIO(zf.read("_pack_manifest.csv").decode("utf-8"))))
    check(man and man[0]["status"] == "FLAGGED" and "row boundary" in man[0]["flags"],
          "the manifest carries status=FLAGGED and the flag text")

    print("=== scenario D: a NO_RULES page packs (unsnapped boxes, crops still measured) ===")
    rc, text = run("--run", NORULES_RUN, "--out", os.path.join(tmp, "norules.zip"))
    check(rc == 0, "a NO_RULES page is packable")

    print("=== scenario E: --stems selects, and an unknown stem is refused ===")
    rc, text = run("--run", OK_RUN, "--out", os.path.join(tmp, "sel.zip"), "--stems", "Anonymous 01_1")
    check(rc == 0, "a known stem packs")
    rc, text = run("--run", OK_RUN, "--out", os.path.join(tmp, "sel2.zip"), "--stems", "NoSuchPage")
    check(rc != 0 and "no batch_log row for: NoSuchPage" in text, "an unknown stem is refused")

    print("=== scenario F: identical=false is refused ===")
    broken = os.path.join(tmp, "run_notidentical")
    shutil.copytree(OK_RUN, broken)
    log = os.path.join(broken, "batch_log.csv")
    with open(log, newline="", encoding="utf-8-sig") as fh:
        rows_l = list(csv.DictReader(fh))
        fields = rows_l[0].keys()
    rows_l[0]["identical"] = "false"
    with open(log, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fields))
        w.writeheader()
        w.writerows(rows_l)
    rc, text = run("--run", broken, "--out", os.path.join(tmp, "ni.zip"))
    check(rc == 1 and "identical='false'" in text, "refuses a page the engine did not prove")
    check(not os.path.exists(os.path.join(tmp, "ni.zip")), "no zip written for that page")

    print("=== scenario G: a crop file named in crops.csv but missing on disk is refused ===")
    broken2 = os.path.join(tmp, "run_missingcrop")
    shutil.copytree(OK_RUN, broken2)
    victim = os.path.join(broken2, "Anonymous 01_1", "crops", "fixture_r01c2.png")
    os.remove(victim)
    rc, text = run("--run", broken2, "--out", os.path.join(tmp, "mc.zip"))
    check(rc == 1 and "do not exist" in text, "refuses a run with a missing crop file")
    check(not os.path.exists(os.path.join(tmp, "mc.zip")), "no zip written for that page")

    print("=== scenario H: a protected --out is refused ===")
    rc, text = run("--run", OK_RUN, "--out", os.path.join(tmp, "Mid-2 Full-Row Crops", "x.zip"))
    check(rc != 0 and "REFUSED" in text, "a protected output path is refused")

    print("=== scenario I: a directory that is not a crop_pages run is refused ===")
    rc, text = run("--run", os.path.join(tmp, "extracted"), "--out", os.path.join(tmp, "x.zip"))
    check(rc != 0 and "batch_log.csv" in text, "a run without batch_log.csv is refused")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("")
print("%d checks, %d failed" % (len(total), len(fails)))
if fails:
    print("FAILURES:")
    for f in fails:
        print("  - " + f)
sys.exit(1 if fails else 0)
