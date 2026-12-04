# -*- coding: utf-8 -*-
"""Checks for stage_bundle.py against the fake Kaggle tree left by the notebook dry run.

    python verify_stage_bundle.py

No GPU, no network, no dataset: it zips the dry run's qwen_out, stages it, and asserts the
behaviour crop_pages.py depends on (find_boxes resolves the staged layout, a bundle with no
boxes.json is refused, a stem with no page image stops the run, a protected --stage is refused,
and a zip-slip member is never extracted).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ENGINE)
import crop_pages  # noqa: E402

NB = os.path.join(HERE, "_nb_dryrun", "kaggle", "working")
OUT = os.path.join(NB, "qwen_out")
PAGES = os.path.join(NB, "pages")

fails = []
total = []


def check(cond, label):
    total.append(label)
    print(("  PASS  " if cond else "  FAIL  ") + label)
    if not cond:
        fails.append(label)


def run(*argv):
    p = subprocess.run([sys.executable, os.path.join(ENGINE, "stage_bundle.py")] + list(argv),
                       capture_output=True, text=True)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def zip_dir(src, dest):
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _d, files in os.walk(src):
            for f in files:
                p = os.path.join(root, f)
                zf.write(p, os.path.relpath(p, src))
    return dest


tmp = tempfile.mkdtemp(prefix="stage_bundle_")
try:
    print("=== scenario A: happy path ===")
    # A realistic bundle, not the dry run's `{}` placeholder: the real 54-box Anonymous 02 pass,
    # which is the file this staging step will actually carry once the Kaggle re-run lands.
    src = os.path.join(tmp, "src")
    os.makedirs(os.path.join(src, "Anonymous 02_1"))
    os.makedirs(os.path.join(src, "PageB"))
    real = os.path.join(ENGINE, "pages", "boxes_cells_anon02.json")
    if os.path.isfile(real):
        shutil.copy2(real, os.path.join(src, "Anonymous 02_1", "boxes.json"))
    else:
        with open(os.path.join(src, "Anonymous 02_1", "boxes.json"), "w", encoding="utf-8") as fh:
            json.dump({"boxes": [{"id": "answer_r1c2", "x1": 10, "y1": 10, "x2": 90, "y2": 60}]}, fh)
    with open(os.path.join(src, "Anonymous 02_1", "report.txt"), "w", encoding="utf-8") as fh:
        fh.write("stub report\n")
    shutil.copy2(os.path.join(OUT, "PageB", "error.txt"), os.path.join(src, "PageB", "error.txt"))
    bundle = zip_dir(src, os.path.join(tmp, "qwen_out_bundle.zip"))
    stage = os.path.join(tmp, "boxes")
    rc, out = run("--bundle", bundle, "--stage", stage, "--pages", PAGES)
    print("    | " + "\n    | ".join(out.strip().splitlines()))
    check(rc == 0, "exit 0 on a good bundle")
    check(os.path.isfile(os.path.join(stage, "Anonymous 02_1", "boxes.json")),
          "boxes.json staged under <stage>/<stem>/boxes.json")
    check(not os.path.isdir(os.path.join(stage, "PageB")),
          "a stem with error.txt and no boxes.json is not staged")
    resolved = crop_pages.find_boxes(stage, "Anonymous 02_1")
    check(resolved == os.path.join(stage, "Anonymous 02_1", "boxes.json"),
          "crop_pages.find_boxes resolves the staged layout")
    n = len(json.load(open(resolved, encoding="utf-8")).get("boxes", []))
    check(n > 0, "the staged boxes.json carries boxes (%d)" % n)
    check("crop_pages.py" in out and "qc_sheet.py" in out, "it prints the exact next commands")
    check("report.txt" in os.listdir(os.path.join(stage, "Anonymous 02_1")),
          "the audit files next to boxes.json are staged too")

    print("=== scenario B: re-run without --force leaves the staged copy alone ===")
    before = os.path.getmtime(resolved)
    rc, out = run("--bundle", bundle, "--stage", stage, "--pages", PAGES)
    check(rc == 0 and "left untouched" in out, "second run is a no-op and says so")
    check(os.path.getmtime(resolved) == before, "the staged boxes.json was not rewritten")

    print("=== scenario C: --force replaces it ===")
    rc, out = run("--bundle", bundle, "--stage", stage, "--pages", PAGES, "--force")
    check(rc == 0 and "replaced: Anonymous 02_1" in out, "--force replaces the staged stem")

    print("=== scenario D: a bundle with no boxes.json is refused ===")
    empty = os.path.join(tmp, "empty_src")
    os.makedirs(os.path.join(empty, "PageB"))
    shutil.copy2(os.path.join(OUT, "PageB", "error.txt"), os.path.join(empty, "PageB", "error.txt"))
    rc, out = run("--bundle", zip_dir(empty, os.path.join(tmp, "empty.zip")),
                  "--stage", os.path.join(tmp, "boxes_empty"), "--pages", PAGES)
    check(rc != 0 and "no <stem>/boxes.json" in out, "refuses a bundle that carries no boxes.json")

    print("=== scenario E: boxes with no matching page image stop the run ===")
    rc, out = run("--bundle", bundle, "--stage", os.path.join(tmp, "boxes_nopage"),
                  "--pages", os.path.join(tmp, "no_such_pages"))
    check(rc == 1 and "REFUSED" in out and "Anonymous 02_1" in out,
          "refuses to stage boxes whose page image is absent")

    print("=== scenario F: a protected --stage is refused ===")
    rc, out = run("--bundle", bundle,
                  "--stage", os.path.join(tmp, "Mid-2 Full-Row Crops", "boxes"), "--pages", PAGES)
    check(rc != 0 and "REFUSED" in out, "protected dataset directory is refused")

    print("=== scenario G: a zip-slip member is never extracted ===")
    slip = os.path.join(tmp, "slip.zip")
    with zipfile.ZipFile(slip, "w") as zf:
        zf.writestr("Anonymous 02_1/boxes.json", json.dumps({"boxes": [{"id": "a", "x1": 1, "y1": 1,
                                                                        "x2": 5, "y2": 5}]}))
        zf.writestr("../escaped.txt", "should never be written")
    rc, out = run("--bundle", slip, "--stage", os.path.join(tmp, "boxes_slip"), "--pages", PAGES)
    check(rc == 0, "the bundle itself still stages")
    check(not os.path.exists(os.path.join(tmp, "escaped.txt"))
          and not os.path.exists(os.path.join(ENGINE, "escaped.txt")),
          "the ../escaped.txt member was not written anywhere")

    print("=== scenario H: a boxes.json with no boxes is refused ===")
    empty_src = os.path.join(tmp, "empty_boxes_src")
    os.makedirs(os.path.join(empty_src, "Anonymous 02_1"))
    with open(os.path.join(empty_src, "Anonymous 02_1", "boxes.json"), "w", encoding="utf-8") as fh:
        fh.write("{}")
    rc, out = run("--bundle", zip_dir(empty_src, os.path.join(tmp, "empty_boxes.zip")),
                  "--stage", os.path.join(tmp, "boxes_zero"), "--pages", PAGES)
    check(rc == 1 and "NO boxes" in out, "refuses a staged page whose boxes.json carries no boxes")
    check(os.path.isfile(os.path.join(tmp, "boxes_zero", "Anonymous 02_1", "boxes.json")),
          "the file is still staged, so the failure can be inspected")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("")
print("%d checks, %d failed" % (len(total), len(fails)))
if fails:
    print("FAILURES:")
    for f in fails:
        print("  - " + f)
sys.exit(1 if fails else 0)
