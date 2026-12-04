# -*- coding: utf-8 -*-
"""Audit: are the two Kaggle notebooks and the package still current, and is the dataset untouched?

    python verify_notebooks_current.py

The notebooks are the only interface for the two open plan items (the Kaggle locator run and the
Kaggle OCR run), so a stale instruction in them costs a GPU session. This checks:

  * the notebooks say what the current code does (and no longer say what it stopped doing);
  * the OCR notebook's embedded reader sources still match FYP\\code byte for byte;
  * `qwen_locator_pkg.zip` still matches the `qwen_locator/*.py` sources (plan step 2.3 - if this
    fails, the package must be re-uploaded as a new dataset version);
  * the protected reference crops are byte-unchanged (verification item 5);
  * nothing under the dataset directories was written today.
"""
import hashlib
import json
import os
import re
import sys
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.abspath(os.path.join(HERE, "..", ".."))
FYP = os.path.dirname(ENGINE)
CLOUD = os.path.join(ENGINE, "cloud")
CODE = os.path.join(FYP, "code")

fails = []
total = []


def check(cond, label):
    total.append(label)
    print(("  PASS  " if cond else "  FAIL  ") + label)
    if not cond:
        fails.append(label)


def notebook_text(name):
    nb = json.load(open(os.path.join(CLOUD, name), encoding="utf-8"))
    parts = []
    for c in nb["cells"]:
        src = c.get("source")
        parts.append("".join(src) if isinstance(src, list) else (src or ""))
    return "\n".join(parts), len(nb["cells"])


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


print("=== locator notebook ===")
loc, loc_cells = notebook_text("qwen_locator_kaggle.ipynb")
check(loc_cells == 22, "22 cells (got %d)" % loc_cells)
for needle in ("MAX_SIDE   = 2344", "stage_bundle.py", "pack_crops.py", "PAGE_MISMATCH",
               "--resume", "--ids-include-page", "subprocess.run", "PAGES_DIR",
               "boxes.json for %s", "PREFLIGHT OK", "PREFLIGHT FAILED", "image_grid_thw",
               "patch_size",
               # the question-heading box that scheme_index.map_answer_boxes needs
               "printed question heading line itself", "_has_marker",
               "pages with a Q-heading box", "map_answer_boxes"):
    check(needle in loc, "mentions %r" % needle)
for stale in ("MAX_SIDE   = 1568", "copy each `<stem>/boxes.json`", "os.system(",
              "MAX_PAGES  = 6"):
    check(stale not in loc, "no longer says %r" % stale)

# The review cell used to read `done[0]` while nothing in the notebook ever defined `done`: a
# NameError AFTER the GPU session had been paid for. Guard the shape, not just the wording.
_nb = json.load(open(os.path.join(CLOUD, "qwen_locator_kaggle.ipynb"), encoding="utf-8"))
for _i, _c in enumerate(_nb["cells"]):
    if _c["cell_type"] != "code":
        continue
    _src = "".join(_c["source"])
    if "done[" in _src:
        check("done = " in _src, "cell %d defines `done` before using it" % _i)

print("=== OCR notebook ===")
ocr, ocr_cells = notebook_text("qwen_ocr_kaggle.ipynb")
check(ocr_cells == 21, "21 cells (got %d)" % ocr_cells)
for needle in ("pack_crops.py", "subprocess.run", "Qwen/Qwen2-VL-2B-Instruct", "--resume",
               "boxes_cells_anon01.json", "lora_adapter", "--transcriptions"):
    check(needle in ocr, "mentions %r" % needle)
for stale in ("os.system(", "--boxes ..\\locator_engine\\pages\\boxes_cells_anon02.json"):
    check(stale not in ocr, "no longer says %r" % stale)

print("=== embedded reader sources still match FYP\\code ===")
digests = set(re.findall(r"want = '([0-9a-f]{64})'", ocr))
on_disk = set()
for f in ("inference_adapter.py", "transcribe_crops.py"):
    p = os.path.join(CODE, f)
    check(os.path.isfile(p), "%s exists" % f)
    if os.path.isfile(p):
        on_disk.add(sha(p))
check(digests == on_disk and len(digests) == 2,
      "the notebook's two sha256 asserts equal the current files (%d digests)" % len(digests))

print("=== qwen_locator_pkg.zip matches the sources (plan step 2.3) ===")
pkg = os.path.join(CLOUD, "qwen_locator_pkg.zip")
check(os.path.isfile(pkg), "the package zip exists")
if os.path.isfile(pkg):
    with zipfile.ZipFile(pkg) as zf:
        members = [n for n in zf.namelist() if n.endswith(".py")]
        drift = []
        for n in members:
            src = os.path.join(CLOUD, n.replace("/", os.sep))
            if not os.path.isfile(src):
                drift.append("%s: not on disk" % n)
                continue
            if zf.read(n) != open(src, "rb").read():
                drift.append("%s: differs from the source" % n)
        check(not drift, "every .py member is byte-identical to cloud/ (%s)" % (drift or "ok"))
        check(any(n.endswith("selftest.py") for n in members), "selftest.py travels with it")
        check(sum(1 for n in members if "/backends.py" in n or n.endswith("backends.py")) == 1,
              "exactly one backends.py")

print("=== protected reference crops (verification item 5) ===")
expect = {"answer_qq1.png": "12c06cde3828c211",
          "question_qclo_01.png": "c17ce28d5690337b",
          "question_qq1.png": "7284083b1a02a1bc"}
for name, prefix in expect.items():
    p = os.path.join(ENGINE, "crops_anon01_1", name)
    if not os.path.isfile(p):
        check(False, "%s is present" % name)
        continue
    got = sha(p)[:16]
    check(got == prefix, "%s unchanged (%s)" % (name, got))

print("=== dataset directories untouched today ===")
start_of_today = time.mktime(time.localtime()[:3] + (0, 0, 0, 0, 0, -1))
for rel in (os.path.join("data", "Mid-2 Full-Row Crops"), os.path.join("data", "marking")):
    root = os.path.join(FYP, rel)
    if not os.path.isdir(root):
        check(False, "%s exists" % rel)
        continue
    newest, newest_name = 0.0, ""
    for r, _d, files in os.walk(root):
        for f in files:
            p = os.path.join(r, f)
            try:
                m = os.path.getmtime(p)
            except OSError:
                continue
            if m > newest:
                newest, newest_name = m, f
    check(newest < start_of_today,
          "%s: newest file is %s (%s), not written today"
          % (rel, time.strftime("%Y-%m-%d %H:%M", time.localtime(newest)), newest_name))
check(not os.path.isfile(os.path.join(FYP, "metadata.csv")),
      "no metadata.csv was created at the FYP root")

print("")
print("%d checks, %d failed" % (len(total), len(fails)))
if fails:
    print("FAILURES:")
    for f in fails:
        print("  - " + f)
sys.exit(1 if fails else 0)
