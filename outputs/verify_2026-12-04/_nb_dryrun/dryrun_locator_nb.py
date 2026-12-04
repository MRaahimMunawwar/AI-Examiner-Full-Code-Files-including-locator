# -*- coding: utf-8 -*-
"""Dry-run the non-GPU cells of qwen_locator_kaggle.ipynb against a fake /kaggle tree.

Nothing here loads a model and nothing touches the network. It proves that everything the notebook
does BEFORE the GPU call actually works - package discovery (including the stale-copy patch path),
settings, page discovery + staging, cross-session bundle restore, the selftest smoke test - and that
the post-run check cannot let a half-finished bundle through.

Run from FYP/locator_engine/cloud:
    python ../outputs/verify_2026-12-04/_nb_dryrun/dryrun_locator_nb.py
"""
import io
import json
import os
import shutil
import sys
import types
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
CLOUD = os.path.abspath(os.path.join(HERE, "..", "..", "..", "cloud"))
NB = os.path.join(CLOUD, "qwen_locator_kaggle.ipynb")
PKG_ZIP = os.path.join(CLOUD, "qwen_locator_pkg.zip")
PAGE_SRC = os.path.abspath(os.path.join(
    CLOUD, "..", "..", "data", "drive-download-20261001T164348Z-1-001",
    "Anonymous 02", "Anonymous 02_1.jpg"))

ROOT = HERE
IN = os.path.join(ROOT, "kaggle", "input").replace("\\", "/")
WORK = os.path.join(ROOT, "kaggle", "working").replace("\\", "/")

FIXED = "kw = processor.apply_chat_template("
OLD = 'kw["inputs"] = processor.apply_chat_template('

results = []


def note(ok, what):
    results.append((ok, what))
    print(("  PASS  " if ok else "  FAIL  ") + what)


def fresh_tree(pages=("Anonymous 02_1.jpg",)):
    shutil.rmtree(os.path.join(ROOT, "kaggle"), ignore_errors=True)
    os.makedirs(os.path.join(IN, "pages-ds"))
    os.makedirs(WORK)
    for name in pages:
        shutil.copy2(PAGE_SRC, os.path.join(IN, "pages-ds", name))


def unpack_pkg(dest):
    os.makedirs(dest, exist_ok=True)
    with zipfile.ZipFile(PKG_ZIP) as zf:
        zf.extractall(dest)
    return dest


def make_stale(dest):
    """A copy of the package carrying the OLD backends.py marker."""
    unpack_pkg(dest)
    p = os.path.join(dest, "qwen_locator", "backends.py")
    s = open(p, encoding="utf-8").read()
    if FIXED not in s:
        raise SystemExit("the shipped package does not carry the FIXED marker")
    open(p, "w", encoding="utf-8").write(s.replace(FIXED, OLD))
    return dest


def cells():
    nb = json.load(open(NB, encoding="utf-8"))
    return {i: "".join(c["source"]) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"}


def run_cell(src, ns, idx, show=8):
    code = src.replace("/kaggle/input", IN).replace("/kaggle/working", WORK)
    buf = io.StringIO()
    real = sys.stdout
    sys.stdout = buf
    try:
        exec(compile(code, "<cell %d>" % idx, "exec"), ns)
        err = None
    except SystemExit as e:
        err = "SystemExit: %s" % e
    except Exception as e:  # noqa: BLE001 - the point is to report whatever a cell raises
        err = "%s: %s" % (type(e).__name__, e)
    finally:
        sys.stdout = real
    out = buf.getvalue()
    if out.strip():
        print("    | " + "\n    | ".join(out.strip().splitlines()[-show:]))
    return err, out


C = cells()

print("=== scenario A: FIXED package + a stale OLD copy both attached ===")
fresh_tree()
unpack_pkg(os.path.join(IN, "qwen-locator-pkg"))
make_stale(os.path.join(IN, "stale-pkg"))
ns = {}
err, out = run_cell(C[2], ns, 2)
note(err is None, "cell 2 (attach package) ran: %s" % (err or "ok"))
note("FIXED" in out and "OLD" in out, "cell 2 classified both copies (FIXED and OLD)")
note(ns.get("mode") == "use", "cell 2 preferred the FIXED copy (mode=%r)" % ns.get("mode"))
note("qwen-locator-pkg" in str(ns.get("CLOUD")), "CLOUD points at the fixed package")

print("=== scenario A continued: settings, pages, restore, selftest ===")
err, _ = run_cell(C[6], ns, 6)
note(err is None, "cell 6 (settings) ran: %s" % (err or "ok"))

prev = os.path.join(IN, "prev-session", "qwen_out_bundle.zip")
os.makedirs(os.path.dirname(prev), exist_ok=True)
with zipfile.ZipFile(prev, "w") as zf:
    zf.writestr("Anonymous 02_1/boxes.json", json.dumps({"boxes": [], "meta": {}}))
    zf.writestr("Anonymous 02_1/overlay.png", "not-a-real-png")

err, out = run_cell(C[8], ns, 8)
note(err is None, "cell 8 (find + stage pages) ran: %s" % (err or "ok"))
note(str(ns.get("PAGES_DIR", "")).endswith("pages-ds"), "cell 8 auto-picked the pages dataset")
staged = os.path.join(WORK, "pages")
note(os.path.isdir(staged) and len(os.listdir(staged)) == 1, "cell 8 staged 1 page")

err, out = run_cell(C[10], ns, 10)
note(err is None, "cell 10 (restore previous bundle) ran: %s" % (err or "ok"))
note(os.path.isfile(os.path.join(WORK, "qwen_out", "Anonymous 02_1", "boxes.json")),
     "cell 10 restored the previous session's boxes.json")

err, out = run_cell(C[12], ns, 12, show=3)
note(err is None, "cell 12 (selftest smoke test) ran: %s" % (err or "ok"))
note("selftest exit code: 0" in out, "selftest reported exit code 0")

print("=== scenario B: only a stale OLD package attached -> patch path ===")
fresh_tree()
make_stale(os.path.join(IN, "stale-pkg"))
ns2 = {}
err, out = run_cell(C[2], ns2, 2)
note(err is None, "cell 2 ran with only the OLD copy: %s" % (err or "ok"))
note(ns2.get("mode") == "patch", "cell 2 chose the patch path (mode=%r)" % ns2.get("mode"))
patched = os.path.join(WORK, "pkg", "qwen_locator", "backends.py")
note(os.path.isfile(patched) and FIXED in open(patched, encoding="utf-8").read(),
     "the patched copy under /kaggle/working carries the FIXED marker")

print("=== scenario C: no package attached -> loud refusal ===")
fresh_tree()
ns3 = {}
err, out = run_cell(C[2], ns3, 2)
note(err is not None and "attach the qwen-locator-pkg dataset first" in str(err),
     "cell 2 refuses with an actionable message (%s)" % err)

print("=== scenario D: the propose cell, with the model call stubbed out ===")
fresh_tree(pages=("Anonymous 02_1.jpg", "PageB.jpg"))
unpack_pkg(os.path.join(IN, "qwen-locator-pkg"))
ns4 = {}
run_cell(C[2], ns4, 2)
run_cell(C[6], ns4, 6)
run_cell(C[8], ns4, 8)
run_cell(C[10], ns4, 10)
out_dir = os.path.join(WORK, "qwen_out")
os.makedirs(os.path.join(out_dir, "Anonymous 02_1"), exist_ok=True)
open(os.path.join(out_dir, "Anonymous 02_1", "boxes.json"), "w").write("{}")

argv_box = {}


def _write_boxes(stem, doc):
    d = os.path.join(out_dir, stem)
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "boxes.json"), "w", encoding="utf-8").write(json.dumps(doc))


# A page the mapping step accepts (a question-heading box with q="Q1") and one it refuses.
# NB: ids must not themselves look like a question number - scheme_index.question_markers tests
# q, then label, then id against ^Q\s*0*(\d+)$, so an id of "q1" would be read as a marker.
MARKED = {"boxes": [{"id": "question_heading", "kind": "question", "q": "Q1", "label": "r0c1"},
                    {"id": "answer_r1c2", "kind": "answer", "label": "r1c2"}]}
MARKLESS = {"boxes": [{"id": "question_r1c1", "kind": "question", "label": "r1c1"},
                      {"id": "answer_r1c2", "kind": "answer", "label": "r1c2"}]}


def stub_success(argv):
    argv_box["argv"] = argv
    for stem in ("Anonymous 02_1", "PageB"):
        _write_boxes(stem, MARKED)
    return 0


real_sub = sys.modules["subprocess"]
stub = types.ModuleType("subprocess")
stub.run = lambda argv, *a, **kw: types.SimpleNamespace(returncode=stub_success(list(argv)))
sys.modules["subprocess"] = stub
err, out = run_cell(C[16], ns4, 16, show=6)
sys.modules["subprocess"] = real_sub
note(err is None, "cell 16 passes when every staged page gets a boxes.json: %s" % (err or "ok"))
argv = argv_box.get("argv", [])
for flag in ("--resume", "--ids-include-page", "--zip", "--passes", "--kinds", "--max-side",
             "--notes", "--backend"):
    note(flag in argv, "argv carries %s" % flag)
note("1568" in argv or "2344" in argv, "argv carries a --max-side value (%s)"
     % (argv[argv.index("--max-side") + 1] if "--max-side" in argv else "?"))

# the hole the old check had: one page already restored, the other silently failed
shutil.rmtree(os.path.join(out_dir, "PageB"), ignore_errors=True)
os.makedirs(os.path.join(out_dir, "PageB"), exist_ok=True)
open(os.path.join(out_dir, "PageB", "error.txt"), "w").write("CUDA out of memory")


def stub_silent_failure(argv):
    return 0  # the CLI returns 0 even though PageB wrote error.txt


stub2 = types.ModuleType("subprocess")
stub2.run = lambda argv, *a, **kw: types.SimpleNamespace(returncode=stub_silent_failure(list(argv)))
sys.modules["subprocess"] = stub2
err, out = run_cell(C[16], ns4, 16, show=6)
sys.modules["subprocess"] = real_sub
note(err is not None and "PageB" in str(err),
     "cell 16 ABORTS when one staged page silently wrote error.txt (%s)" % err)

print("=== scenario E: the resolution preflight, against a stubbed processor ===")
# MAX_SIDE only resizes the JPEG; the processor applies its own pixel cap. A cap below the
# requested size would silently undo the resolution increase, so the preflight measures what the
# model actually gets and stops the run when it can prove a downsample. Both branches are driven
# here by a fake processor whose image_grid_thw the harness controls.
note("PREFLIGHT OK" in C[14] and "PREFLIGHT FAILED" in C[14] and "image_grid_thw" in C[14],
     "cell 14 (preflight) measures the effective resolution from image_grid_thw")


class Qwen3VLProcessor:
    def __init__(self, scale=1.0, patch=16, grid=True):
        self.scale, self.grid = scale, grid
        self.image_processor = types.SimpleNamespace(
            patch_size=patch, min_pixels=3136, max_pixels=12845056,
            size={"shortest_edge": 3136, "longest_edge": 12845056})

    def apply_chat_template(self, msgs, **kw):
        if not self.grid:
            return {"input_ids": None}
        w, h = msgs[0]["content"][0]["image"].size
        p = self.image_processor.patch_size
        return {"input_ids": None,
                "image_grid_thw": [[1, max(1, int(h * self.scale) // p),
                                    max(1, int(w * self.scale) // p)]]}


def run_preflight(proc):
    mod = types.ModuleType("transformers")
    mod.AutoProcessor = types.SimpleNamespace(from_pretrained=lambda *a, **k: proc)
    sys.modules["transformers"] = mod
    ns_p = {"os": os, "STAGE": os.path.join(WORK, "pages"),
            "MODEL": "Qwen/Qwen3-VL-4B-Instruct", "MAX_SIDE": 2344}
    err, out = run_cell(C[14], ns_p, 14, show=6)
    sys.modules.pop("transformers", None)
    return err, out


err, out = run_preflight(Qwen3VLProcessor(scale=1.0))
note(err is None and "PREFLIGHT OK" in out,
     "preflight passes when the processor keeps the requested resolution (%s)" % (err or "ok"))
note("2344" in out and "image_grid_thw" in out, "preflight prints the requested size and the grid")

err, out = run_preflight(Qwen3VLProcessor(scale=0.5))
note(err is not None and "PREFLIGHT FAILED" in str(err),
     "preflight STOPS the run when the processor halves the page (%s)" % err)

err, out = run_preflight(Qwen3VLProcessor(grid=False))
note(err is None and "could not measure" in out,
     "preflight continues when it cannot measure (%s)" % (err or "ok"))

err, out = run_preflight(None)
note(err is None and "PREFLIGHT skipped" in out,
     "preflight is non-fatal when the processor cannot be loaded (%s)" % (err or "ok"))

print("=== scenario E2: a mixed batch must be measured on its BIGGEST page ===")
# The processor cap binds on the largest image. Measuring only the first staged file would let a
# large page through unchecked, and this dataset really does mix 2668x3824 and 2344x3512 pages.
_big = os.path.join(WORK, "pages", "BigPage.jpg")
from PIL import Image as _PILImage  # noqa: E402 - scenario F imports it again; E2 needs it first
_PILImage.new("RGB", (3000, 4500), "white").save(_big)
try:
    err, out = run_preflight(Qwen3VLProcessor(scale=1.0))
    note(err is None and "PREFLIGHT OK" in out,
         "preflight still passes on the bigger page (%s)" % (err or "ok"))
    note("BigPage.jpg" in out and "3000x4500" in out,
         "preflight measured the largest staged page, not the first one")
    err, out = run_preflight(Qwen3VLProcessor(scale=0.5))
    note(err is not None and "PREFLIGHT FAILED" in str(err),
         "a downsample on the biggest page still stops the run (%s)" % err)
finally:
    if os.path.isfile(_big):
        os.remove(_big)

print("=== scenario F: the 1:1 review cell ===")
# This cell used to read `done[0]`, and nothing in the notebook ever defined `done`: it died with
# a NameError AFTER the GPU session had been paid for. It now derives the list itself.
ip = types.ModuleType("IPython")
disp = types.ModuleType("IPython.display")
disp.display = lambda *a, **kw: None
ip.display = disp
sys.modules["IPython"] = ip
sys.modules["IPython.display"] = disp

from PIL import Image as _PILImage  # noqa: E402 - only this scenario needs it

for stem in ("Anonymous 02_1", "PageB"):
    d = os.path.join(out_dir, stem)
    os.makedirs(d, exist_ok=True)
    if os.path.isfile(os.path.join(d, "boxes.json")):
        _PILImage.new("RGB", (60, 80), "white").save(os.path.join(d, "overlay.png"))
        open(os.path.join(d, "report.txt"), "w", encoding="utf-8").write("stub report\n")

err, out = run_cell(C[18], {"os": os, "OUT": out_dir}, 18, show=6)
note(err is None, "cell 18 (review) runs: %s" % (err or "ok"))
note("pages with boxes.json" in out, "cell 18 lists the pages it can review")

empty = os.path.join(ROOT, "_empty_out")
shutil.rmtree(empty, ignore_errors=True)
os.makedirs(empty)
err, out = run_cell(C[18], {"os": os, "OUT": empty}, 18, show=3)
note(err is not None and "nothing to review" in str(err),
     "cell 18 refuses when no page has a boxes.json (%s)" % err)

print("=== scenario G: the post-run Q-heading check ===")
# scheme_index.map_answer_boxes refuses a page whose boxes carry no question-heading box. The
# propose cell has to say so NOW, while a locator re-run is still cheap - not after the OCR
# session has already been paid for.


def stub_marked(argv):
    for stem in ("Anonymous 02_1", "PageB"):
        _write_boxes(stem, MARKED)
    return 0


stub3 = types.ModuleType("subprocess")
stub3.run = lambda argv, *a, **kw: types.SimpleNamespace(returncode=stub_marked(list(argv)))
sys.modules["subprocess"] = stub3
err, out = run_cell(C[16], ns4, 16, show=12)
sys.modules["subprocess"] = real_sub
note(err is None, "cell 16 completes when every page carries a heading box: %s" % (err or "ok"))
note("pages with a Q-heading box: 2 of 2" in out, "cell 16 counts both heading boxes")
note("WARNING: no question-heading box" not in out,
     "cell 16 stays quiet when every page has a heading box")


def stub_markless(argv):
    for stem in ("Anonymous 02_1", "PageB"):
        _write_boxes(stem, MARKLESS)
    return 0


stub4 = types.ModuleType("subprocess")
stub4.run = lambda argv, *a, **kw: types.SimpleNamespace(returncode=stub_markless(list(argv)))
sys.modules["subprocess"] = stub4
err, out = run_cell(C[16], ns4, 16, show=12)
sys.modules["subprocess"] = real_sub
note(err is None, "cell 16 warns rather than aborting: %s" % (err or "ok"))
note("pages with a Q-heading box: 0 of 2" in out, "cell 16 counts zero heading boxes")
note('WARNING: no question-heading box (q/label like "Q1") in: Anonymous 02_1, PageB' in out,
     "cell 16 names every marker-less page")
note("map_answer_boxes" in out and "after the OCR session" in out,
     "cell 16 explains the consequence (mapping refuses; the OCR session would be wasted)")

bad = [w for ok, w in results if not ok]
print("\n%d checks, %d failed" % (len(results), len(bad)))
for w in bad:
    print("  FAILED: " + w)
sys.exit(1 if bad else 0)
