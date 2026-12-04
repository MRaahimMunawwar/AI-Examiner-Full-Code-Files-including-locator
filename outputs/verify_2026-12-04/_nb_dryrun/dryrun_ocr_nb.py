# -*- coding: utf-8 -*-
"""Dry-run the non-GPU cells of qwen_ocr_kaggle.ipynb against a fake /kaggle tree.

No model, no network. It proves the dataset attach logic, the adapter-base refusal, the embedded
source sha256 asserts, the preflight count, the fully-resumed no-op run, the QC display and the
bundle step - and then runs the REAL embedded transcribe_crops.py against a stub reader to prove the
CSV format, the resume/append path and the "a missing crop is an error, never a placeholder" rule.

Run from FYP/locator_engine/cloud:
    python ../outputs/verify_2026-12-04/_nb_dryrun/dryrun_ocr_nb.py
"""
import csv
import io
import json
import os
import shutil
import subprocess
import sys
import types
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
CLOUD = os.path.abspath(os.path.join(HERE, "..", "..", "..", "cloud"))
NB = os.path.join(CLOUD, "qwen_ocr_kaggle.ipynb")
PKG_ZIP = os.path.join(CLOUD, "qwen_locator_pkg.zip")

ROOT = HERE
IN = os.path.join(ROOT, "kaggle_ocr", "input").replace("\\", "/")
WORK = os.path.join(ROOT, "kaggle_ocr", "working").replace("\\", "/")

STEM = "Anon02_1"
ANSWER_IDS = ["answer_r1c2", "answer_r2c2"]
QUESTION_IDS = ["question_r1c1", "question_r2c1"]

results = []


def note(ok, what):
    results.append((ok, what))
    print(("  PASS  " if ok else "  FAIL  ") + what)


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


def make_png(path):
    from PIL import Image
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", (40, 20), (255, 255, 255)).save(path)


def build_crops_zip(dest, missing=()):
    """A crop bundle exactly as crop_pages.py writes it (Windows-style crop paths)."""
    stage = os.path.join(ROOT, "_stage_crops")
    shutil.rmtree(stage, ignore_errors=True)
    page = os.path.join(stage, STEM)
    os.makedirs(page)
    rows = []
    for bid in QUESTION_IDS + ANSWER_IDS:
        kind = "answer" if bid.startswith("answer") else "question"
        if bid not in missing:
            make_png(os.path.join(page, "crops", "%s.png" % bid))
        rows.append([bid, kind, "r1", 10, 20, 110, 120,
                     os.path.join("crops", "%s.png" % bid), "", "0.1200", ""])
    with open(os.path.join(page, "crops.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "kind", "q", "x1", "y1", "x2", "y2", "crop", "snapped", "ink", "flags"])
        w.writerows(rows)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with zipfile.ZipFile(dest, "w") as zf:
        for root, _d, files in os.walk(stage):
            for f in files:
                p = os.path.join(root, f)
                zf.write(p, os.path.relpath(p, stage))
    return dest


def build_adapter(dest, base="Qwen/Qwen2-VL-2B-Instruct"):
    os.makedirs(dest, exist_ok=True)
    json.dump({"base_model_name_or_path": base, "peft_type": "LORA"},
              open(os.path.join(dest, "adapter_config.json"), "w", encoding="utf-8"))
    open(os.path.join(dest, "adapter_model.safetensors"), "wb").write(b"stub-weights")
    return dest


def fresh(pages_zip=True, adapter_base="Qwen/Qwen2-VL-2B-Instruct"):
    shutil.rmtree(os.path.join(ROOT, "kaggle_ocr"), ignore_errors=True)
    os.makedirs(IN)
    os.makedirs(WORK)
    if pages_zip:
        build_crops_zip(os.path.join(IN, "crops-ds", "crop_bundle.zip"))
    os.makedirs(os.path.join(IN, "code-pkg"))
    shutil.copy2(PKG_ZIP, os.path.join(IN, "code-pkg", "qwen_locator_pkg.zip"))
    build_adapter(os.path.join(IN, "lora-adapter"), adapter_base)


C = cells()

print("=== scenario A: crop bundle + adapter attached, everything already transcribed ===")
fresh()
ns = {}
err, out = run_cell(C[2], ns, 2)
note(err is None, "cell 2 (attach datasets) ran: %s" % (err or "ok"))
note(str(ns.get("CROPS", "")).endswith("crops"), "CROPS root resolved to the unpacked bundle")
note(not os.path.isdir(os.path.join(WORK, "crops", "qwen_locator")),
     "the decoy package zip was NOT unpacked (no crops.csv inside)")
note("lora-adapter" in str(ns.get("ADAPTER")), "adapter found (%s)" % ns.get("ADAPTER"))

err, out = run_cell(C[4], ns, 4)
note(err is None, "cell 4 (adapter base check) ran: %s" % (err or "ok"))
note(ns.get("BASE") == "Qwen/Qwen2-VL-2B-Instruct", "BASE is Qwen/Qwen2-VL-2B-Instruct")

err, _ = run_cell(C[8], ns, 8)
note(err is None, "cell 8 (settings) ran: %s" % (err or "ok"))

err, out = run_cell(C[10], ns, 10, show=2)
note(err is None, "cell 10 (embed inference_adapter.py) ran: %s" % (err or "ok"))
err, out = run_cell(C[11], ns, 11, show=2)
note(err is None, "cell 11 (embed transcribe_crops.py) ran: %s" % (err or "ok"))
code_dir = ns.get("CODE_DIR")
note(os.path.isfile(os.path.join(code_dir, "inference_adapter.py"))
     and os.path.isfile(os.path.join(code_dir, "transcribe_crops.py")),
     "both embedded sources were written to CODE_DIR")

err, out = run_cell(C[13], ns, 13)
note(err is None, "cell 13 (preflight count) ran: %s" % (err or "ok"))
note("2 box(es) of kind answer" in out, "preflight counted 2 answer boxes")

# seed the output CSV so every answer box is already done -> the real script must no-op
out_dir = ns["OUT"]
os.makedirs(out_dir, exist_ok=True)
seed = os.path.join(out_dir, "transcriptions_%s.csv" % STEM)
with open(seed, "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.writer(fh)
    w.writerow(["box_id", "kind", "q", "crop", "transcription"])
    for bid in ANSWER_IDS:
        w.writerow([bid, "answer", "r1", os.path.join("crops", "%s.png" % bid), "seeded"])

err, out = run_cell(C[15], ns, 15, show=6)
note(err is None, "cell 15 (transcribe, fully resumed) ran: %s" % (err or "ok"))
note("transcribe exit code: 0" in out, "cell 15 reported exit code 0")
# the child's stdout goes to the real fd, not to this harness's buffer, so re-run it captured
p0 = subprocess.run([sys.executable, os.path.join(code_dir, "transcribe_crops.py"),
                     "--crops-root", ns["CROPS"], "--out", out_dir, "--adapter", ns["ADAPTER"],
                     "--base", ns["BASE"], "--kinds", "answer", "--resume"],
                    capture_output=True, text=True)
note("nothing to do" in p0.stdout,
     "the real transcribe_crops.py no-ops when nothing is pending (%r)" % p0.stdout.strip()[-60:])
note(len(list(csv.DictReader(open(seed, newline="", encoding="utf-8-sig")))) == 2,
     "the seeded CSV was left untouched")

# cell 17 needs IPython; stub it
ipy = types.ModuleType("IPython")
disp = types.ModuleType("IPython.display")
disp.display = lambda *a, **kw: None
ipy.display = disp
sys.modules["IPython"] = ipy
sys.modules["IPython.display"] = disp
err, out = run_cell(C[17], ns, 17, show=6)
sys.modules.pop("IPython.display", None)
sys.modules.pop("IPython", None)
note(err is None, "cell 17 (QC display) ran: %s" % (err or "ok"))
note("2 transcription(s) across 1 page(s)" in out, "QC read 2 rows from 1 page")

err, out = run_cell(C[19], ns, 19)
note(err is None, "cell 19 (bundle) ran: %s" % (err or "ok"))
bundle = os.path.join(WORK, "ocr_bundle.zip")
note(os.path.isfile(bundle), "ocr_bundle.zip written")
with zipfile.ZipFile(bundle) as zf:
    names = zf.namelist()
note(any(n.endswith("transcriptions_%s.csv" % STEM) for n in names),
     "the bundle contains the transcription CSV (%s)" % names)

print("=== scenario B: the wrong adapter (Qwen3-VL base) is refused ===")
fresh(adapter_base="Qwen/Qwen3-VL-2B-Instruct")
nsb = {}
run_cell(C[2], nsb, 2)
err, out = run_cell(C[4], nsb, 4, show=3)
note(err is not None and "models/lora_adapter" in str(err),
     "cell 4 refuses the Qwen3-VL adapter (%s)" % err)

print("=== scenario C: no crop bundle attached ===")
fresh(pages_zip=False)
nsc = {}
err, out = run_cell(C[2], nsc, 2, show=3)
note(err is not None and "no crops.csv found" in str(err),
     "cell 2 refuses with an actionable message (%s)" % err)

print("=== scenario D: the real transcribe_crops.py against a stub reader ===")
fresh()
nsd = {}
run_cell(C[2], nsd, 2)
run_cell(C[4], nsd, 4)
run_cell(C[8], nsd, 8)
run_cell(C[10], nsd, 10, show=1)
run_cell(C[11], nsd, 11, show=1)
code_dir = nsd["CODE_DIR"]
# a stub reader in the same dir, so the real script's own logic runs without a GPU
open(os.path.join(code_dir, "inference_adapter.py"), "w", encoding="utf-8").write(
    "def load_model_and_processor(adapter_dir, base_model_id):\n"
    "    return ('stub-model', 'stub-processor', 'cpu')\n"
    "def transcribe_image(model, processor, device, image_path):\n"
    "    return 'STUB ' + image_path.replace('\\\\', '/').rsplit('/', 1)[-1]\n")
crops_root = nsd["CROPS"]
outd = os.path.join(WORK, "stub_out")
script = os.path.join(code_dir, "transcribe_crops.py")

p = subprocess.run([sys.executable, script, "--crops-root", crops_root, "--out", outd,
                    "--adapter", nsd["ADAPTER"], "--base", nsd["BASE"], "--kinds", "answer"],
                   capture_output=True, text=True)
note(p.returncode == 0, "fresh run wrote the CSV (rc=%d): %s" % (p.returncode, p.stdout[-200:]))
csv_path = os.path.join(outd, "transcriptions_%s.csv" % STEM)
rows = list(csv.DictReader(open(csv_path, newline="", encoding="utf-8-sig")))
note(len(rows) == 2, "2 answer rows written (got %d)" % len(rows))
note(all(r["transcription"].startswith("STUB ") for r in rows), "text came from the reader stub")
note(open(csv_path, "rb").read().count(b"\xef\xbb\xbf") == 1, "exactly one BOM in the created CSV")

# add a third answer box and resume: only the new row may appear, with no stray BOM
page_dir = os.path.join(crops_root, STEM)
make_png(os.path.join(page_dir, "crops", "answer_r3c2.png"))
with open(os.path.join(page_dir, "crops.csv"), "a", newline="", encoding="utf-8") as fh:
    csv.writer(fh).writerow(["answer_r3c2", "answer", "r3", 10, 20, 110, 120,
                             os.path.join("crops", "answer_r3c2.png"), "", "0.1200", ""])
p2 = subprocess.run([sys.executable, script, "--crops-root", crops_root, "--out", outd,
                     "--adapter", nsd["ADAPTER"], "--base", nsd["BASE"], "--kinds", "answer",
                     "--resume"], capture_output=True, text=True)
note(p2.returncode == 0, "resume run succeeded (rc=%d)" % p2.returncode)
raw = open(csv_path, "rb").read()
note(raw.count(b"\xef\xbb\xbf") == 1, "resume did not inject a second BOM")
rows2 = list(csv.DictReader(open(csv_path, newline="", encoding="utf-8-sig")))
note(len(rows2) == 3, "resume appended exactly the 1 new row (now %d)" % len(rows2))
note(all("\ufeff" not in r["box_id"] for r in rows2), "no U+FEFF leaked into any box_id")
note("1 pending" in p2.stdout or "1 box" in p2.stdout or "pending" in p2.stdout,
     "resume reported the pending count")

# a pending box whose crop file does not exist must be an error, never a placeholder
with open(os.path.join(page_dir, "crops.csv"), "a", newline="", encoding="utf-8") as fh:
    csv.writer(fh).writerow(["answer_r4c2", "answer", "r4", 10, 20, 110, 120,
                             os.path.join("crops", "answer_r4c2.png"), "", "0.1200", ""])
p3 = subprocess.run([sys.executable, script, "--crops-root", crops_root, "--out", outd,
                     "--adapter", nsd["ADAPTER"], "--base", nsd["BASE"], "--kinds", "answer",
                     "--resume"], capture_output=True, text=True)
note(p3.returncode != 0, "a missing crop fails the run (rc=%d)" % p3.returncode)
note("FileNotFoundError" in p3.stderr and "answer_r4c2" in p3.stderr,
     "the failure names the missing crop (%s)" % p3.stderr.strip().splitlines()[-1:])

bad = [w for ok, w in results if not ok]
print("\n%d checks, %d failed" % (len(results), len(bad)))
for w in bad:
    print("  FAILED: " + w)
sys.exit(1 if bad else 0)
