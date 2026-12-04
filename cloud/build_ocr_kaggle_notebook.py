"""Builds qwen_ocr_kaggle.ipynb: engine crops in, transcriptions_<stem>.csv out (Kaggle).

Run from the cloud/ directory:

    python build_ocr_kaggle_notebook.py

Two things travel to Kaggle:

  * the crops, as an attached dataset built from the laptop's crop_pages.py output (a zip of the
    `<out>` directory, so `<stem>/crops.csv` + `<stem>/crops/*.png` survive byte-for-byte);
  * the reader code, EMBEDDED in the notebook. `inference_adapter.py` and `transcribe_crops.py` are
    read from FYP\\code at build time and written out by a notebook cell, so the notebook always runs
    the exact files that end_to_end_exam_pipeline.py uses and no second code dataset has to be
    uploaded. The sha256 of each embedded file is asserted in the notebook; if you edit the laptop
    copy, rebuild.

The adapter itself (models\\lora_adapter, 117 MB, base Qwen/Qwen2-VL-2B-Instruct) must be attached
as a dataset - it is too big to embed and must not be mixed with FYP\\Adapter (Qwen3-VL-2B base).
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# FYP\code by default; override with FYP_CODE_DIR=... when this builder is run from a copy that
# does not sit next to the reader scripts.
CODE = os.environ.get("FYP_CODE_DIR") or os.path.abspath(os.path.join(HERE, "..", "..", "code"))
FILES = ["inference_adapter.py", "transcribe_crops.py"]
for _f in FILES:
    if not os.path.isfile(os.path.join(CODE, _f)):
        sys.exit("cannot find %s under %s - set FYP_CODE_DIR to the folder holding the reader scripts"
                 % (_f, CODE))
CHUNK = 170


def md(*lines):
    return {"cell_type": "markdown", "metadata": {},
            "source": [l + "\n" for l in lines[:-1]] + [lines[-1]]}


def code(*lines):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": [l + "\n" for l in lines[:-1]] + [lines[-1]]}


def chunks(text, size=CHUNK):
    """Split JSON text into raw-string-safe pieces.

    A piece may not end with a backslash (it would escape the closing quote of r'''...''') nor
    with a single quote (r'''...'''' closes the literal early), so back the boundary off until
    the last character is safe.
    """
    out = []
    i = 0
    n = len(text)
    while i < n:
        j = min(n, i + size)
        while j < n and text[j - 1] in ("'", "\\"):
            j -= 1
        out.append(text[i:j])
        i = j
    return out


def embed(name):
    """A cell that writes `name` verbatim into /kaggle/working/code and verifies its sha256."""
    src = open(os.path.join(CODE, name), encoding="utf-8").read()
    if "'''" in src:
        raise SystemExit("%s contains a triple-single-quote; embedding would break" % name)
    digest = hashlib.sha256(src.encode("utf-8")).hexdigest()
    payload = json.dumps(src, ensure_ascii=False)
    body = ["import hashlib, json, os",
            "CODE_DIR = os.path.join(WORK, 'code')",
            "os.makedirs(CODE_DIR, exist_ok=True)",
            "SRC = json.loads(''.join(["]
    body += ["    r'''%s'''," % c for c in chunks(payload)]
    body += ["    ]))",
             "want = '%s'" % digest,
             "got = hashlib.sha256(SRC.encode('utf-8')).hexdigest()",
             "assert got == want, 'embedded %s does not match the laptop copy - rebuild the notebook'" % name,
             "open(os.path.join(CODE_DIR, '%s'), 'w', encoding='utf-8').write(SRC)" % name,
             "print('wrote %s  sha256=%%s  %%d bytes' %% (got, len(SRC)))" % name]
    return code(*body)


cells = [
    md("# AI Examiner - crops in, transcriptions_<stem>.csv out (Kaggle)",
       "",
       "**Workflow.** Attach two datasets - the crop bundle produced on the laptop by `crop_pages.py`",
       "and `models\\lora_adapter` - then run the cells. Every page gets a",
       "`transcriptions_<stem>.csv` with `box_id,kind,q,crop,transcription` under",
       "`/kaggle/working/ocr_out`, and the last cell bundles them into one zip for the Output pane.",
       "",
       "**Which adapter.** `models\\lora_adapter` on base `Qwen/Qwen2-VL-2B-Instruct` (val exact-match",
       "0.385 / CER 0.424). That is the adapter `inference_adapter.py` and",
       "`end_to_end_exam_pipeline.py` already target. `FYP\\Adapter` is a Qwen3-VL-2B base and must",
       "never be mixed in - cell 2 refuses to run if the attached adapter declares anything else.",
       "",
       "**Budget.** Greedy decoding, `max_new_tokens=64`, one crop at a time. A 2B model on a P100 or",
       "T4 is a few seconds per crop, so a 24-answer page is a couple of minutes. `--resume` is on:",
       "re-run the notebook with the previous bundle attached and only the missing boxes are read.",
       "",
       "**Honesty rule.** Nothing here invents text. A missing crop fails the run; whatever the model",
       "emits is what lands in the CSV, because the marking engine is supposed to see it.",
       "",
       "**Before you run this, run `qc_sheet.py` on the laptop.** A crop that contains a printed row",
       "boundary carries part of the neighbouring answer, and the reader will transcribe that mixture",
       "without complaint. On the historical Anonymous 02 pass the QC reported 26 of 54 crops with a",
       "row boundary, 11 of them answer boxes. Fix the locator pass, not the reader.",
       "",
       "`crop_pages.py` measures the same thing on every run: a page whose answer crops contain a row",
       "boundary, or are all blank paper, is written as `status=FLAGGED` in `batch_log.csv` and",
       "`end_to_end_exam_pipeline.py` refuses to grade it without `--allow-flagged`. If you see FLAGGED,",
       "do not spend GPU time here - re-run the locator at `MAX_SIDE = 2344` first."),
    md("## 1. Attach the datasets",
       "",
       "Add Input -> your crop bundle dataset, and -> your `lora_adapter` dataset. This cell finds both",
       "recursively, so a dataset that mounts one or more levels deep still works. Only zips that",
       "actually contain a `crops.csv` are unpacked, so an attached code or adapter zip is left alone.",
       "Set `CROPS_DIR` / `ADAPTER_DIR` explicitly if several candidates are attached.",
       "",
       "**Build the crop bundle on the laptop with `pack_crops.py`, not by zipping a folder.** It",
       "writes exactly `<stem>/crops.csv` + `<stem>/crops/*.png` and refuses every page that should not",
       "reach the reader: one that `crop_pages.py` FLAGGED (a crop carrying a printed row boundary, or",
       "blank answer crops), one the engine did not prove `identical=true`, one with no answer-kind",
       "crop, and one whose crop files are missing from disk. Zipping by hand gets the directory level",
       "wrong easily and cannot catch a contaminated page."),
    code("import os, sys, glob, shutil, zipfile",
         "WORK = '/kaggle/working'",
         "CROPS_DIR   = ''      # e.g. '/kaggle/input/anon02-crops'",
         "ADAPTER_DIR = ''      # e.g. '/kaggle/input/lora-adapter'",
         "",
         "CROPS = os.path.join(WORK, 'crops')",
         "if CROPS_DIR and os.path.isdir(CROPS_DIR):",
         "    CROPS = CROPS_DIR",
         "else:",
         "    os.makedirs(CROPS, exist_ok=True)",
         "    for z in sorted(glob.glob('/kaggle/input/**/*.zip', recursive=True)):",
         "        with zipfile.ZipFile(z) as zf:",
         "            if any(n.endswith('crops.csv') for n in zf.namelist()):",
         "                zf.extractall(CROPS)",
         "                print('unpacked', z)",
         "    found = [os.path.join(r, 'crops.csv') for r, _d, f in os.walk(CROPS) if 'crops.csv' in f]",
         "    if not found:",
         "        raise SystemExit('no crops.csv found - attach the crop bundle produced by crop_pages.py')",
         "    shallow = min(found, key=lambda p: p.count(os.sep))",
         "    CROPS = os.path.dirname(os.path.dirname(shallow))",
         "print('crops root:', CROPS)",
         "",
         "if ADAPTER_DIR and os.path.isdir(ADAPTER_DIR):",
         "    ADAPTER = ADAPTER_DIR",
         "else:",
         "    cand = sorted(os.path.dirname(p) for p in",
         "                  glob.glob('/kaggle/input/**/adapter_model.safetensors', recursive=True))",
         "    if not cand:",
         "        raise SystemExit('adapter not found - attach models/lora_adapter as a dataset')",
         "    ADAPTER = cand[0]",
         "print('adapter  :', ADAPTER)",
         "for f in ('adapter_config.json', 'adapter_model.safetensors'):",
         "    p = os.path.join(ADAPTER, f)",
         "    print('  %-26s %s' % (f, ('%d bytes' % os.path.getsize(p)) if os.path.isfile(p) else 'MISSING'))"),
    md("## 2. Refuse the wrong adapter",
       "",
       "`FYP\\Adapter` is trained on a Qwen3-VL-2B base. Loading it with the Qwen2-VL-2B base in",
       "`inference_adapter.py` produces confident garbage, so this cell checks the declared base before",
       "a single weight is read."),
    code("import json",
         "cfg = json.load(open(os.path.join(ADAPTER, 'adapter_config.json'), encoding='utf-8'))",
         "base = cfg.get('base_model_name_or_path', '')",
         "print('declared base :', base)",
         "BASE = 'Qwen/Qwen2-VL-2B-Instruct'",
         "assert base == BASE, ('attached adapter targets %r, not %r - use models/lora_adapter, not FYP/Adapter'",
         "                      % (base, BASE))",
         "print('OK: adapter matches the base inference_adapter.py loads')"),
    md("## 3. Install",
       "",
       "The reader needs `peft` for the LoRA adapter and `qwen-vl-utils` for `process_vision_info`;",
       "without the latter `inference_adapter.py` silently falls back to a single-image path, which is",
       "fine for one crop but is exactly the kind of quiet divergence this project is removing."),
    code("!pip -q install -U \"transformers>=4.45\" accelerate peft pillow sentencepiece qwen-vl-utils",
         "!python -c \"import transformers, peft; print('transformers', transformers.__version__, '| peft', peft.__version__)\""),
    md("## 4. Settings"),
    code("KINDS  = 'answer'    # transcribe answer boxes only; question boxes are printed text",
         "RESUME = True        # skip every box already present in the output CSV",
         "LIMIT  = 0           # >0 stops after N crops (a quick smoke test); 0 = everything",
         "OUT    = os.path.join(WORK, 'ocr_out')",
         "os.makedirs(OUT, exist_ok=True)",
         "print('kinds=%s resume=%s limit=%d' % (KINDS, RESUME, LIMIT))"),
    md("## 5. Write the reader code",
       "",
       "These are the *exact* bytes of `FYP\\code\\inference_adapter.py` and",
       "`FYP\\code\\transcribe_crops.py`, captured when the notebook was built. The sha256 is asserted,",
       "so a stale notebook cannot quietly run different code."),
    embed("inference_adapter.py"),
    embed("transcribe_crops.py"),
    md("## 6. Preflight - what is about to be read",
       "",
       "Lists every page and how many boxes of the requested kind it carries. A page with zero answer",
       "boxes is reported here rather than turning into an empty CSV later."),
    code("import csv as _csv",
         "pages = sorted(d for d in os.listdir(CROPS)",
         "             if os.path.isfile(os.path.join(CROPS, d, 'crops.csv')))",
         "if not pages:",
         "    raise SystemExit('no <stem>/crops.csv under ' + CROPS)",
         "wanted = set(k.strip().lower() for k in KINDS.split(','))",
         "tot = 0",
         "for d in pages:",
         "    rows = list(_csv.DictReader(open(os.path.join(CROPS, d, 'crops.csv'),",
         "                                  newline='', encoding='utf-8-sig')))",
         "    n = sum(1 for r in rows if str(r.get('kind', '')).lower() in wanted)",
         "    tot += n",
         "    print('  %-30s %3d crop(s), %3d to read' % (d, len(rows), n))",
         "print('%d page(s), %d box(es) of kind %s' % (len(pages), tot, KINDS))",
         "assert tot, 'nothing to transcribe - check KINDS against the kind column in crops.csv'"),
    md("## 7. Transcribe",
       "",
       "One model load for the whole session. Each row is flushed as soon as it is produced, so a",
       "session that dies mid-page still leaves usable CSV rows behind for `--resume`."),
    code("import subprocess",
         "sys.path.insert(0, CODE_DIR)",
         "os.environ['PYTHONPATH'] = CODE_DIR + os.pathsep + os.environ.get('PYTHONPATH', '')",
         "cmd = [sys.executable, os.path.join(CODE_DIR, 'transcribe_crops.py'),",
         "       '--crops-root', CROPS, '--out', OUT, '--adapter', ADAPTER, '--base', BASE,",
         "       '--kinds', KINDS]",
         "if RESUME:",
         "    cmd.append('--resume')",
         "if LIMIT:",
         "    cmd += ['--limit', str(LIMIT)]",
         "# argv, never a shell: no quoting to get wrong, and the exit code is the real one.",
         "print(cmd)",
         "rc = subprocess.run(cmd).returncode",
         "print('transcribe exit code:', rc)",
         "assert rc == 0, 'transcription failed - read the traceback above'"),
    md("## 8. Look at the text before you trust it",
       "",
       "The reader's known weakness is prior-hallucination on an unseen writer: it can emit a fluent",
       "phrase the crop does not contain. Read the crop next to its text for a few boxes before",
       "feeding the CSV to the marking engine."),
    code("from PIL import Image",
         "from IPython.display import display",
         "csv_files = sorted(glob.glob(os.path.join(OUT, 'transcriptions_*.csv')))",
         "assert csv_files, 'no transcription CSV was written'",
         "rows = []",
         "for f in csv_files:",
         "    stem = os.path.basename(f)[len('transcriptions_'):-len('.csv')]",
         "    for r in _csv.DictReader(open(f, newline='', encoding='utf-8-sig')):",
         "        r['_stem'] = stem",
         "        rows.append(r)",
         "print('%d transcription(s) across %d page(s)' % (len(rows), len(csv_files)))",
         "for r in rows[:40]:",
         "    print('%-28s %-18s %r' % (r['_stem'], r['box_id'], r['transcription'][:80]))",
         "SHOW = 4                       # how many crops to display",
         "for r in rows[:SHOW]:",
         "    rel = (r.get('crop') or '').replace('\\\\', '/').lstrip('/')",
         "    p = os.path.join(CROPS, r['_stem'], *rel.split('/')) if rel else ''",
         "    if os.path.isfile(p):",
         "        print('\\n%s / %s -> %r' % (r['_stem'], r['box_id'], r['transcription']))",
         "        display(Image.open(p))"),
    md("## 9. Fetch the results",
       "",
       "Download the zip from the Output pane and copy `transcriptions_<stem>.csv` next to the page",
       "you are grading."),
    code("BUNDLE = os.path.join(WORK, 'ocr_bundle.zip')",
         "with zipfile.ZipFile(BUNDLE, 'w', zipfile.ZIP_DEFLATED) as zf:",
         "    for f in csv_files:",
         "        zf.write(f, os.path.relpath(f, WORK))",
         "print('download from the Output pane:', BUNDLE, '(%d bytes)' % os.path.getsize(BUNDLE))",
         "print('inside:', len(csv_files), 'CSV file(s)')"),
    md("## 10. On your laptop - grade from the real text",
       "",
       "The end-to-end script takes the CSV and never loads the VLM locally. Point `--boxes` at the",
       "**staged bundle** from the locator run (`stage_bundle.py` -> `locator_engine\\boxes\\<stem>\\boxes.json`),",
       "never at `pages\\boxes_cells_anon01.json`: that file is the Anonymous 02 pass rescaled and",
       "mislabelled, and against the real Anonymous 01 page it yields blank answer crops.",
       "",
       "```",
       "cd FYP\\code",
       "python end_to_end_exam_pipeline.py --image ..\\locator_engine\\pages\\Anonymous 02_1.jpg ^",
       "       --boxes ..\\locator_engine\\boxes\\Anonymous 02_1\\boxes.json ^",
       "       --transcriptions path\\to\\transcriptions_Anonymous 02_1.csv ^",
       "       --student_id Anonymous_02 --out_dir exam_results",
       "```",
       "",
       "It re-runs the OpenMP engine crop pass, refuses to continue unless `batch_log.csv` reports",
       "`status=OK` and `identical=true`, maps every box onto the mark scheme **by box id**, and writes",
       "`<student>.result.json`, `transcriptions_<student>.csv` and `mapping_<student>.txt`.",
       "",
       "Without `--transcriptions` it exits non-zero rather than writing a `[DRY_RUN_OCR: ...]` report;",
       "`--allow-dry-run` exists only to inspect crops."),
]

nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3", "language": "python"},
                   "language_info": {"name": "python"}},
      "cells": cells}
out = os.path.join(HERE, "qwen_ocr_kaggle.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("wrote", out, os.path.getsize(out), "bytes,", len(cells), "cells")
for name in FILES:
    src = open(os.path.join(CODE, name), encoding="utf-8").read()
    print("  embedded %-22s sha256=%s" % (name, hashlib.sha256(src.encode("utf-8")).hexdigest()[:16]))
