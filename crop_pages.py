# -*- coding: utf-8 -*-
"""Batch driver: printed-rule extraction -> rule snapping -> cropping, all through imgproc.exe.

    python crop_pages.py --pages DIR --boxes DIR --out DIR --threads 4 [--rule-tight]

Per page stem:

  1. imgproc --ops gray,morph_h:len=35 -> <out>/<stem>/rules_h.png   (printed table rules)
     imgproc --ops gray,morph_v:len=35 -> <out>/<stem>/rules_v.png   (printed column dividers)
  2. Thick dark bands that cannot be printed rules (the phone/scanner edge that shows up at the
     top of a photo) are painted out into rules_*_clean.png. Without this, one very dark blob
     sets the detection threshold for the whole page and every real rule is missed.
  3. qwen_locator.rules.load_rule_positions -> snap_boxes -> enforce_order
     -> <out>/<stem>/boxes_snapped.json  (C++ schema, written by boxes.write_cpp_boxes)
  4. imgproc --compare --crop-boxes <snapped> --crop-out <out>/<stem>/crops <page>
     Zero margins when the boxes were snapped onto rules (rule-tight policy); the engine
     defaults (0.5 / 80 / 50) only for unsnapped VLM boxes. Which policy was used is logged.
  5. One row appended to <out>/batch_log.csv, plus <out>/<stem>/crops.csv (id -> crop file).
  6. Every crop is then MEASURED (ink coverage, printed line crossing its interior) and the page
     status becomes FLAGGED when an answer crop is contaminated or every answer crop is blank.
     FLAGGED is not an execution failure - the crops are still written so they can be inspected -
     but end_to_end_exam_pipeline.py refuses to grade such a page.

Every step is wrapped in its own try/except, so one bad page never kills the run.
Nothing is written outside --out, and the protected dataset directories are refused by
qwen_locator.cli._guard.

This driver never crops with OpenCV and never invents boxes: no boxes file means NO_BOXES.
A boxes file whose recorded page size does not match the image is PAGE_MISMATCH, and boxes that
fall outside the image are BAD_BOXES - both are refused before any engine work, because that is a
provenance error, not a crop problem.

Tuning notes measured on real pages (2026-12-04):

  * --snap-tol 45 (not 26): on a phone photo of Anonymous 02 the VLM's row edges sat ~35 px below
    the printed rules, so tol 26 snapped almost nothing. Row pitch is ~115 px, so 45 stays well
    inside half a row and cannot snap to the neighbouring rule.
  * --col-span 0.20 is right for a flat scan. A phone photo has faint, short column dividers and
    0.20 finds only 2 of them; drop to 0.06 for those pages (it also admits handwriting strokes,
    which is harmless because snapping only moves an edge that is already close to a rule).
  * The engine expands a crop only up and left (src/crop.cpp:239-243); x2 is never widened. An
    answer box that hugs the handwriting therefore clips text that overflows to the right. That is
    fixed in the VLM prompt (ask for full-cell boxes), not here.

Known limit, measured 2026-12-04 on Anonymous 02 page 1 (phone photo, 2344x3512):

  Snapping cannot repair a WRONG ROW SEGMENTATION, and this page has one. The printed row pitch is
  a regular ~114 px (rules at 2297, 2413, 2527, 2641, 2754, 2868, ...), but the VLM boxes in the
  middle band have pitches of 163/123/123/164 px - two printed rows merged into one box, another
  split in two. 26 of the 54 crops therefore contain a printed row boundary, 11 of them answer
  boxes. A parameter sweep (morph_h len 15/25/35/51 x rule-span 0.10-0.35 x snap-tol 45/60/75)
  moved that only from 26 to 20; the best setting was --rule-span 0.15 --snap-tol 60.

  The reason snapping cannot help is that the engine's rule image has no ink at those rules at
  all: with the driver's default --rule-span 0.35 the raw rules_h.png yields 5 rows and 0 of the
  11 true table rules; at 0.15 it yields 17 rows and 10 of 11. The faint rules of an unevenly lit
  phone photo fall below the engine's global threshold, so there is nothing to snap to. Dividing
  the page by a large-blur background estimate before the same engine op did not recover them
  either (9-10 of 11 at best, no better than 0.15 on the raw image).

  Run qc_sheet.py on every page before OCR: it reports crops that contain a row boundary, measured
  on the page image itself. A crop that carries part of the neighbouring answer must not reach the
  reader. Fixing this page means a better locator pass (higher MAX_SIDE so the VLM can see the
  printed rules), not a different cropper.
"""
import argparse
import csv
import os
import subprocess
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
CLOUD = os.path.join(HERE, "cloud")
if CLOUD not in sys.path:
    sys.path.insert(0, CLOUD)

from qwen_locator import boxes as B          # noqa: E402
from qwen_locator import rules as RL         # noqa: E402
from qwen_locator.cli import _guard          # noqa: E402

DEFAULT_IMGPROC = (r"C:\Users\MAAZ MUNAWER\Documents\Qoder\2026-10-06\47b23f59"
                   r"\mid2_work\pdc-openmp-image-processing-review\build-msvc\imgproc.exe")

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
LOG_FIELDS = ["stem", "page", "boxes_file", "n_boxes", "n_crops", "rules_h", "rules_v",
              "identical", "margins", "n_answer", "n_answer_straddle", "n_answer_blank",
              "flags", "seconds", "status", "stderr_tail"]

BLANK_INK = 0.005     # a crop darker than 0.5% of its pixels is treated as empty paper


def run_engine(imgproc, args, timeout=900):
    """Run imgproc.exe once. Returns (returncode, stdout, stderr)."""
    proc = subprocess.run([imgproc] + args, capture_output=True, text=True, timeout=timeout)
    return proc.returncode, proc.stdout or "", proc.stderr or ""


def tail(text, n=300):
    t = " ".join((text or "").split())
    return t[-n:]


def find_pages(pages):
    if os.path.isfile(pages):
        return [pages]
    if not os.path.isdir(pages):
        sys.exit("pages path not found: %s" % pages)
    return [os.path.join(pages, f) for f in sorted(os.listdir(pages))
            if f.lower().endswith(IMAGE_EXTS)]


def find_boxes(boxes_arg, stem):
    """<boxes>/<stem>.json or <boxes>/<stem>/boxes.json; a file path is used as-is."""
    if os.path.isfile(boxes_arg):
        return boxes_arg
    for cand in (os.path.join(boxes_arg, stem + ".json"),
                 os.path.join(boxes_arg, stem, "boxes.json")):
        if os.path.isfile(cand):
            return cand
    return None


def page_fit_problems(boxes, meta, page):
    """-> [(status, message)] for boxes that do not belong to this page.

    A boxes file produced for a different scan is the failure that looks like a crop problem but
    is really a provenance problem: `pages\\boxes_cells_anon01.json` is the Anonymous 02 pass
    rescaled to Anonymous 01's size and mislabelled, so against the real Anonymous 01 page every
    coordinate is wrong and the result is a pile of blank and straddling crops. Comparing the
    recorded page size with the actual image turns that into one explicit error.

    This does NOT catch a boxes file that was rescaled to match the page it is mislabelled for -
    that one is indistinguishable by size, and the crop-quality gate is what catches it. What it
    does catch is applying one page's boxes to another page, or boxes that fall outside the image.
    """
    out = []
    try:
        from PIL import Image
        with Image.open(page) as im:
            pw, ph = im.size
    except Exception as e:
        return [("BAD_BOXES", "cannot read the page size of %s (%s)" % (page, e))]
    mw, mh = (meta or {}).get("width"), (meta or {}).get("height")
    if mw and mh and (int(mw) != pw or int(mh) != ph):
        out.append(("PAGE_MISMATCH",
                    "boxes were produced for a %sx%s page but this page is %dx%d - the boxes file "
                    "belongs to another scan" % (mw, mh, pw, ph)))
    outside = [b.get("id", "?") for b in boxes
               if b.get("x1", 0) < 0 or b.get("y1", 0) < 0
               or b.get("x2", 0) > pw or b.get("y2", 0) > ph]
    if outside:
        out.append(("BAD_BOXES", "%d box(es) lie outside the %dx%d page: %s"
                    % (len(outside), pw, ph, ", ".join(str(i) for i in outside[:5]))))
    return out


def normalise(boxes):
    """Give every box x1/y1/x2/y2, whatever the source file used."""
    out = []
    for b in boxes:
        b = dict(b)
        if not all(k in b for k in ("x1", "y1", "x2", "y2")):
            if all(k in b for k in ("x", "y", "w", "h")):
                b["x1"], b["y1"] = int(b["x"]), int(b["y"])
                b["x2"], b["y2"] = int(b["x"]) + int(b["w"]), int(b["y"]) + int(b["h"])
            else:
                raise ValueError("box %r has no usable coordinates" % (b.get("id"),))
        for k in ("x1", "y1", "x2", "y2"):
            b[k] = int(b[k])
        out.append(b)
    return out


def suppress_thick_bands(src, dst, max_thickness=12, dark_drop=40):
    """Paint out dark bands thicker than a printed rule can be.

    A printed rule is a few pixels thick. A phone photo usually carries a thick dark edge at the
    top; left in place it becomes the darkest thing on the page and load_rule_positions then
    raises its threshold until every real rule falls below it (measured: 1 rule found instead of
    15). Rows are cleaned first, then columns, because the row band also darkens every column
    profile. Returns {"rows": [(start, end), ...], "cols": [...]}.
    """
    import numpy as np
    from PIL import Image

    a = np.asarray(Image.open(src).convert("L")).astype(np.int32)
    info = {}
    for axis, name in ((1, "rows"), (0, "cols")):
        prof = np.percentile(a, 5, axis=axis)
        paper = float(np.median(prof))
        dark = prof < (paper - dark_drop)
        runs, start = [], None
        for i, d in enumerate(dark):
            if d and start is None:
                start = i
            elif not d and start is not None:
                runs.append((start, i - 1))
                start = None
        if start is not None:
            runs.append((start, len(dark) - 1))
        thick = [(s, e) for s, e in runs if e - s + 1 > max_thickness]
        for s, e in thick:
            if axis == 1:
                a[s:e + 1, :] = 255
            else:
                a[:, s:e + 1] = 255
        info[name] = thick
    Image.fromarray(a.astype(np.uint8)).save(dst)
    return info


def crop_quality(crops_dir, final):
    """Measure every crop the engine actually wrote: ink coverage and interior printed lines.

    QC measurement only. It never moves a box and never feeds snapping, so the engine's `morph_h`
    output stays the only printed-rule detector in the production path. It exists because a page
    can crop perfectly (`crops: IDENTICAL`) and still be useless: measured 2026-12-04 on the
    Anonymous 01 run, 32 of 54 crops were blank paper because the boxes file belonged to another
    page, and `batch_log.csv` still said status=OK.

    A crop is flagged when a printed line crosses its interior (its longest unbroken dark run
    reaches half the crop width, ignoring 8 px at each edge) - that crop carries part of the
    neighbouring answer and must never reach the reader. Ink coverage below BLANK_INK marks an
    empty crop; a single blank answer can legitimately mean the student wrote nothing, so blanks
    are reported but only block when EVERY answer crop is blank.
    """
    import cv2
    import numpy as np

    out = {}
    for b in final:
        bid = b.get("id", "")
        path = os.path.join(crops_dir, "%s.png" % bid)
        rec = {"ink": -1.0, "straddle": False, "line_y": [], "blank": False}
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE) if os.path.isfile(path) else None
        if img is None or img.size == 0:
            out[bid] = rec
            continue
        rec["ink"] = float((img < 128).mean())
        rec["blank"] = rec["ink"] < BLANK_INK
        h, w = img.shape
        if h > 20 and w > 20:
            _, bw = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            m = bw > 0
            for i in range(8, h - 8):
                row = m[i]
                if not row.any():
                    continue
                best = cur = 0
                for v in row:
                    if v:
                        cur += 1
                        if cur > best:
                            best = cur
                    else:
                        cur = 0
                if best >= 0.5 * w:
                    rec["line_y"].append(int(b["y1"]) + i)
            rec["straddle"] = bool(rec["line_y"])
        out[bid] = rec
    return out


def process_page(imgproc, page, boxes_arg, out_root, threads, lens, rule_tight, opt):
    """Returns a batch_log row dict for one page."""
    stem = os.path.splitext(os.path.basename(page))[0]
    outdir = os.path.join(out_root, stem)
    os.makedirs(outdir, exist_ok=True)
    row = {k: "" for k in LOG_FIELDS}
    row.update(stem=stem, page=page, status="ERROR", identical="", margins="")
    t0 = time.time()
    stderr_bits = []

    boxes_file = find_boxes(boxes_arg, stem)
    row["boxes_file"] = boxes_file or ""
    if not boxes_file:
        row["status"] = "NO_BOXES"
        row["seconds"] = round(time.time() - t0, 2)
        return row

    # ---- boxes -----------------------------------------------------------
    try:
        raw_boxes, meta = B.read_boxes(boxes_file)
        boxes = normalise(raw_boxes)
        errors = B.check_cpp_schema(boxes)
        if errors:
            row["status"] = "BAD_BOXES"
            row["n_boxes"] = len(boxes)
            row["stderr_tail"] = tail("; ".join(errors))
            row["seconds"] = round(time.time() - t0, 2)
            return row
    except Exception:
        row["status"] = "BAD_BOXES"
        row["stderr_tail"] = tail(traceback.format_exc())
        row["seconds"] = round(time.time() - t0, 2)
        return row
    row["n_boxes"] = len(boxes)

    # ---- the boxes must belong to THIS page -------------------------------
    probs = page_fit_problems(boxes, meta, page)
    if probs:
        row["status"] = probs[0][0]
        row["stderr_tail"] = tail("; ".join(m for _s, m in probs))
        row["seconds"] = round(time.time() - t0, 2)
        return row

    # ---- printed rules via the engine ------------------------------------
    rules_h = os.path.join(outdir, "rules_h.png")
    rules_v = os.path.join(outdir, "rules_v.png")
    clean_h, clean_v = os.path.join(outdir, "rules_h_clean.png"), os.path.join(outdir, "rules_v_clean.png")
    rows, cols = [], []
    bands = {}
    try:
        for spec, dst in (("gray,morph_h:len=%d" % lens[0], rules_h),
                          ("gray,morph_v:len=%d" % lens[1], rules_v)):
            rc, out, err = run_engine(imgproc, ["--mode", "omp", "--threads", str(threads),
                                                "--ops", spec, page, dst])
            if rc != 0 or not os.path.isfile(dst):
                raise RuntimeError("rule extraction failed (%s, rc=%d): %s" % (spec, rc, tail(err or out)))
        src_h, src_v = rules_h, rules_v
        if opt["band_suppression"]:
            bands["h"] = suppress_thick_bands(rules_h, clean_h)
            bands["v"] = suppress_thick_bands(rules_v, clean_v)
            src_h, src_v = clean_h, clean_v
        rows, _ = RL.load_rule_positions(src_h, axis="rows", min_span=opt["rule_span"])
        _, cols = RL.load_rule_positions(src_v, axis="cols", col_span=opt["col_span"])
    except Exception as e:
        row["status"] = "RULES_FAILED"
        row["stderr_tail"] = tail("%s\n%s" % (e, traceback.format_exc()))
        row["seconds"] = round(time.time() - t0, 2)
        return row
    row["rules_h"], row["rules_v"] = len(rows), len(cols)

    # ---- snap + order ----------------------------------------------------
    snapped = bool(rows or cols)
    final = boxes
    moved = {}
    try:
        if snapped:
            final, moved = RL.snap_boxes(boxes, rows, cols, tol=opt["snap_tol"], x_tol=opt["snap_xtol"])
            final = RL.enforce_order(final)
        snapped_path = os.path.join(outdir, "boxes_snapped.json")
        B.write_cpp_boxes(snapped_path, final,
                          meta={**(meta or {}), "page": page,
                                "snapped": {"rules": {"h": len(rows), "v": len(cols)},
                                            "moved": moved, "bands_suppressed": bands}})
    except Exception:
        row["status"] = "SNAP_FAILED"
        row["stderr_tail"] = tail(traceback.format_exc())
        row["seconds"] = round(time.time() - t0, 2)
        return row

    # ---- crops via the engine -------------------------------------------
    tight = rule_tight or snapped
    crops_dir = os.path.join(outdir, "crops")
    os.makedirs(crops_dir, exist_ok=True)
    crop_args = ["--mode", "omp", "--threads", str(threads), "--compare",
                 "--crop-boxes", snapped_path, "--crop-out", crops_dir]
    if tight:
        crop_args += ["--crop-vert-frac", "0", "--crop-vert-cap", "0", "--crop-horiz-pad", "0"]
        row["margins"] = "rule_tight"
    else:
        row["margins"] = "engine_default"
    crop_args.append(page)
    try:
        rc, out, err = run_engine(imgproc, crop_args)
        if err:
            stderr_bits.append(err)
        if "crops: IDENTICAL" in out:
            row["identical"] = "true"
        elif "crops: DIFFERENT" in out:
            row["identical"] = "false"
        else:
            row["identical"] = "unknown"
        if rc != 0:
            row["status"] = "CROP_FAILED"
            row["stderr_tail"] = tail("%s\n%s" % (out, err))
            row["seconds"] = round(time.time() - t0, 2)
            return row
    except Exception:
        row["status"] = "CROP_FAILED"
        row["stderr_tail"] = tail(traceback.format_exc())
        row["seconds"] = round(time.time() - t0, 2)
        return row

    crops = sorted(f for f in os.listdir(crops_dir) if f.lower().endswith(".png"))
    row["n_crops"] = len(crops)

    # ---- measure what was actually written -------------------------------
    qual = crop_quality(crops_dir, final)
    answers = [b for b in final if str(b.get("kind", "")).lower() == "answer"]
    n_ans = len(answers)
    n_strad = sum(1 for b in answers if qual.get(b.get("id", ""), {}).get("straddle"))
    n_blank = sum(1 for b in answers if qual.get(b.get("id", ""), {}).get("blank"))
    flags = []
    if n_strad:
        flags.append("%d of %d answer crop(s) contain a printed row boundary" % (n_strad, n_ans))
    if n_ans and n_blank == n_ans:
        flags.append("every one of the %d answer crop(s) is blank paper" % n_ans)
    row["n_answer"] = n_ans
    row["n_answer_straddle"] = n_strad
    row["n_answer_blank"] = n_blank
    row["flags"] = "; ".join(flags)

    with open(os.path.join(outdir, "crops.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "kind", "q", "x1", "y1", "x2", "y2", "crop", "snapped",
                    "ink", "flags"])
        for b in final:
            crop = os.path.join("crops", "%s.png" % b["id"])
            q = qual.get(b.get("id", ""), {})
            tags = []
            if q.get("straddle"):
                tags.append("straddle")
            if q.get("blank"):
                tags.append("blank")
            w.writerow([b.get("id", ""), b.get("kind", ""), b.get("q", ""),
                        b["x1"], b["y1"], b["x2"], b["y2"], crop,
                        ",".join(b.get("snapped", []) or []),
                        "%.4f" % q.get("ink", -1.0), ",".join(tags)])

    base = "OK" if snapped else "NO_RULES"
    row["status"] = "FLAGGED" if flags else base
    row["stderr_tail"] = tail("\n".join(stderr_bits))
    row["seconds"] = round(time.time() - t0, 2)
    return row


def main():
    ap = argparse.ArgumentParser(description="Engine-backed rule snapping + cropping, page by page.")
    ap.add_argument("--pages", required=True, help="page image file, or directory of page images")
    ap.add_argument("--boxes", required=True,
                    help="directory of boxes JSON (<stem>.json or <stem>/boxes.json), or one file")
    ap.add_argument("--out", required=True, help="output root; nothing outside it is written")
    ap.add_argument("--threads", type=int, default=4, help="OpenMP threads for the engine")
    ap.add_argument("--imgproc", default=DEFAULT_IMGPROC, help="path to imgproc.exe")
    ap.add_argument("--morph-h-len", type=int, default=35, help="morph_h kernel length (odd)")
    ap.add_argument("--morph-v-len", type=int, default=35, help="morph_v kernel length (odd)")
    ap.add_argument("--rule-span", type=float, default=0.35,
                    help="fraction of page width a horizontal rule must span")
    ap.add_argument("--col-span", type=float, default=0.20,
                    help="fraction of page height a vertical divider must span (0.06 keeps "
                         "handwriting strokes and snaps box edges onto them)")
    ap.add_argument("--snap-tol", type=int, default=45, help="px: vertical edge travel to a rule")
    ap.add_argument("--snap-xtol", type=int, default=60, help="px: horizontal edge travel to a rule")
    ap.add_argument("--no-band-suppression", action="store_true",
                    help="keep thick dark bands (scanner edges) in the rule images")
    ap.add_argument("--rule-tight", action="store_true",
                    help="force zero crop margins even when no rules were found")
    args = ap.parse_args()

    _guard(args.out)
    if not os.path.isfile(args.imgproc):
        sys.exit("imgproc.exe not found: %s\nBuild it with build-msvc\\build-windows.cmd, or pass --imgproc."
                 % args.imgproc)
    for n in (args.morph_h_len, args.morph_v_len):
        if n < 1 or n % 2 == 0:
            sys.exit("morph kernel length must be a positive odd number, got %d" % n)

    pages = find_pages(args.pages)
    if not pages:
        sys.exit("no page images found at %s" % args.pages)
    if os.path.isfile(args.boxes) and len(pages) > 1:
        sys.exit("--boxes is a single file but %d pages were found; give a directory instead."
                 % len(pages))

    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "batch_log.csv")
    new_log = not os.path.isfile(log_path)
    lens = (args.morph_h_len, args.morph_v_len)
    opt = {"rule_span": args.rule_span, "col_span": args.col_span,
           "snap_tol": args.snap_tol, "snap_xtol": args.snap_xtol,
           "band_suppression": not args.no_band_suppression}

    failures = 0
    with open(log_path, "a", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=LOG_FIELDS)
        if new_log:
            w.writeheader()
        for i, page in enumerate(pages, 1):
            try:
                row = process_page(args.imgproc, page, args.boxes, args.out,
                                   args.threads, lens, args.rule_tight, opt)
            except Exception:
                stem = os.path.splitext(os.path.basename(page))[0]
                row = {k: "" for k in LOG_FIELDS}
                row.update(stem=stem, page=page, status="ERROR",
                           stderr_tail=tail(traceback.format_exc()))
            w.writerow(row)
            fh.flush()
            if row["status"] not in ("OK", "NO_RULES"):
                failures += 1
            print("[%d/%d] %-28s %-12s boxes=%-4s crops=%-4s rules=%s/%s identical=%s (%.1fs)"
                  % (i, len(pages), row["stem"], row["status"], row["n_boxes"], row["n_crops"],
                     row["rules_h"], row["rules_v"], row["identical"] or "-", row["seconds"] or 0.0),
                  flush=True)
            if row.get("flags"):
                print("        FLAGS: %s" % row["flags"], flush=True)

    print("\nlog: %s" % log_path)
    print("%d page(s), %d needing attention (failure or FLAGGED crops)" % (len(pages), failures))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
