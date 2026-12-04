# -*- coding: utf-8 -*-
"""Unpack a Kaggle locator bundle into the layout crop_pages.py reads.

    python stage_bundle.py --bundle ~/Downloads/qwen_out_bundle.zip --pages pages

The Kaggle pass writes one directory per page:

    <stem>/boxes.json  <stem>/overlay.png  <stem>/report.txt  <stem>/raw*.txt

crop_pages.py resolves a page's boxes as `<boxes>/<stem>.json` OR `<boxes>/<stem>/boxes.json`
(find_boxes), so the bundle layout already works - but only if you unpack it whole. Copying each
`boxes.json` into one flat folder, which is the tempting shortcut, collides: every page's file has
the same name, so all but one page silently loses its boxes and the driver then reports NO_BOXES
for them without ever saying why.

This script does the unpack, refuses a bundle that carries no boxes.json, refuses to write into a
protected dataset directory, and checks that every staged stem actually has a page image next to
it - a stem with boxes but no page is never processed by the driver, so it would vanish from the
run without a word. It also refuses boxes that were produced for a page of a different size, or
that fall outside the image (`crop_pages.page_fit_problems`), because that is the mislabelled-boxes
failure and it is far cheaper to catch here than in a QC sheet.

It also WARNS - without refusing - when a staged page carries no question-heading box (q/label like
"Q1"). Cropping does not need one, but the marking step ties a table to the mark scheme through it
(`scheme_index.map_answer_boxes` refuses a page without it), so this is the last free moment to say
so before the crops are made and the OCR session is paid for.

Nothing is written outside --stage. Nothing here touches the dataset, and no boxes are modified.
"""
import argparse
import json
import os
import re
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
CLOUD = os.path.join(HERE, "cloud")
if CLOUD not in sys.path:
    sys.path.insert(0, CLOUD)

from qwen_locator.cli import _guard  # noqa: E402
from crop_pages import page_fit_problems  # noqa: E402

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
SAFE = ("boxes.json", "overlay.png", "report.txt", "error.txt")
# The same marker test scheme_index.question_markers uses to tie a table to a scheme question.
QRE = re.compile(r"^Q\s*0*(\d+)$", re.IGNORECASE)


def has_question_marker(box_list):
    """True when some box carries q/label/id shaped like 'Q1'.

    scheme_index.map_answer_boxes refuses a page without such a box, so the missing marker is worth
    saying out loud here - but it is a warning, not a refusal: cropping works without it and not
    every page carries an objective question.
    """
    for b in box_list:
        if not isinstance(b, dict):
            continue
        for src in ("q", "label", "id"):
            if QRE.match(str(b.get(src) or "").strip()):
                return True
    return False


def bundle_stems(zf):
    """-> {stem: [member names]} for every top-level directory in the zip."""
    out = {}
    for name in zf.namelist():
        parts = name.replace("\\", "/").split("/")
        if len(parts) < 2 or not parts[0]:
            continue
        if any(p in ("", "..") for p in parts[:-1]) or name.startswith("/") or ":" in parts[0]:
            continue  # zip-slip / absolute member: never extract these
        out.setdefault(parts[0], []).append(name)
    return out


def page_for(stem, pages):
    if not pages:
        return None
    for ext in IMAGE_EXTS:
        p = os.path.join(pages, stem + ext)
        if os.path.isfile(p):
            return p
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description="stage a Kaggle qwen_locator bundle for crop_pages.py")
    ap.add_argument("--bundle", required=True, help="qwen_out_bundle.zip downloaded from Kaggle")
    ap.add_argument("--stage", default="boxes", help="directory to unpack into (default: boxes)")
    ap.add_argument("--pages", default="pages", help="folder holding the ORIGINAL page images")
    ap.add_argument("--force", action="store_true",
                    help="re-stage stems that are already present (only those stems are replaced)")
    args = ap.parse_args(argv)

    if not os.path.isfile(args.bundle):
        sys.exit("bundle not found: %s" % args.bundle)
    _guard(args.stage)

    with zipfile.ZipFile(args.bundle) as zf:
        stems = bundle_stems(zf)
        with_boxes = {s: m for s, m in stems.items()
                      if any(n.endswith("/boxes.json") for n in m)}
        if not with_boxes:
            sys.exit("no <stem>/boxes.json inside %s - this is not a locator bundle, or every "
                     "page failed on Kaggle (read <stem>/error.txt in the Output pane)" % args.bundle)

        os.makedirs(args.stage, exist_ok=True)
        staged, skipped, replaced = [], [], []
        for stem in sorted(with_boxes):
            dest = os.path.join(args.stage, stem)
            if os.path.isdir(dest) and os.listdir(dest):
                if not args.force:
                    skipped.append(stem)
                    continue
                replaced.append(stem)
            os.makedirs(dest, exist_ok=True)
            for name in with_boxes[stem]:
                base = os.path.basename(name)
                if base not in SAFE and not (base.startswith("raw") and base.endswith(".txt")):
                    continue
                with zf.open(name) as src, open(os.path.join(dest, base), "wb") as fh:
                    fh.write(src.read())
            staged.append(stem)

    print("bundle : %s" % args.bundle)
    print("staged : %s" % args.stage)
    print("")
    missing_page, no_boxes, empty, mismatch, no_marker = [], [], [], [], []
    for stem in sorted(with_boxes):
        bp = os.path.join(args.stage, stem, "boxes.json")
        n = None
        if os.path.isfile(bp):
            try:
                doc = json.load(open(bp, encoding="utf-8"))
                box_list = doc.get("boxes", [])
                n = len(box_list)
                meta = doc.get("meta") or {}
            except Exception as e:                      # a truncated download must be loud
                print("  %-32s UNREADABLE boxes.json (%s)" % (stem, e))
                no_boxes.append(stem)
                continue
        else:
            no_boxes.append(stem)
            print("  %-32s staged without boxes.json (already present, not overwritten)" % stem)
            continue
        page = page_for(stem, args.pages)
        print("  %-32s %3d box(es)  page: %s" % (stem, n, os.path.basename(page) if page
                                                 else "NOT FOUND in %s" % args.pages))
        if not page:
            missing_page.append(stem)
        if not n:
            empty.append(stem)
        elif page:
            for status, msg in page_fit_problems(box_list, meta, page):
                print("      %s: %s" % (status, msg))
                mismatch.append("%s: %s" % (stem, msg))
        if n and not has_question_marker(box_list):
            no_marker.append(stem)

    print("")
    if no_marker:
        print("WARNING: %d stem(s) carry no question-heading box (q/label like \"Q1\"): %s"
              % (len(no_marker), ", ".join(no_marker)))
        print("Cropping still works, but the marking step ties a table to the mark scheme through "
              "that heading box - scheme_index.map_answer_boxes refuses a page without one. If "
              "these pages are going to be marked, re-run the locator for them with the printed "
              "question heading line included in the boxes (the Kaggle notebook asks for it now).")
        print("")
    if skipped:
        print("already staged, left untouched (pass --force to replace): %s" % ", ".join(skipped))
    if replaced:
        print("replaced: %s" % ", ".join(replaced))
    if staged:
        print("next:")
        print("  python crop_pages.py --pages %s --boxes %s --out outputs\\run_<date> --threads 4"
              % (args.pages, args.stage))
        print("  python qc_sheet.py --page %s\\<stem>.jpg --page-dir outputs\\run_<date>\\<stem> "
              "--out outputs\\run_<date>\\qc" % args.pages)
    if missing_page:
        print("")
        print("REFUSED: boxes were staged for %d stem(s) with no matching page image: %s"
              % (len(missing_page), ", ".join(missing_page)))
        print("crop_pages.py walks the page images, so these stems would never be cropped and the "
              "run would look complete. Attach the ORIGINAL scan bytes (same <stem>) and re-run.")
        return 1
    if empty:
        print("")
        print("REFUSED: %d stem(s) carry a boxes.json with NO boxes: %s"
              % (len(empty), ", ".join(empty)))
        print("The files are staged, but such a page produces no crops at all - the Kaggle pass "
              "wrote an empty result for it. Read that page's raw*.txt / error.txt on Kaggle and "
              "re-run the locator for it before cropping.")
        return 1
    if mismatch:
        print("")
        print("REFUSED: the boxes do not belong to the page they were staged for:")
        for m in mismatch:
            print("  - " + m)
        print("This is a provenance error, not a crop problem: the boxes were produced for a page "
              "of a different size, or they fall outside this image. Re-run the locator on these "
              "exact page bytes, or stage the page the boxes were made for.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
