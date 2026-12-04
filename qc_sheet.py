# -*- coding: utf-8 -*-
"""1:1 QC sheet: every engine crop next to the page region it was cut from.

    python qc_sheet.py --page "pages/Anonymous 02_1.jpg" \
                       --page-dir "outputs/run/Anonymous 02_1" \
                       --out "outputs/run/qc" [--kinds answer] [--per-sheet 12]

For each row of `<page-dir>/crops.csv` the sheet shows, at native resolution and never downscaled:

    [ page context strip with the snapped box outlined ]  [ the crop that was actually written ]

A margin failure - a crop that clips the first word of a right-to-left answer, or a box that
straddles two printed rows - is only visible at 1:1, which is why no montage or thumbnail is
produced here. Sheets are split so each file stays openable.

Nothing is written outside `--out`; no dataset file is touched.
"""
import argparse
import csv
import json
import os
from typing import List

import cv2
import numpy as np

CTX_PAD = 70      # px of page context around the box
GAP = 24          # px between the context strip and the crop
LABEL_H = 26      # px reserved above each row for its id


def read_rows(crops_csv: str) -> List[dict]:
    with open(crops_csv, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def resolve_crop(page_dir: str, rel: str) -> str:
    rel = (rel or "").strip().replace("\\", "/").lstrip("/")
    if not rel:
        return ""
    cand = os.path.join(page_dir, *rel.split("/"))
    if os.path.isfile(cand):
        return cand
    alt = os.path.join(page_dir, "crops", os.path.basename(rel))
    return alt if os.path.isfile(alt) else cand


def build_row(page, box, crop, label):
    x1, y1, x2, y2 = box
    h, w = page.shape[:2]
    cx1, cy1 = max(0, x1 - CTX_PAD), max(0, y1 - CTX_PAD)
    cx2, cy2 = min(w, x2 + CTX_PAD), min(h, y2 + CTX_PAD)
    ctx = page[cy1:cy2, cx1:cx2].copy()
    cv2.rectangle(ctx, (x1 - cx1, y1 - cy1), (x2 - cx1 - 1, y2 - cy1 - 1), (0, 200, 0), 2)

    row_h = max(ctx.shape[0], crop.shape[0])
    row_w = ctx.shape[1] + GAP + crop.shape[1]
    canvas = np.full((row_h + LABEL_H, max(row_w, 400), 3), 255, np.uint8)
    canvas[LABEL_H:LABEL_H + ctx.shape[0], 0:ctx.shape[1]] = ctx
    canvas[LABEL_H:LABEL_H + crop.shape[0], ctx.shape[1] + GAP:ctx.shape[1] + GAP + crop.shape[1]] = crop
    cv2.putText(canvas, label, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return canvas


def load_rules(rules_png: str):
    img = cv2.imread(rules_png, cv2.IMREAD_GRAYSCALE)
    return img


def longest_run(row):
    best = cur = 0
    for v in row:
        if v:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def interior_lines(page_gray, box, frac: float = 0.5, clearance: int = 8):
    """Y positions (page coords) of printed lines crossing the INSIDE of the box.

    This is a QC heuristic measured on the page image itself, NOT a rule detector: nothing here
    feeds snapping, and the engine's `morph_h` output stays the only detector in the production
    path. It exists because the engine's rule image misses faint rules on an unevenly lit phone
    photo, and a crop that contains a row boundary silently feeds the reader a slice of the
    neighbouring answer.

    A row counts when its longest unbroken dark run reaches `frac` of the box width - text gives
    short runs, a printed rule gives one long run.
    """
    x1, y1, x2, y2 = box
    roi = page_gray[max(0, y1):y2, max(0, x1):x2]
    if roi.size == 0:
        return []
    _, bw = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    m = bw > 0
    out = []
    for i in range(m.shape[0]):
        if clearance < i < (y2 - y1) - clearance and longest_run(m[i]) >= frac * m.shape[1]:
            out.append(int(y1 + i))
    return out


def interior_rules(rules_img, box, min_frac: float = 0.5, clearance: int = 8):
    """Same question asked of the engine's rule image, for cross-checking."""
    if rules_img is None:
        return []
    x1, y1, x2, y2 = box
    roi = rules_img[max(0, y1):y2, max(0, x1):x2]
    if roi.size == 0:
        return []
    ink = (roi < 128).sum(axis=1)
    hits = np.where(ink >= min_frac * roi.shape[1])[0]
    return [int(y1 + h) for h in hits if clearance < h < (y2 - y1) - clearance]


def main():
    ap = argparse.ArgumentParser(description="1:1 crop-vs-page QC sheets")
    ap.add_argument("--page", required=True, help="the original page image")
    ap.add_argument("--page-dir", required=True, help="crop_pages.py output dir for this stem")
    ap.add_argument("--out", required=True, help="directory for the QC sheets")
    ap.add_argument("--kinds", default="", help="comma list to filter (default: every box)")
    ap.add_argument("--per-sheet", type=int, default=12)
    ap.add_argument("--no-sheets", action="store_true",
                    help="run the row-straddle check only; write no images")
    args = ap.parse_args()

    crops_csv = os.path.join(args.page_dir, "crops.csv")
    if not os.path.isfile(crops_csv):
        raise SystemExit("no crops.csv in %s" % args.page_dir)
    page = cv2.imread(args.page, cv2.IMREAD_COLOR)
    if page is None:
        raise SystemExit("cannot read page image: %s" % args.page)

    snapped = {}
    snap_path = os.path.join(args.page_dir, "boxes_snapped.json")
    if os.path.isfile(snap_path):
        with open(snap_path, encoding="utf-8") as fh:
            for b in json.load(fh).get("boxes", []):
                snapped[b.get("id")] = b

    wanted = set(k.strip().lower() for k in args.kinds.split(",") if k.strip())
    rows = [r for r in read_rows(crops_csv) if r.get("id")]
    if wanted:
        rows = [r for r in rows if str(r.get("kind", "")).lower() in wanted]
    if not rows:
        raise SystemExit("no boxes to show (kinds=%r)" % args.kinds)

    # Row-straddle check: a crop that contains a printed row boundary carries part of the
    # neighbouring answer, so it must never reach the reader unnoticed.
    page_gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    rules_png = os.path.join(args.page_dir, "rules_h_clean.png")
    if not os.path.isfile(rules_png):
        rules_png = os.path.join(args.page_dir, "rules_h.png")
    rules_img = load_rules(rules_png) if os.path.isfile(rules_png) else None

    flagged = []
    for r in rows:
        try:
            box = [int(float(r[k])) for k in ("x1", "y1", "x2", "y2")]
        except (KeyError, TypeError, ValueError):
            continue
        hits = interior_lines(page_gray, box)
        if hits:
            flagged.append((r["id"], r.get("kind", "?"), box, hits))
    n_ans = sum(1 for bid, kind, _b, _h in flagged if str(kind).lower() == "answer")
    print("crops containing a printed row boundary: %d of %d (%d of them answer boxes)"
          % (len(flagged), len(rows), n_ans))
    for bid, kind, box, hits in flagged:
        print("   %-22s kind=%-9s box=%s line_y=%s" % (bid, kind, box, hits[:3]))
    if rules_img is not None:
        n_engine = 0
        for r in rows:
            try:
                box = [int(float(r[k])) for k in ("x1", "y1", "x2", "y2")]
            except (KeyError, TypeError, ValueError):
                continue
            if interior_rules(rules_img, box):
                n_engine += 1
        print("same check on the engine rule image (%s): %d of %d"
              % (os.path.basename(rules_png), n_engine, len(rows)))

    if args.no_sheets:
        return

    os.makedirs(args.out, exist_ok=True)
    stem = os.path.basename(os.path.normpath(args.page_dir))
    written = []
    for start in range(0, len(rows), args.per_sheet):
        chunk = rows[start:start + args.per_sheet]
        built = []
        for r in chunk:
            bid = r["id"]
            try:
                box = [int(float(r[k])) for k in ("x1", "y1", "x2", "y2")]
            except (KeyError, TypeError, ValueError):
                b = snapped.get(bid, {})
                box = [int(v) for v in b.get("box", b.get("bbox", [0, 0, 0, 0]))]
            crop_path = resolve_crop(args.page_dir, r.get("crop", ""))
            crop = cv2.imread(crop_path, cv2.IMREAD_COLOR) if crop_path else None
            if crop is None:
                raise SystemExit("crop unreadable for %s: %r" % (bid, crop_path))
            label = "%s  kind=%s  box=%s  crop=%dx%d" % (
                bid, r.get("kind", "?"), box, crop.shape[1], crop.shape[0])
            built.append(build_row(page, box, crop, label))
        width = max(b.shape[1] for b in built)
        sheet = np.full((sum(b.shape[0] + 8 for b in built), width, 3), 255, np.uint8)
        y = 0
        for b in built:
            sheet[y:y + b.shape[0], :b.shape[1]] = b
            y += b.shape[0] + 8
        out = os.path.join(args.out, "qc_%s_part%02d.png" % (stem, start // args.per_sheet + 1))
        cv2.imwrite(out, sheet)
        written.append((out, sheet.shape[1], sheet.shape[0], len(built)))
        print("wrote %s  %dx%d  %d box(es)" % (out, sheet.shape[1], sheet.shape[0], len(built)))

    print("%d sheet(s) for %d box(es) under %s" % (len(written), len(rows), args.out))


if __name__ == "__main__":
    main()
