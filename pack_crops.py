# -*- coding: utf-8 -*-
"""Pack a crop_pages.py run into the zip the Kaggle OCR notebook expects.

    python pack_crops.py --run outputs\\run_<date> --out ocr_bundle.zip

The OCR notebook wants a zip whose root holds `<stem>/crops.csv` + `<stem>/crops/*.png`, byte for
byte. Zipping the right directory level by hand is easy to get wrong, and nothing stops a page
that crop_pages.py FLAGGED from being uploaded - the reader would then transcribe crops that carry
part of the neighbouring answer, without complaint.

So this refuses, loudly, every run that should not reach the reader:

  * a page whose batch_log status is FLAGGED (a crop containing a printed row boundary, or answer
    crops that are all blank paper) - `--allow-flagged` overrides, and the zip then says so;
  * a page whose status is anything other than OK / NO_RULES / FLAGGED (BAD_BOXES, NO_BOXES);
  * a page where the engine did not report `identical=true` - seq and OpenMP crops differ, so the
    parallel path is not proven for that page;
  * a page with no crops.csv, no answer-kind crop, or a crop file that does not exist on disk.

Nothing is written outside --out. The dataset is never touched, and no crop is re-encoded.
"""
import argparse
import csv
import io
import os
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
CLOUD = os.path.join(HERE, "cloud")
if CLOUD not in sys.path:
    sys.path.insert(0, CLOUD)

from qwen_locator.cli import _guard  # noqa: E402

GOOD_STATUS = ("OK", "NO_RULES")
IMAGE_EXT = ".png"


def resolve_crop(page_dir, rel):
    """crop_pages.py writes Windows-style 'crops\\<id>.png'; normalise before joining."""
    rel = (rel or "").strip().replace("\\", "/").lstrip("/")
    if not rel:
        return ""
    return os.path.join(page_dir, *rel.split("/"))


def read_log(run):
    path = os.path.join(run, "batch_log.csv")
    if not os.path.isfile(path):
        sys.exit("no batch_log.csv in %s - that is not a crop_pages.py output directory" % run)
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def main(argv=None):
    ap = argparse.ArgumentParser(description="pack a crop_pages.py run for the Kaggle OCR notebook")
    ap.add_argument("--run", required=True, help="the --out directory crop_pages.py wrote")
    ap.add_argument("--out", required=True, help="zip to write")
    ap.add_argument("--stems", default="", help="comma-separated stems to include (default: all)")
    ap.add_argument("--allow-flagged", action="store_true",
                    help="pack FLAGGED pages anyway; the reader will see contaminated crops")
    args = ap.parse_args(argv)

    _guard(args.out)
    rows = read_log(args.run)
    if not rows:
        sys.exit("batch_log.csv in %s has no rows" % args.run)

    wanted = [s.strip() for s in args.stems.split(",") if s.strip()]
    if wanted:
        known = set(r.get("stem", "") for r in rows)
        unknown = [s for s in wanted if s not in known]
        if unknown:
            sys.exit("no batch_log row for: %s" % ", ".join(unknown))
        rows = [r for r in rows if r.get("stem", "") in wanted]

    problems, packed = [], []
    for row in rows:
        stem = row.get("stem", "")
        page_dir = os.path.join(args.run, stem)
        status = row.get("status", "")
        if status == "FLAGGED" and not args.allow_flagged:
            problems.append("%s: FLAGGED (%s) - pass --allow-flagged to pack it anyway"
                            % (stem, row.get("flags", "") or "see batch_log.csv"))
            continue
        if status not in GOOD_STATUS + ("FLAGGED",):
            problems.append("%s: status %r is not a croppable page (%s)"
                            % (stem, status, row.get("stderr_tail", "")[:120]))
            continue
        if str(row.get("identical", "")).lower() != "true":
            problems.append("%s: identical=%r - the engine did not prove seq == omp for this page"
                            % (stem, row.get("identical")))
            continue
        crops_csv = os.path.join(page_dir, "crops.csv")
        if not os.path.isfile(crops_csv):
            problems.append("%s: no crops.csv under %s" % (stem, page_dir))
            continue
        with open(crops_csv, newline="", encoding="utf-8-sig") as fh:
            crop_rows = list(csv.DictReader(fh))
        if not crop_rows:
            problems.append("%s: crops.csv has no rows" % stem)
            continue
        n_answer = sum(1 for r in crop_rows if str(r.get("kind", "")).lower() == "answer")
        if not n_answer:
            problems.append("%s: no answer-kind crop - there is nothing to transcribe" % stem)
            continue
        missing = [r.get("crop", "") for r in crop_rows
                   if not os.path.isfile(resolve_crop(page_dir, r.get("crop", "")))]
        if missing:
            problems.append("%s: %d crop file(s) named in crops.csv do not exist, e.g. %s"
                            % (stem, len(missing), missing[:3]))
            continue
        packed.append((stem, page_dir, crop_rows, row, n_answer))

    print("run    : %s" % args.run)
    print("rows   : %d" % len(rows))
    print("")
    for stem, page_dir, crop_rows, row, n_answer in packed:
        print("  %-32s %3d crop(s), %3d answer  status=%s%s"
              % (stem, len(crop_rows), n_answer, row.get("status", ""),
                 "  FLAGS: %s" % row.get("flags", "") if row.get("flags") else ""))
    if problems:
        print("")
        print("REFUSED - nothing was packed:")
        for p in problems:
            print("  - " + p)
        print("")
        print("Fix the page (re-run the locator / crop pass) or exclude it with --stems.")
        return 1
    if not packed:
        print("")
        print("REFUSED: no page passed the checks.")
        return 1

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    n_files = 0
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as zf:
        for stem, page_dir, crop_rows, row, _n in packed:
            zf.write(os.path.join(page_dir, "crops.csv"), "%s/crops.csv" % stem)
            n_files += 1
            seen = set()
            for r in crop_rows:
                rel = (r.get("crop", "") or "").strip().replace("\\", "/").lstrip("/")
                if not rel or rel in seen:
                    continue
                seen.add(rel)
                zf.write(os.path.join(page_dir, *rel.split("/")), "%s/%s" % (stem, rel))
                n_files += 1
            snapped = os.path.join(page_dir, "boxes_snapped.json")
            if os.path.isfile(snapped):
                zf.write(snapped, "%s/boxes_snapped.json" % stem)
                n_files += 1
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["stem", "status", "identical", "n_crops", "n_answer", "flags"])
        for stem, _pd, crop_rows, row, n_answer in packed:
            w.writerow([stem, row.get("status", ""), row.get("identical", ""),
                        len(crop_rows), n_answer, row.get("flags", "")])
        zf.writestr("_pack_manifest.csv", buf.getvalue())
        n_files += 1

    print("")
    print("wrote %s (%d bytes, %d file(s), %d page(s))"
          % (args.out, os.path.getsize(args.out), n_files, len(packed)))
    print("Upload that zip as a Kaggle dataset, then run qwen_ocr_kaggle.ipynb.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
