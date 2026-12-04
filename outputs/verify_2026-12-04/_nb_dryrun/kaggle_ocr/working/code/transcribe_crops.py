# -*- coding: utf-8 -*-
"""Transcribe engine crops with the fine-tuned LoRA reader.

    python transcribe_crops.py --crops-root <dir> --out <dir> [--adapter models/lora_adapter]

`<crops-root>` is the directory produced by FYP/locator_engine/crop_pages.py, i.e. it contains
`<stem>/crops.csv` + `<stem>/crops/*.png` for every page. One `transcriptions_<stem>.csv` is written
per page, with the columns `box_id,kind,q,crop,transcription` - exactly what
end_to_end_exam_pipeline.py --transcriptions expects.

This runs where the base weights exist (Kaggle, Qwen/Qwen2-VL-2B-Instruct + models/lora_adapter).
It never invents text: an unreadable crop yields the literal string the model produced, and a
missing file is an error, not a placeholder.

`--resume` skips every box already present in the output CSV, so a session that hits the GPU
limit can be continued without redoing the work. Rows are flushed after every crop.
"""
import argparse
import csv
import os
import sys
import time
from typing import Dict, List


def find_pages(crops_root: str) -> List[str]:
    out = []
    for root, dirs, files in os.walk(crops_root):
        if "crops.csv" in files:
            out.append(root)
    return sorted(out)


def read_rows(crops_csv: str) -> List[Dict[str, str]]:
    with open(crops_csv, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def resolve_crop(page_dir: str, rel: str) -> str:
    """crop_pages.py writes Windows-style 'crops\\<id>.png'; Kaggle is Linux, so normalize."""
    rel = (rel or "").strip().replace("\\", "/").lstrip("/")
    if not rel:
        return ""
    cand = os.path.join(page_dir, *rel.split("/"))
    if os.path.isfile(cand):
        return cand
    alt = os.path.join(page_dir, "crops", os.path.basename(rel))
    return alt if os.path.isfile(alt) else cand


def existing(out_csv: str) -> Dict[str, str]:
    if not os.path.isfile(out_csv):
        return {}
    with open(out_csv, newline="", encoding="utf-8-sig") as fh:
        return {r["box_id"]: r.get("transcription", "") for r in csv.DictReader(fh) if r.get("box_id")}


def main():
    ap = argparse.ArgumentParser(description="Transcribe engine crops with the LoRA reader")
    ap.add_argument("--crops-root", required=True, help="dir containing <stem>/crops.csv")
    ap.add_argument("--out", required=True, help="output dir for transcriptions_<stem>.csv")
    ap.add_argument("--adapter", default=os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "models", "lora_adapter"))
    ap.add_argument("--base", default="Qwen/Qwen2-VL-2B-Instruct")
    ap.add_argument("--kinds", default="answer", help="comma list of box kinds to transcribe")
    ap.add_argument("--page", default=None, help="only this page stem")
    ap.add_argument("--resume", action="store_true", help="skip boxes already in the output CSV")
    ap.add_argument("--limit", type=int, default=0, help="stop after N crops (0 = no limit)")
    args = ap.parse_args()

    pages = find_pages(args.crops_root)
    if args.page:
        pages = [p for p in pages if os.path.basename(p) == args.page]
    if not pages:
        sys.exit("no <stem>/crops.csv found under %s" % args.crops_root)

    kinds = set(k.strip().lower() for k in args.kinds.split(",") if k.strip())
    todo = []
    for page_dir in pages:
        stem = os.path.basename(page_dir)
        out_csv = os.path.join(args.out, "transcriptions_%s.csv" % stem)
        done = existing(out_csv) if args.resume else {}
        rows = [r for r in read_rows(os.path.join(page_dir, "crops.csv"))
                if str(r.get("kind", "")).lower() in kinds and r.get("id")]
        pending = [r for r in rows if r["id"] not in done]
        todo.append((stem, page_dir, out_csv, rows, pending))
        print("%-30s %3d box(es) of kind %s, %d pending"
              % (stem, len(rows), sorted(kinds), len(pending)))

    total_pending = sum(len(t[4]) for t in todo)
    if total_pending == 0:
        print("nothing to do")
        return 0

    if not os.path.isdir(args.adapter):
        sys.exit("adapter dir not found: %s" % args.adapter)

    from inference_adapter import load_model_and_processor, transcribe_image
    model, processor, device = load_model_and_processor(adapter_dir=args.adapter,
                                                       base_model_id=args.base)

    os.makedirs(args.out, exist_ok=True)
    n = 0
    for stem, page_dir, out_csv, rows, pending in todo:
        if not pending:
            continue
        header = ["box_id", "kind", "q", "crop", "transcription"]
        write_header = not os.path.isfile(out_csv)
        # Append with plain utf-8 when the file already exists: the utf-8-sig codec emits its BOM on
        # the first write no matter where the stream starts, which would drop a stray U+FEFF into
        # the first resumed row's box_id.
        fh = open(out_csv, "a", newline="", encoding="utf-8-sig" if write_header else "utf-8")
        try:
            w = csv.writer(fh)
            if write_header:
                w.writerow(header)
            for r in pending:
                crop_path = resolve_crop(page_dir, r.get("crop", ""))
                if not crop_path or not os.path.isfile(crop_path):
                    raise FileNotFoundError("crop missing for %s: %r" % (r["id"], r.get("crop", "")))
                t0 = time.time()
                text = transcribe_image(model, processor, device, crop_path)
                w.writerow([r["id"], r.get("kind", ""), r.get("q", ""), r.get("crop", ""), text])
                fh.flush()
                n += 1
                print("[%d] %-24s %-14s %5.1fs  %r"
                      % (n, stem, r["id"], time.time() - t0, text[:70]), flush=True)
                if args.limit and n >= args.limit:
                    print("stopping after %d crop(s) (--limit)" % n)
                    return 0
        finally:
            fh.close()
    print("wrote %d transcription(s) under %s" % (n, args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
