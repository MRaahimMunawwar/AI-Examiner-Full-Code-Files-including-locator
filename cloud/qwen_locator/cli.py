"""CLI for the Qwen3-VL locator layer.

    python -m qwen_locator propose  page.jpg -o out/ --backend dryrun
    python -m qwen_locator snap     out/page/boxes.json --hlines page_hlines.png --vlines page_vlines.png
    python -m qwen_locator validate out/page/boxes.json --page page.jpg
    python -m qwen_locator render   out/page/boxes.json --page page.jpg -o out/page/overlay.png

`propose` writes one directory per page: raw.txt (exact model reply), boxes.json (C++ schema),
overlay.png, report.txt. That split matters - the raw reply is the only way to audit a bad box.
"""
import argparse
import json
import os
import sys
import time
import traceback
import zipfile

from . import boxes as B
from . import backends as BK
from . import render as R
from . import rules as RL
from .prompt import build_prompt

# Writing into the graded dataset is a separate, deliberate act - not a side effect of a QC run.
PROTECTED = (os.path.normcase("Mid-2 Full-Row Crops"), os.path.normcase("Anonymous 01"))


def _guard(path):
    n = os.path.normcase(os.path.abspath(path))
    for bad in PROTECTED:
        if bad in n:
            sys.exit("REFUSED: %s resolves inside a protected dataset directory (%s).\n"
                     "Templates belong in an out/ dir you then feed to imgproc explicitly." % (path, bad))


def _pages(args):
    if os.path.isdir(args.page):
        exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
        return [os.path.join(args.page, f) for f in sorted(os.listdir(args.page))
                if f.lower().endswith(exts)]
    if not os.path.exists(args.page):
        sys.exit("page image not found: %s" % args.page)
    return [args.page]


def _make_backend(args):
    kw = {"max_side": args.max_side, "quality": args.quality}
    if args.backend == "hf":
        kw.update(model=args.model, dtype=args.dtype, max_new_tokens=args.max_tokens)
        if args.device:
            kw["device"] = args.device
    elif args.backend == "api":
        kw.update(model=args.model, base_url=args.base_url, max_tokens=args.max_tokens)
        if args.api_key_env:
            kw["api_key_env"] = args.api_key_env
        if os.environ.get("QWEN_API_KEY") or os.environ.get("DASHSCOPE_API_KEY") \
                or os.environ.get("OPENAI_API_KEY") or os.environ.get("CF_API_TOKEN"):
            kw["api_key"] = None
    else:
        kw.update(replay=args.replay, rows=args.dry_rows)
    return BK.make_backend(args.backend, **kw)


def _stem(page):
    return os.path.splitext(os.path.basename(page))[0]


def _already_done(args, page):
    """--resume: a page whose boxes.json is already on disk is not asked again.

    Only boxes.json counts as done. A page that failed leaves error.txt / raw_passN.txt but no
    boxes.json, so it is retried on the next session instead of being silently skipped forever.
    """
    return bool(args.resume) and os.path.isfile(os.path.join(args.out, _stem(page), "boxes.json"))


def cmd_propose(args):
    _guard(args.out)
    pages = _pages(args)
    if not pages:
        sys.exit("no page images found at %s" % args.page)
    pending = [p for p in pages if not _already_done(args, p)]
    if not pending:
        # Nothing to run: do not pay for loading a 4B model just to skip every page.
        print("nothing to do: all %d page(s) already have boxes.json (--resume)" % len(pages))
        if args.zip:
            _zip(args.out, args.zip)
            print("bundle: %s" % args.zip)
        return
    be = _make_backend(args)
    prompt = build_prompt(args.notes or "")
    if args.hlines and not os.path.exists(args.hlines):
        sys.exit("--hlines file missing: %s" % args.hlines)
    if args.vlines and not os.path.exists(args.vlines):
        sys.exit("--vlines file missing: %s" % args.vlines)
    total = 0
    skipped = 0
    for idx, page in enumerate(pages, 1):
        stem = _stem(page)
        outdir = os.path.join(args.out, stem)
        if _already_done(args, page):
            skipped += 1
            print("[%d/%d] %s: boxes.json already exists, skipping (--resume)" % (idx, len(pages), stem),
                  flush=True)
            continue
        os.makedirs(outdir, exist_ok=True)
        W, H = be.size(page)
        passes = []
        t0 = time.time()
        for p in range(args.passes):
            try:
                raw = be.ask(page, prompt)
            except Exception as e:
                print("[%d/%d] %s: FAILED - %s" % (idx, len(pages), stem, e), flush=True)
                with open(os.path.join(outdir, "error.txt"), "w", encoding="utf-8") as fh:
                    # str(e) can be empty; the traceback is what actually names the failure
                    fh.write(traceback.format_exc())
                break
            with open(os.path.join(outdir, "raw_pass%d.txt" % p if args.passes > 1
                                   else "raw.txt"), "w", encoding="utf-8") as fh:
                fh.write(raw)
            try:
                items = B.parse_vlm_json(raw)
            except B.BoxError as e:
                print("[%d/%d] %s: unparseable reply (%s)" % (idx, len(pages), stem, e), flush=True)
                continue
            passes.append(B.to_pixel_boxes(items, W, H, page=stem if args.ids_include_page else ""))
            for pi, pr in enumerate(passes[-1]):
                pr.setdefault("pass", p)
        if not passes:
            continue
        if len(passes) > 1 and args.vote:
            final, stats = RL.vote_boxes(passes, iou_thresh=args.vote_iou, keep_frac=args.vote_keep)
        elif passes:
            final = passes[0]
            stats = {"passes": 1, "kept": len(final), "dropped": 0}
        else:
            final, stats = [], {"passes": 0, "kept": 0, "dropped": 0}
        if args.kinds:
            wanted = set(args.kinds.split(","))
            final = [b for b in final if b.get("kind") in wanted]
        snapd = {}
        if args.hlines or args.vlines:
            rows, cols = [], []
            if args.hlines:
                rows, _ = RL.load_rule_positions(args.hlines, fg=args.rule_fg,
                                                 min_span=args.rule_span, axis="rows")
            if args.vlines:
                _, cols = RL.load_rule_positions(args.vlines, fg=args.rule_fg,
                                                 min_span=args.col_span, axis="cols")
            final, snapd = RL.snap_boxes(final, rows, cols, tol=args.snap_tol, x_tol=args.snap_xtol)
            stats["rules"] = {"h": len(rows), "v": len(cols), "moved": snapd}
        final = RL.enforce_order(final, args.drop_contained)
        B.write_cpp_boxes(os.path.join(outdir, "boxes.json"), final,
                          meta={"page": page, "width": W, "height": H, "backend": be.name,
                                "model": getattr(be, "model_id", "dryrun"), "passes": len(passes),
                                "stats": stats, "seconds": round(time.time() - t0, 1),
                                "coord_space": "pixels, x1y1 exclusive x2y2"})
        R.overlay(page, final, os.path.join(outdir, "overlay.png"))
        R.save_report(os.path.join(outdir, "report.txt"), final, W, H,
                      extra="backend=%s model=%s passes=%d stats=%s"
                            % (be.name, getattr(be, "model_id", "dryrun"), len(passes),
                               json.dumps(stats)))
        total += len(final)
        print("[%d/%d] %s: %d boxes (%.1fs) -> %s"
              % (idx, len(pages), stem, len(final), time.time() - t0, outdir), flush=True)
        if args.sleep:
            time.sleep(args.sleep)
    print("wrote %d boxes across %d page(s) under %s" % (total, len(pages) - skipped, args.out))
    if skipped:
        print("%d page(s) skipped by --resume" % skipped)
    if args.zip:
        _zip(args.out, args.zip)
        print("bundle: %s" % args.zip)


def cmd_snap(args):
    _guard(args.out or args.inplace or "snap")
    boxes, meta = B.read_boxes(args.boxes)
    W, H = _page_size(args, meta)
    rows, cols = [], []
    if args.hlines:
        rows, _ = RL.load_rule_positions(args.hlines, fg=args.rule_fg,
                                         min_span=args.rule_span, axis="rows")
    if args.vlines:
        _, cols = RL.load_rule_positions(args.vlines, fg=args.rule_fg,
                                         min_span=args.col_span, axis="cols")
    if not rows and not cols:
        sys.exit("give --hlines and/or --vlines, otherwise there is nothing to snap to")
    final, moved = RL.snap_boxes(boxes, rows, cols, tol=args.snap_tol, x_tol=args.snap_xtol,
                                 shrink=args.shrink)
    out = args.out or args.boxes
    _guard(out)
    B.write_cpp_boxes(out, final, meta={**(meta or {}), "snapped": {"rules": {"h": len(rows), "v": len(cols)},
                                                                    "moved": moved}})
    print("rules: %d horizontal, %d vertical | edges moved: %s" % (len(rows), len(cols), moved))
    print("-> %s" % out)
    if args.overlay:
        R.overlay(args.page or out, final, args.overlay, rules={"rows": rows, "cols": cols})
        print("overlay -> %s" % args.overlay)


def cmd_validate(args):
    boxes, meta = B.read_boxes(args.boxes)
    W = args.width or (meta or {}).get("width")
    H = args.height or (meta or {}).get("height")
    if args.page:
        from PIL import Image
        with Image.open(args.page) as im:
            W, H = im.size
    errors = B.check_cpp_schema(boxes)
    if W and H:
        for b in boxes:
            if b["x2"] > W or b["y2"] > H or b["x1"] < 0 or b["y1"] < 0:
                errors.append("box '%s' lies outside the %dx%d image" % (b["id"], W, H))
    print(R.summary(boxes, W or 0, H or 0))
    if errors:
        print("\n%d PROBLEM(S):" % len(errors))
        for e in errors:
            print("  - " + e)
        return 1
    print("\nOK: imgproc.exe will accept this file")
    if args.crop_cmd:
        print("run:\n  %s" % args.crop_cmd)
    return 0


def cmd_render(args):
    boxes, _meta = B.read_boxes(args.boxes)
    size = R.overlay(args.page, boxes, args.out)
    print("overlay %dx%d -> %s (%d boxes)" % (size[0], size[1], args.out, len(boxes)))


def cmd_package(args):
    _zip(args.dir, args.out)
    print("-> %s" % args.out)


def _zip(src_dir, out_path):
    _guard(out_path)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _dirs, files in os.walk(src_dir):
            for f in files:
                p = os.path.join(root, f)
                zf.write(p, os.path.relpath(p, src_dir))


def _page_size(args, meta):
    if args.page:
        from PIL import Image
        with Image.open(args.page) as im:
            return im.size
    if meta and meta.get("width"):
        return int(meta["width"]), int(meta["height"])
    sys.exit("cannot tell the page size: pass --page PAGE.jpg or --width/--height")


def build_parser():
    ap = argparse.ArgumentParser(prog="qwen_locator",
                                 description="Qwen3-VL semantic locator -> boxes JSON for the C++ crop engine")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("propose", help="ask Qwen3-VL for question/answer regions")
    p.add_argument("page", help="one page image, or a folder of them")
    p.add_argument("-o", "--out", default="qwen_out", help="output directory")
    p.add_argument("--backend", choices=["hf", "api", "dryrun"], default="hf")
    p.add_argument("--model", default=None, help="HF repo id (hf) or model name (api)")
    p.add_argument("--base-url", default=None, help="OpenAI-compatible base URL for --backend api")
    p.add_argument("--api-key-env", default=None, help="name of the env var holding the key")
    p.add_argument("--device", default=None, help="pin the device for --backend hf, e.g. cuda:0")
    p.add_argument("--dtype", default="auto")
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--max-side", type=int, default=1568, help="longest image side sent to the model (0 = native)")
    p.add_argument("--quality", type=int, default=90)
    p.add_argument("--passes", type=int, default=1, help="independent proposals to sample, for --vote")
    p.add_argument("--vote", action="store_true", help="consensus-merge the passes")
    p.add_argument("--vote-iou", type=float, default=0.5)
    p.add_argument("--vote-keep", type=float, default=0.5,
                   help="a box must appear in more than this fraction of passes (2 passes + 0.5 = both)")
    p.add_argument("--kinds", default=None, help="keep only these kinds, e.g. answer or question,answer")
    p.add_argument("--hlines", default=None, help="imgproc horizontal-rule image to snap onto")
    p.add_argument("--vlines", default=None, help="imgproc vertical-rule image to snap onto")
    p.add_argument("--rule-fg", choices=["auto", "white", "black"], default="auto")
    p.add_argument("--rule-span", type=float, default=0.35,
                   help="min fraction of page width a horizontal rule must cover")
    p.add_argument("--col-span", type=float, default=0.06,
                   help="min fraction of page height a vertical divider must cover")
    p.add_argument("--snap-tol", type=int, default=26, help="px: how far an edge may travel to reach a rule")
    p.add_argument("--snap-xtol", type=int, default=40)
    p.add_argument("--drop-contained", type=float, default=0.85,
                   help="fraction of a smaller box that must sit inside a bigger one to drop it")
    p.add_argument("--notes", default=None, help="extra instructions appended to the prompt for this paper type")
    p.add_argument("--replay", default=None, help="dryrun: file or folder of saved model replies")
    p.add_argument("--dry-rows", type=int, default=6)
    p.add_argument("--sleep", type=float, default=0.0, help="seconds between pages (rate limits)")
    p.add_argument("--ids-include-page", action="store_true", help="prefix crop ids with the page stem")
    p.add_argument("--resume", action="store_true",
                   help="skip pages that already have <out>/<stem>/boxes.json, so a session that "
                        "runs out of GPU time can be continued without redoing finished pages")
    p.add_argument("--zip", default=None, help="also bundle the output dir into this zip")
    p.set_defaults(func=cmd_propose)

    s = sub.add_parser("snap", help="re-snap an existing boxes.json onto printed rules")
    s.add_argument("boxes")
    s.add_argument("--hlines", default=None)
    s.add_argument("--vlines", default=None)
    s.add_argument("--page", default=None, help="original page, for size and overlay")
    s.add_argument("--rule-fg", choices=["auto", "white", "black"], default="auto")
    s.add_argument("--rule-span", type=float, default=0.35,
                   help="min fraction of page width a horizontal rule must cover")
    s.add_argument("--col-span", type=float, default=0.06,
                   help="min fraction of page height a vertical divider must cover")
    s.add_argument("--snap-tol", type=int, default=26)
    s.add_argument("--snap-xtol", type=int, default=40)
    s.add_argument("--shrink", type=int, default=0, help="pull every edge inward by N px after snapping")
    s.add_argument("-o", "--out", default=None)
    s.add_argument("--inplace", action="store_true")
    s.add_argument("--overlay", default=None)
    s.set_defaults(func=cmd_snap)

    v = sub.add_parser("validate", help="check a boxes.json the way the C++ parser will")
    v.add_argument("boxes")
    v.add_argument("--page", default=None)
    v.add_argument("--width", type=int, default=None)
    v.add_argument("--height", type=int, default=None)
    v.add_argument("--crop-cmd", default=None, help="print the imgproc command to run")
    v.set_defaults(func=cmd_validate)

    r = sub.add_parser("render", help="redraw an overlay from an edited boxes.json")
    r.add_argument("boxes")
    r.add_argument("--page", required=True)
    r.add_argument("-o", "--out", required=True)
    r.set_defaults(func=cmd_render)

    z = sub.add_parser("package", help="zip an output dir so it survives a Colab disconnect")
    z.add_argument("dir")
    z.add_argument("-o", "--out", default="qwen_out.zip")
    z.set_defaults(func=cmd_package)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return args.func(args) or 0
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    except (B.BoxError, BK.BackendError, IOError) as e:
        print("error: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
