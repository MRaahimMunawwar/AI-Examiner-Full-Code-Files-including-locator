#!/usr/bin/env python3
"""Self-test for the locator layer. No GPU, no key, no network.

    python selftest.py                 # synthesises a ruled form and runs everything
    python selftest.py page.jpg        # also runs it against a real scanned page

Exits non-zero on the first failure. The point is to validate the whole cloud loop -
relative coords -> pixel boxes -> snapped template -> C++ crop - before spending GPU
minutes on a real Qwen3-VL run. Set IMGPROC=/path/to/imgproc(.exe) to include the C++
engine; otherwise the Python-only checks still run.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from qwen_locator import boxes as B          # noqa: E402
from qwen_locator import rules as RL         # noqa: E402
from qwen_locator.cli import main as cli     # noqa: E402

FAILS = []
ROW_STEP = 271          # synthetic form geometry, see make_ruled_page


def check(name, cond, detail=""):
    print("%-46s %s%s" % (name, "ok" if cond else "FAIL", "" if cond else "  <- " + str(detail)))
    if not cond:
        FAILS.append(name)


def make_ruled_page(path, W=1600, H=2200, rows=7):
    """A blank ruled form: 8 horizontal rules, left/right borders and a question column."""
    from PIL import Image, ImageDraw
    im = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(im)
    step = (H - 300) // rows
    for i in range(rows + 1):
        y = 260 + i * step
        d.line([(40, y), (W - 40, y)], fill=0, width=3)
    for x in (40, W - 460, W - 40):
        d.line([(x, 260), (x, 260 + rows * step)], fill=0, width=3)
    im.save(path)
    return W, H


def detect_rules(page, tmp, tag):
    """Row/column rule positions, via imgproc morph when available, else straight from the page.

    The morph kernel has to be sized to the page: a horizontal rule is only "long" relative to the
    page width. ~6% of the axis keeps printed rules and drops handwriting strokes, which is what the
    documented len=201 (3112 px page) / len=121 (4152 px page) examples work out to.
    """
    from PIL import Image
    with Image.open(page) as im:
        W, H = im.size
    exe = _find_imgproc()
    if not exe:
        return (RL.load_rule_positions(page, axis="rows")[0],
                RL.load_rule_positions(page, axis="cols")[1])
    lengths = {"h": _odd(0.065 * W, 51), "v": _odd(0.029 * H, 51)}
    out = {}
    for ax, key in (("rows", "h"), ("cols", "v")):
        png = os.path.join(tmp, "%s_%s.png" % (key, tag))
        r = subprocess.run([exe, "--ops", "gray,morph_%s:len=%d" % (key, lengths[key]), page, png],
                           capture_output=True, text=True)
        check("imgproc morph_%s:len=%d" % (key, lengths[key]), r.returncode == 0, r.stderr[:200])
        out[ax] = png
    return (RL.load_rule_positions(out["rows"], axis="rows")[0],
            RL.load_rule_positions(out["cols"], axis="cols")[1])


def _odd(x, floor):
    n = max(floor, int(round(x)))
    return n if n % 2 else n + 1


def unit_checks():
    print("--- coordinate spaces ---")
    check("0..1000 relative -> pixels",
          B.rel_to_px([0, 0, 1000, 1000], 2000, 1000) == (0, 0, 2000, 1000))
    check("quarter/half maps proportionally",
          B.rel_to_px([250, 500, 750, 900], 2000, 1000) == (500, 500, 1500, 900))
    check("0..1 normalised still handled",
          B.rel_to_px([0.5, 0.25, 1.0, 1.0], 2000, 1000) == (1000, 250, 2000, 1000))
    check("absolute pixels pass through",
          B.rel_to_px([2000, 100, 3000, 2000], 4000, 3000) == (2000, 100, 3000, 2000))
    check("out-of-range clamped, never inverted",
          B.rel_to_px([-50, -10, 1200, 1100], 1000, 1000) == (0, 0, 1000, 1000))
    check("degenerate box repaired",
          B.rel_to_px([500, 500, 500, 500], 1000, 1000) == (500, 500, 501, 501))

    print("--- reply parsing ---")
    for name, txt in (("bare array", '[{"bbox_2d":[1,2,3,4],"label":"a"}]'),
                      ("fenced", '```json\n[{"bbox_2d":[1,2,3,4],"label":"a"}]\n```'),
                      ("prose-wrapped", 'Here you go:\n[{"bbox_2d":[1,2,3,4],"label":"a"}]\nHope that helps.'),
                      ("x/y/w/h", '[{"x":10,"y":20,"w":30,"h":40,"label":"a"}]'),
                      ("object root", '{"boxes":[{"bbox_2d":[1,2,3,4],"label":"a"}]}'),
                      ("string bbox", '[{"bbox_2d":"[10, 20, 300, 400]","kind":"answer"}]')):
        try:
            got = B.parse_vlm_json(txt)
            ok = len(got) == 1 and B.extract_box(got[0]) is not None
        except Exception as e:
            ok, got = False, repr(e)
        check("parse " + name, ok, got)
    try:
        B.parse_vlm_json("I cannot help with that.")
        check("refuses a reply with no boxes", False, "no BoxError raised")
    except B.BoxError:
        check("refuses a reply with no boxes", True)
    check("sub-8px boxes dropped",
          len(B.to_pixel_boxes([{"bbox_2d": [10, 10, 11, 30]},
                                {"bbox_2d": [10, 10, 500, 500]}], 1000, 1000)) == 1)

    print("--- ids and schema ---")
    ids = [B.make_id("Q 1/2 (a)", "p01", 1, "question"), B.make_id("a?b", "", 2, "answer")]
    check("ids stay in [A-Za-z0-9._-]", all(B._ID_BAD.sub("", i) == i for i in ids), ids)
    check("empty id gets a fallback", B.make_id("", "", 5, "") != "", repr(B.make_id("", "", 5, "")))
    dup = B.dedupe_ids([{"id": "same"}, {"id": "same"}, {"id": "same"}])
    check("duplicate ids made unique", len({d["id"] for d in dup}) == 3, [d["id"] for d in dup])
    bad = [{"id": "ok", "x1": 0, "y1": 0, "x2": 10, "y2": 10},
           {"id": "inv", "x1": 50, "y1": 0, "x2": 5, "y2": 10},
           {"id": "ok", "x1": 0, "y1": 0, "x2": 10, "y2": 10}]
    errs = B.check_cpp_schema(bad)
    check("checker catches inverted box", any("inverted" in e for e in errs), errs)
    check("checker catches duplicate id", any("duplicate" in e for e in errs), errs)


def rule_checks(tmp):
    """Synthetic form with a known geometry: exact expectations, plus the snapping maths."""
    print("--- printed-rule detection (synthetic form) ---")
    page = os.path.join(tmp, "form.png")
    make_ruled_page(page)
    rows, cols = detect_rules(page, tmp, "syn")
    check("found every horizontal rule", len(rows) == 8, "%d: %s" % (len(rows), rows))
    check("found every vertical divider", len(cols) >= 3, "%s" % cols)
    spac = [rows[i + 1] - rows[i] for i in range(len(rows) - 1)]
    check("rules monotonic, even spacing", bool(spac) and max(spac) - min(spac) < 8, spac)
    check("rule positions land on the drawn lines",
          all(abs(r - (260 + i * ROW_STEP)) <= 2 for i, r in enumerate(rows)), rows)

    loose = [{"id": "cell_a", "x1": 44, "y1": 264, "x2": 1136, "y2": 549, "kind": "answer"},
             {"id": "cell_b", "x1": 44, "y1": 553, "x2": 1136, "y2": 838, "kind": "answer"}]
    snapped, moved = RL.snap_boxes(loose, rows, cols, tol=30, x_tol=30)
    a = snapped[0]
    check("edges land exactly on rules",
          a["y1"] in rows and a["y2"] in rows and a["x1"] in cols and a["x2"] in cols, "%s %s" % (a, moved))
    check("snap records which edges moved", set(a["snapped"]) == {"top", "bottom", "left", "right"}, a["snapped"])
    check("snap leaves the input untouched", loose[0]["y1"] == 264)
    check("snap never inverts a box",
          all(s["x2"] > s["x1"] and s["y2"] > s["y1"] for s in snapped))
    check("no rules means no movement", RL.snap_boxes(loose, [], [], tol=30)[0][0]["y1"] == 264)
    both = RL.snap_boxes([{"id": "narrow", "x1": 1130, "y1": 300, "x2": 1150, "y2": 500}],
                         rows, [1140, 1141], tol=30, x_tol=30)[0][0]
    check("both edges never collapse onto one rule", both["x2"] > both["x1"], both)
    far = RL.snap_boxes(loose, [5000], [], tol=26)[0][0]
    check("a distant rule is not chased", far["y1"] == 264, far)

    nested = [{"id": "big", "x1": 0, "y1": 0, "x2": 1000, "y2": 1000, "kind": "answer"},
              {"id": "small", "x1": 10, "y1": 10, "x2": 500, "y2": 500, "kind": "answer"},
              {"id": "side", "x1": 1000, "y1": 0, "x2": 1600, "y2": 1000, "kind": "question"}]
    kept = [b["id"] for b in RL.enforce_order(nested, 0.85)]
    check("swallowed box dropped, neighbour kept", kept == ["big", "side"], kept)

    one = RL.vote_boxes([[{"id": "x", "x1": 0, "y1": 0, "x2": 100, "y2": 100}], []])[0]
    check("an empty pass is ignored, not fatal", len(one) == 1, one)
    voted, stats = RL.vote_boxes([[{"id": "x", "x1": 0, "y1": 0, "x2": 100, "y2": 100},
                                   {"id": "y", "x1": 0, "y1": 200, "x2": 100, "y2": 300}],
                                  [{"id": "x", "x1": 4, "y1": 0, "x2": 100, "y2": 100}]], keep_frac=0.5)
    check("two passes must agree to survive", [b["id"] for b in voted] == ["x"] and voted[0]["votes"] == 2, stats)
    check("agreement averages the edge", voted and voted[0]["x1"] == 2, voted)


def pipeline_checks(tmp, page, tag="", rows=5, vote=True):
    """propose -> boxes.json -> validate -> imgproc crop, on whichever page is in play."""
    print("--- full CLI pipeline, dryrun%s ---" % tag)
    from PIL import Image
    with Image.open(page) as im:
        W, H = im.size
    out = os.path.join(tmp, "qwen_out" + tag.replace(" ", "_"))
    argv = ["propose", page, "-o", out, "--backend", "dryrun", "--kinds", "question,answer",
            "--dry-rows", str(rows)]
    if vote:
        argv += ["--passes", "2", "--vote"]
    rc = cli(argv)
    d = os.path.join(out, os.path.splitext(os.path.basename(page))[0])
    check("propose exits 0", rc == 0, rc)
    raws = ["raw_pass0.txt", "raw_pass1.txt"] if vote else ["raw.txt"]
    for f in ["boxes.json", "overlay.png", "report.txt"] + raws:
        check("wrote " + f, os.path.exists(os.path.join(d, f)))
    doc = json.load(open(os.path.join(d, "boxes.json"), encoding="utf-8"))
    bx = doc["boxes"]
    check("boxes.json carries a boxes array", isinstance(bx, list) and len(bx) > 0, len(bx))
    check("one question and one answer per row", len(bx) == 2 * rows, "%d of %d" % (len(bx), 2 * rows))
    check("every box inside the page",
          all(0 <= b["x1"] < b["x2"] <= W and 0 <= b["y1"] < b["y2"] <= H for b in bx))
    check("ids unique and C++-safe",
          len({b["id"] for b in bx}) == len(bx) and all(B._ID_BAD.sub("", b["id"]) == b["id"] for b in bx))
    check("schema checker is clean", B.check_cpp_schema(bx) == [], B.check_cpp_schema(bx))
    check("meta records page size and backend",
          doc["meta"]["width"] == W and doc["meta"]["height"] == H
          and doc["meta"]["backend"] == "dryrun", doc.get("meta"))
    check("consensus voting recorded", all(b.get("votes") == 2 for b in bx) if vote else True)
    check("semantic keys survive in the crop file", all({"kind", "q", "label"} <= set(b) for b in bx))
    check("round-trip read_boxes matches", len(B.read_boxes(os.path.join(d, "boxes.json"))[0]) == len(bx))

    exe = _find_imgproc()
    if exe:
        crops = os.path.join(tmp, "crops" + tag.replace(" ", "_"))
        r = subprocess.run([exe, "--crop-boxes", os.path.join(d, "boxes.json"),
                            "--crop-out", crops, page], capture_output=True, text=True)
        got = set(os.listdir(crops)) if os.path.isdir(crops) else set()
        check("imgproc accepted the file", r.returncode == 0, r.stderr[:200])
        check("one crop per box, named after the id",
              got == {b["id"] + ".png" for b in bx}, "crops=%d boxes=%d" % (len(got), len(bx)))
        sizes = _crop_sizes(crops)
        check("crops non-empty and no bigger than the page",
              bool(sizes) and all(0 < w <= W and 0 < h <= H for w, h in sizes), sizes[:3])
    else:
        print("    skipped the imgproc crop run (set IMGPROC=/path/to/imgproc to include it)")

    check("validate exits 0", cli(["validate", os.path.join(d, "boxes.json"), "--page", page]) == 0)
    check("validate flags a too-small page",
          cli(["validate", os.path.join(d, "boxes.json"), "--width", "100", "--height", "100"]) == 1)

    if exe:
        st = "snap" + tag.replace(" ", "_")
        rows, cols = detect_rules(page, tmp, st)
        if len(rows) >= 2:
            dst = os.path.join(tmp, "snapped%s.json" % tag.replace(" ", "_"))
            argv = ["snap", os.path.join(d, "boxes.json"), "--page", page, "-o", dst,
                    "--hlines", os.path.join(tmp, "h_%s.png" % st)]
            if cols:
                argv += ["--vlines", os.path.join(tmp, "v_%s.png" % st)]
            rc = cli(argv)
            sb = json.load(open(dst, encoding="utf-8"))["boxes"]
            check("snap command exits 0", rc == 0, rc)
            check("snapped tops sit on rules",
                  all(b["y1"] in rows for b in sb if b.get("snapped") and "top" in b["snapped"]),
                  [b["y1"] for b in sb][:6])
            check("snapping preserved the box count", len(sb) == len(bx), "%d vs %d" % (len(sb), len(bx)))
            check("snap output still C++-valid", B.check_cpp_schema(sb) == [], B.check_cpp_schema(sb))
        else:
            print("    skipped the snap run (only %d rules detected)" % len(rows))
    check("refuses to write into the graded dataset",
          _guard_refuses(os.path.join(tmp, "Mid-2 Full-Row Crops", "x.json"))
          and _guard_refuses("Anonymous 01/boxes.json"))


def _rows_of(image, path):
    image.save(path)
    return RL.load_rule_positions(path, axis="rows")[0]


def deskew_hint(page, tmp):
    """Coarse rotation sweep, reported as information rather than a pass/fail.

    A printed rule is only detectable while it is genuinely horizontal: 1 degree of skew drags a
    3000 px rule across ~50 scan lines and the morph output smears it. If rotating the page finds
    many more rules, that page must be warped or deskewed before any template is approved.
    """
    from PIL import Image
    probe = os.path.join(tmp, "rot_probe.png")
    with Image.open(page) as im:
        im = im.convert("L")
        s = 1400.0 / max(im.size)
        if s < 1:
            im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
        centre = (im.width / 2.0, im.height / 2.0)
        found = {}
        for a in (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0):
            rot = im.rotate(a, resample=Image.BILINEAR, center=centre, fillcolor=255) if a else im
            found[a] = len(_rows_of(rot, probe))
    os.remove(probe)
    straight, best = found[0.0], max(found, key=lambda a: (found[a], -abs(a)))
    print("    rotation sweep (deg:rules): " + "  ".join("%+0.1f:%d" % kv for kv in found.items()))
    if found[best] > straight + 2:
        print("    deskew hint: %d rules as-is, %d at %+0.1f deg - warp this page before snapping"
              % (straight, found[best], best))
    return found


def real_page_checks(tmp, src):
    print("--- real page ---")
    from PIL import Image
    page = os.path.join(tmp, "real.jpg")
    shutil.copy(src, page)
    with Image.open(page) as im:
        _W, H = im.size
    rows, cols = detect_rules(page, tmp, "real")
    check("real page: rules monotonic", all(rows[i] < rows[i + 1] for i in range(len(rows) - 1)), rows)
    check("real page: rules inside the image",
          all(0 <= r <= H for r in rows) and all(0 <= c <= _W for c in cols), "%d/%d" % (_W, H))
    print("    %d horizontal rules, %d vertical dividers" % (len(rows), len(cols)))
    if len(rows) < 6:
        deskew_hint(page, tmp)
    pipeline_checks(tmp, page, tag=" real", rows=8)


def _crop_sizes(crops):
    from PIL import Image
    out = []
    for f in sorted(os.listdir(crops)):
        with Image.open(os.path.join(crops, f)) as im:
            out.append(im.size)
    return out


def _guard_refuses(path):
    """True when the CLI refuses to write there (a protected dataset directory)."""
    from qwen_locator import cli as _cli
    try:
        _cli._guard(path)
        return False
    except SystemExit:
        return True


def _find_imgproc():
    for c in (os.environ.get("IMGPROC"),
              os.path.join(HERE, "..", "build-msvc", "imgproc.exe"),
              os.path.join(HERE, "..", "build", "imgproc"),
              os.path.join(HERE, "imgproc.exe")):
        if c and os.path.exists(c):
            return c
    return shutil.which("imgproc") or shutil.which("imgproc.exe")


def main():
    args = sys.argv[1:]
    real = None
    for a in args:
        if os.path.exists(a):
            real = os.path.abspath(a)
        elif not a.startswith("-"):
            sys.exit("page image not found: %s" % a)
    tmp = tempfile.mkdtemp(prefix="qwen_locator_selftest_")
    print("scratch:", tmp)
    print("imgproc:", _find_imgproc() or "not found (Python-only checks)")
    try:
        unit_checks()
        rule_checks(tmp)
        pipeline_checks(tmp, os.path.join(tmp, "form.png"))
        if real:
            real_page_checks(tmp, real)
    finally:
        if not FAILS:
            shutil.rmtree(tmp, ignore_errors=True)
    print("\n%d check(s) failed%s" % (len(FAILS), ":\n  - " + "\n  - ".join(FAILS) if FAILS else ""))
    if FAILS:
        print("outputs left in", tmp)
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
