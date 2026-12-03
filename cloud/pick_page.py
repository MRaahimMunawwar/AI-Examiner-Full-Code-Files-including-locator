"""Pick one exam page with a button, get its box values back.

Colab shows an upload button; anywhere else a file dialog opens. Values come from the
VLM when a backend is requested and available (--vlm), otherwise from the printed
rule grid detected on the page itself - which needs no model and no key.

    python pick_page.py                 # button
    python pick_page.py page.jpg        # no button, same pipeline
    python pick_page.py --vlm           # Colab/GPU: ask Qwen3-VL instead of the grid
"""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from PIL import Image

from qwen_locator import boxes as B
from qwen_locator import render
from qwen_locator import rules as R


def pick_image():
    """The button. Colab: upload widget. Elsewhere: native file dialog."""
    try:
        from google.colab import files
        up = files.upload()
        if not up:
            raise SystemExit("nothing uploaded")
        name = next(iter(up))
        dst = os.path.join("/content", "picked_" + name)
        with open(dst, "wb") as fh:
            fh.write(up[name])
        print("uploaded:", dst)
        return dst
    except ImportError:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        path = filedialog.askopenfilename(
            title="Pick one exam page",
            filetypes=[("images", "*.jpg *.jpeg *.png *.bmp"), ("all", "*.*")])
        root.destroy()
        if not path:
            raise SystemExit("no page picked")
        return path


def _morph_open_dark(a, axis, L):
    """Grayscale opening of the dark ink set: max-filter then min-filter along `axis`."""
    half = L // 2
    pad = [(half, half) if k == axis else (0, 0) for k in range(a.ndim)]

    def slide(p, op):
        acc = None
        for s in range(L):
            sl = [slice(None)] * a.ndim
            sl[axis] = slice(s, s + a.shape[axis])
            win = p[tuple(sl)]
            acc = win if acc is None else op(acc, win)
        return acc

    return slide(np.pad(slide(np.pad(a, pad, mode="edge"), np.maximum), pad, mode="edge"),
                 np.minimum)


def _find_imgproc():
    import shutil
    for cand in (os.environ.get("IMGPROC"),
                 os.path.join(HERE, "..", "build-msvc", "imgproc.exe"),
                 os.path.join(HERE, "..", "build", "imgproc")):
        if cand and os.path.exists(cand):
            return cand
    return shutil.which("imgproc") or shutil.which("imgproc.exe")


def detect_grid(page):
    """(row_ys, col_xs) in page pixels, via imgproc when present else numpy at 1400px."""
    exe = _find_imgproc()
    with Image.open(page) as im:
        W, H = im.size
    if exe:
        tmp = tempfile.mkdtemp(prefix="pick_")
        def odd(x, f):
            n = max(f, int(round(x)))
            return n if n % 2 else n + 1
        ph, pv = os.path.join(tmp, "h.png"), os.path.join(tmp, "v.png")
        subprocess.run([exe, "--ops", "gray,morph_h:len=%d" % odd(0.065 * W, 51), page, ph],
                       check=True, capture_output=True)
        subprocess.run([exe, "--ops", "gray,morph_v:len=%d" % odd(0.029 * H, 51), page, pv],
                       check=True, capture_output=True)
        rows = R.load_rule_positions(ph, axis="rows")[0]
        cols = R.load_rule_positions(pv, axis="cols")[1]
        return rows, cols, "imgproc morph at full resolution"
    a = np.asarray(Image.open(page).convert("L").resize((1400, int(H * 1400 / W))),
                   dtype=np.int32)
    rows = R._rule_lines(_morph_open_dark(a, 1, 91), axis=1, min_span=0.35, gap=3)
    cols = R._rule_lines(_morph_open_dark(a, 0, 41), axis=0, min_span=0.06, gap=3)
    sx, sy = W / 1400.0, H / float(a.shape[0])
    return [int(v * sy) for v in rows], [int(v * sx) for v in cols], "numpy morph at 1400px"


def grid_boxes(rows, cols, page):
    """One answer + one question box per row band: widest column gap is the answer
    cell (RTL forms put the printed prompt in the second-widest gap, to its right)."""
    gaps = [(cols[i], cols[i + 1]) for i in range(len(cols) - 1)]
    gaps.sort(key=lambda g: g[1] - g[0], reverse=True)
    if not gaps or len(rows) < 3:
        return []
    ans = gaps[0]
    aw = ans[1] - ans[0]
    rest = [g for g in gaps[1:] if g[1] - g[0] >= 0.25 * aw]
    ques = rest[0] if rest else None
    heights = [rows[i + 1] - rows[i] for i in range(len(rows) - 1)]
    med = sorted(heights)[len(heights) // 2]
    out = []
    n = 0
    for i in range(len(rows) - 1):
        y1, y2 = rows[i], rows[i + 1]
        if y2 - y1 > 1.8 * med:      # header strip, never an answer row
            continue
        n += 1
        out.append({"id": B.make_id("q%d" % n, page, n, "answer"),
                    "x1": ans[0], "y1": y1, "x2": ans[1], "y2": y2,
                    "kind": "answer", "q": n, "label": "row%d" % n})
        if ques:
            out.append({"id": B.make_id("q%d" % n, page, n, "question"),
                        "x1": ques[0], "y1": y1, "x2": ques[1], "y2": y2,
                        "kind": "question", "q": n, "label": "row%d" % n})
    return out


def main(argv):
    args = [a for a in argv if a != "--vlm"]
    use_vlm = "--vlm" in argv
    page = args[0] if args else pick_image()
    out = os.path.join(HERE, "picked_out")
    os.makedirs(out, exist_ok=True)
    stem = os.path.splitext(os.path.basename(page))[0]

    if use_vlm:
        from qwen_locator.backends import make_backend
        from qwen_locator import prompt as P
        backend = make_backend("hf", model="Qwen/Qwen3-VL-4B-Instruct")
        W, H = backend.size(page)
        reply = backend.ask(page, P.build_prompt())
        boxes = B.to_pixel_boxes(B.parse_vlm_json(reply), W, H, page=stem)
        how = "Qwen3-VL proposal"
    else:
        rows, cols, how = detect_grid(page)
        print("grid: %d rows, %d cols (%s)" % (len(rows), len(cols), how))
        boxes = grid_boxes(rows, cols, stem)

    errs = B.check_cpp_schema(boxes)
    if errs:
        raise SystemExit("schema problems: %s" % errs)
    B.write_cpp_boxes(os.path.join(out, stem + "_boxes.json"), boxes)
    with Image.open(page) as im:
        W, H = im.size
    render.overlay(page, boxes, os.path.join(out, stem + "_overlay.png"))
    render.save_report(os.path.join(out, stem + "_report.txt"), boxes, W, H,
                       extra="source: %s\nmethod: %s" % (page, how))
    print("\nVALUES (%d boxes) - also in %s_boxes.json:" % (len(boxes), stem))
    print(render.summary(boxes, W, H))
    print("\noverlay + report:", out)
    return boxes


if __name__ == "__main__":
    main(sys.argv[1:])
