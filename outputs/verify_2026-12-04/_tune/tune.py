import os, subprocess, sys
import numpy as np
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "cloud"))
from qwen_locator import rules as RL

IMGPROC = (r"C:\Users\MAAZ MUNAWER\Documents\Qoder\2026-10-06\47b23f59"
           r"\mid2_work\pdc-openmp-image-processing-review\build-msvc\imgproc.exe")
PAGE = os.path.join(HERE, "..", "..", "..", "pages", "Anonymous 01_1.jpg")

def suppress(src, dst, max_thickness=12, dark_drop=40):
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
                runs.append((start, i - 1)); start = None
        if start is not None:
            runs.append((start, len(dark) - 1))
        thick = [(s, e) for s, e in runs if e - s + 1 > max_thickness]
        for s, e in thick:
            if axis == 1:
                a[s:e + 1, :] = 255
            else:
                a[:, s:e + 1] = 255
        info[name] = [(s, e) for s, e in thick]
    Image.fromarray(a.astype(np.uint8)).save(dst)
    return info

for op, tag, axis in (("morph_h", "h", "rows"), ("morph_v", "v", "cols")):
    for ln in (35, 101, 201):
        raw = os.path.join(HERE, "%s_%d.png" % (tag, ln))
        subprocess.run([IMGPROC, "--mode", "omp", "--threads", "4",
                        "--ops", "gray,%s:len=%d" % (op, ln), PAGE, raw],
                       capture_output=True, text=True)
        clean = os.path.join(HERE, "%s_%d_clean.png" % (tag, ln))
        info = suppress(raw, clean)
        r_raw = RL.load_rule_positions(raw, axis=axis)
        r_clean = RL.load_rule_positions(clean, axis=axis)
        got_raw = r_raw[0] if axis == "rows" else r_raw[1]
        got_clean = r_clean[0] if axis == "rows" else r_clean[1]
        print("%s len=%-4d suppressed=%s  raw=%d clean=%d" % (op, ln, info, len(got_raw), len(got_clean)))
        print("    clean positions:", got_clean[:40])
