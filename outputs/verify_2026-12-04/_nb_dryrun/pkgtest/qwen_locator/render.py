"""QC artefacts: 1:1 overlay images and a readable per-box report.

Overlays are drawn at native page resolution - downscaling hides exactly the margin errors
this layer exists to catch.
"""
import os

COLORS = {
    "question": (220, 60, 60),
    "answer": (40, 160, 70),
    "header": (60, 110, 220),
    "mcq": (190, 90, 200),
    "table": (200, 140, 40),
    "figure": (140, 60, 200),
    "note": (120, 120, 120),
    "cell": (30, 30, 30),
}


def overlay(page_path, boxes, out_path, width=3, show_labels=True, rules=None):
    """Draw every box on the page at 1:1 and save. `rules` optionally overlays detected rule lines."""
    from PIL import Image, ImageDraw, ImageFont
    with Image.open(page_path) as im:
        canvas = im.convert("RGB").copy()
    dr = ImageDraw.Draw(canvas)
    W, H = canvas.size
    # Labels must stay legible at 1:1 on a 4000px scan; Pillow's unsized default is 8px tall.
    try:
        font = ImageFont.load_default(size=max(12, int(round(H * 0.012))))
    except TypeError:
        font = ImageFont.load_default()
    for kind, positions in (rules or {}).items():
        axis = 1 if kind == "rows" else 0
        for p in positions:
            if axis == 1:
                dr.line([(0, p), (W, p)], fill=(0, 200, 255), width=1)
            else:
                dr.line([(p, 0), (p, H)], fill=(255, 120, 0), width=1)
    for b in boxes:
        x1, y1, x2, y2 = b["x1"], b["y1"], b["x2"], b["y2"]
        color = COLORS.get(b.get("kind", "cell"), (30, 30, 30))
        dr.rectangle([x1, y1, max(x1, x2 - 1), max(y1, y2 - 1)], outline=color, width=width)
        if show_labels:
            tag = "%s %s" % (b.get("q", ""), b.get("kind", "cell")) if b.get("q") else \
                  "%s" % b.get("kind", "cell")
            tb = dr.textbbox((0, 0), tag, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            ty = max(0, y1 - th - 8)
            dr.rectangle([x1, ty, x1 + tw + 8, ty + th + 8], fill=color)
            dr.text((x1 + 4, ty + 4 - tb[1]), tag, fill=(255, 255, 255), font=font)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    canvas.save(out_path)
    return canvas.size


def summary(boxes, W, H):
    """Per-box geometry report - the numbers that reveal a box touching a neighbour."""
    lines = ["page %dx%d, %d boxes" % (W, H, len(boxes)),
             "%-26s %-9s %-19s %6s %6s %s" % ("id", "kind", "x1,y1-x2,y2", "w", "h", "flags")]
    for b in sorted(boxes, key=lambda r: (r["y1"], r["x1"])):
        w, h = b["x2"] - b["x1"], b["y2"] - b["y1"]
        flags = []
        if w < 0.10 * W or h < 0.02 * H:
            flags.append("tiny")
        if w > 0.98 * W and h > 0.90 * H:
            flags.append("full-page")
        if b["y1"] <= 2:
            flags.append("touches-top")
        if b["y2"] >= H - 2:
            flags.append("touches-bottom")
        if b.get("snapped"):
            flags.append("snapped:" + ",".join(b["snapped"]))
        if "votes" in b:
            flags.append("votes=%d" % b["votes"])
        lines.append("%-26s %-9s %-19s %6d %6d %s" % (
            b["id"][:26], b.get("kind", "cell"),
            "%d,%d-%d,%d" % (b["x1"], b["y1"], b["x2"], b["y2"]), w, h, " ".join(flags)))
    return "\n".join(lines)


def save_report(out_path, boxes, W, H, extra=None):
    with open(out_path, "w", encoding="utf-8") as fh:
        if extra:
            fh.write(extra.rstrip() + "\n\n")
        fh.write(summary(boxes, W, H) + "\n")
    return out_path
