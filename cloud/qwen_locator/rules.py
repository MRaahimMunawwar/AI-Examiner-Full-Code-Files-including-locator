"""Snap Qwen3-VL boxes onto the printed rules that the C++ engine already extracts.

The VLM gives semantically correct but geometrically loose boxes; the printed table rules
are exact. `rules.py` reads the binary rule images produced by imgproc (morph_h / morph_v)
and moves each box edge onto the nearest rule inside a tolerance, then `snap_boxes` applies
that to whole box lists. Runs identically in the cloud notebook and on the laptop.
"""
import os

import numpy as np


def load_rule_positions(path, fg="auto", min_span=0.35, gap=3, axis="both", col_span=0.06):
    """Return (row_ys, col_xs) of printed rule lines in pixel coordinates.

    path     - image written by imgproc, e.g. --ops gray,morph_h:len=201 for horizontal rules.
               morph output is grayscale (rules ~70-120, paper ~230), not a binary mask, so the
               threshold is derived from the image instead of hardcoded.
    fg       - "dark" (rules darker than paper, the imgproc default), "light", or "auto"
    min_span - longest dark run a horizontal rule must reach, as a fraction of page WIDTH
    col_span - same for a vertical divider as a fraction of page HEIGHT. Lower because a column
               divider only spans one row, while a table rule spans the whole page.
    gap      - merge rule candidates closer than this many pixels
    axis     - "both" | "rows" | "cols": which families to search in this image
    """
    a = np.asarray(_read_gray(path)).astype(np.int32)
    if fg == "auto":
        fg = "light" if (a < 100).mean() > 0.5 else "dark"
    if fg == "light":
        a = 255 - a
    rows = _rule_lines(a, axis=1, min_span=min_span, gap=gap) if axis in ("both", "rows") else []
    cols = _rule_lines(a, axis=0, min_span=col_span, gap=gap) if axis in ("both", "cols") else []
    return rows, cols


def _read_gray(path):
    from PIL import Image
    if not os.path.exists(path):
        raise IOError("rule image not found: %s" % path)
    return Image.open(path).convert("L")


def _longest_run(v, merge=0):
    """Longest stretch of True in a 1-D boolean array, closing gaps of at most `merge` pixels.

    A printed rule crossed by a student's pen or by a perpendicular divider shows up as several
    short runs; without merging, a rule broken twice would fail the span test entirely.
    """
    if not v.any():
        return 0
    edge = np.diff(np.concatenate(([0], v.astype(np.int8), [0])))
    starts = np.flatnonzero(edge == 1)
    ends = np.flatnonzero(edge == -1)
    if merge <= 0:
        return int((ends - starts).max())
    best = tot = int(ends[0] - starts[0])
    for k in range(1, starts.size):
        gap = int(starts[k] - ends[k - 1])
        tot = tot + gap + int(ends[k] - starts[k]) if gap <= merge else int(ends[k] - starts[k])
        best = max(best, tot)
    return best


def _rule_lines(a, axis, min_span, gap):
    """Find long dark lines running perpendicular to `axis` (axis=1 -> horizontal rules)."""
    prof = np.percentile(a, 5, axis=axis).astype(np.float64)  # 5th pct: how dark is this scan line
    axis_len = a.shape[1] if axis == 1 else a.shape[0]        # length of the direction the line runs in
    base = float(np.median(prof))
    lo = float(np.percentile(prof, 1))
    if base - lo < 12:
        # p1 of the profile is only a rule value when rules cover >1% of the axis. A page with a
        # couple of column dividers covers far less, so fall back to the darkest ink in the image.
        lo = min(lo, float(np.percentile(a, 0.1)))
    if base - lo < 12:
        return []  # no dark/light separation: this image carries no rules of that orientation
    thr = base - 0.45 * (base - lo)
    band_thr = lo + 0.55 * (base - lo)
    merge = max(6, int(0.015 * axis_len))
    idx = np.flatnonzero(prof < thr)
    if idx.size == 0:
        return []
    groups, cur = [], [int(idx[0])]
    for v in idx[1:]:
        if v - cur[-1] <= gap:
            cur.append(int(v))
        else:
            groups.append(cur)
            cur = [int(v)]
    groups.append(cur)
    out = []
    for g in groups:
        sl = (slice(g[0], g[-1] + 1), slice(None)) if axis == 1 else (slice(None), slice(g[0], g[-1] + 1))
        line = a[sl] < band_thr
        # Two independent ways to be a rule: one long unbroken (gap-closed) run, or a high overall
        # dark fraction. Faint rules broken by handwriting score low on one and high on the other.
        if axis == 1:
            spans = [_longest_run(line[i, :], merge) for i in range(line.shape[0])]
            cov = float(line.mean(axis=1).max())
        else:
            spans = [_longest_run(line[:, j], merge) for j in range(line.shape[1])]
            cov = float(line.mean(axis=0).max())
        score = max(max(spans) / float(axis_len), cov)
        if score < min_span:
            continue
        weights = base - prof[g]
        centre = float(np.dot(g, weights)) / float(weights.sum()) if weights.sum() > 0 else float(g[len(g) // 2])
        out.append(int(round(centre)))
    return out


def _nearest(target, candidates, tol):
    best, bd = None, tol + 1
    for c in candidates:
        d = abs(c - target)
        if d < bd:
            best, bd = c, d
    return best


def snap_boxes(boxes, row_ys, col_xs, tol=26, x_tol=40, shrink=0):
    """Move each edge onto the nearest printed rule. Returns a new list; input untouched.

    A box whose two vertical edges land on the same rule keeps its original x-extent:
    a rule can bound two adjacent columns and snapping both to it would make the crop empty.
    """
    moved = {"top": 0, "bottom": 0, "left": 0, "right": 0}
    out = []
    for b in boxes:
        e = dict(b)
        x1, y1, x2, y2 = b["x1"], b["y1"], b["x2"], b["y2"]
        ny1 = _nearest(y1, row_ys, tol)
        ny2 = _nearest(y2, row_ys, tol)
        nx1 = _nearest(x1, col_xs, x_tol)
        nx2 = _nearest(x2, col_xs, x_tol)
        if ny1 is not None:
            e["y1"] = ny1
            moved["top"] += 1
        if ny2 is not None and ny2 != ny1:
            e["y2"], moved["bottom"] = ny2, moved["bottom"] + 1
        if nx1 is not None and nx2 is not None and nx1 != nx2:
            e["x1"], e["x2"], moved["left"], moved["right"] = nx1, nx2, moved["left"] + 1, moved["right"] + 1
        else:
            if nx1 is not None and nx1 < x2:
                e["x1"], moved["left"] = nx1, moved["left"] + 1
            if nx2 is not None and nx2 > e["x1"]:
                e["x2"], moved["right"] = nx2, moved["right"] + 1
        if shrink:
            e["x1"] += shrink
            e["y1"] += shrink
            e["x2"] -= shrink
            e["y2"] -= shrink
        if e["x2"] <= e["x1"]:
            e["x1"], e["x2"] = x1, x2
        if e["y2"] <= e["y1"]:
            e["y1"], e["y2"] = y1, y2
        e["snapped"] = [k for k, (a_, b_) in
                        (("top", (y1, e["y1"])), ("bottom", (y2, e["y2"])),
                         ("left", (x1, e["x1"])), ("right", (x2, e["x2"]))) if a_ != b_]
        out.append(e)
    return out, moved


def enforce_order(boxes, containment=0.85):
    """Drop a box almost entirely swallowed by a bigger one (a common VLM double-detection).

    Measured as intersection / smaller area, not IoU: two genuinely adjacent rows can reach
    IoU 0.12 while neither contains the other, and dropping those loses real items.
    """
    keep = []
    for i, b in enumerate(boxes):
        bb = (b["x1"], b["y1"], b["x2"], b["y2"])
        area_b = max(1, (bb[2] - bb[0]) * (bb[3] - bb[1]))
        drop = False
        for o in boxes:
            if o is b:
                continue
            ob = (o["x1"], o["y1"], o["x2"], o["y2"])
            if (ob[2] - ob[0]) * (ob[3] - ob[1]) <= area_b:
                continue
            inter = max(0, min(bb[2], ob[2]) - max(bb[0], ob[0])) * \
                    max(0, min(bb[3], ob[3]) - max(bb[1], ob[1]))
            if inter / area_b >= containment:
                drop = True
                b["dropped_by"] = o.get("id", "?")
                break
        if not drop:
            keep.append(b)
    return keep


def vote_boxes(proposal_sets, iou_thresh=0.5, keep_frac=0.5):
    """Merge N independent VLM passes into one consensus box list.

    Proposals that appear in more than `keep_frac` of the passes survive; surviving edges are
    averaged over the passes that agree. This is the cheap way to catch a pass where the
    model skipped an item or drifted a rule by a row.
    """
    from .boxes import iou, make_id, dedupe_ids
    sets = [s for s in proposal_sets if s]
    if not sets:
        return [], {"passes": 0, "kept": 0, "dropped": 0}
    if len(sets) == 1:
        return [dict(b) for b in sets[0]], {"passes": 1, "kept": len(sets[0]), "dropped": 0}
    kept, dropped = [], 0
    # Strictly more than keep_frac of the passes: with 2 passes and the 0.5 default that means 2.
    # A ">= half" reading degenerates into a union of everything either pass guessed.
    need = min(len(sets), max(1, int(np.floor(keep_frac * len(sets))) + 1))
    # Candidates come from EVERY pass, clustered by IoU. Anchoring on one reference
    # pass silently deletes items that pass missed but the others agreed on.
    clusters = []
    for pi, s in enumerate(sets):
        for b in s:
            cb = (b["x1"], b["y1"], b["x2"], b["y2"])
            best, best_iou = None, iou_thresh
            for cl in clusters:
                v = iou(cb, cl["coords"])
                if v >= best_iou:
                    best, best_iou = cl, v
            if best is None:
                clusters.append({"coords": cb, "members": [b], "passes": {pi}})
            else:
                best["members"].append(b)
                best["passes"].add(pi)
                best["coords"] = tuple(int(round(float(np.mean([m[k] for m in best["members"]]))))
                                       for k in ("x1", "y1", "x2", "y2"))
    for cl in clusters:
        if len(cl["passes"]) < need:
            dropped += 1
            continue
        merged = dict(cl["members"][0])
        for k, v in zip(("x1", "y1", "x2", "y2"), cl["coords"]):
            merged[k] = int(v)
        merged["votes"] = len(cl["passes"])
        kept.append(merged)
    for b in kept:
        b.setdefault("id", make_id(b.get("kind", "cell"), "", len(kept)))
    return dedupe_ids(kept), {"passes": len(sets), "kept": len(kept), "dropped": dropped}
