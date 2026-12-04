"""Box geometry + the JSON schema consumed by the C++ crop engine.

The C++ parser (src/crop.cpp:163) accepts a top-level array, or an object with a
"boxes" array. Each box needs a unique id and either x1/y1/x2/y2 or x/y/w/h, with
x2 > x1 and y2 > y1. Coordinates here are pixel-based with exclusive x2/y2.
"""
import json
import re

REL_SCALE = 1000.0  # Qwen3-VL emits relative coords in 0..1000, not pixels.

_ID_BAD = re.compile(r"[^A-Za-z0-9._-]")
_BOX_KEYS = ("bbox_2d", "bbox", "box", "bounding_box", "rect")
_ALT_KEYS = {"question": ("question", "prompt", "text", "label_text"),
             "kind": ("kind", "type", "role", "category"),
             "q": ("q", "number", "no", "index", "item")}


class BoxError(ValueError):
    pass


def rel_to_px(box, W, H, scale=REL_SCALE):
    """Convert one Qwen3-VL box to pixels. Tolerates 0..1, 0..scale and raw pixels."""
    if len(box) != 4:
        raise BoxError("expected 4 coordinates, got %r" % (box,))
    x1, y1, x2, y2 = (float(v) for v in box)
    if max(x1, x2) <= 1.5 and max(y1, y2) <= 1.5:
        sx, sy = float(W), float(H)        # normalised to 0..1
    elif max(x1, x2, y1, y2) <= scale * 1.05:
        sx, sy = W / scale, H / scale      # Qwen3-VL relative 0..1000
    else:
        return clamp_box(*(int(round(v)) for v in (x1, y1, x2, y2)), W=W, H=H)  # pixels
    return clamp_box(int(round(x1 * sx)), int(round(y1 * sy)),
                     int(round(x2 * sx)), int(round(y2 * sy)), W, H)


def clamp_box(x1, y1, x2, y2, W, H):
    x1 = max(0, min(W - 1, int(x1)))
    x2 = max(1, min(W, int(x2)))
    y1 = max(0, min(H - 1, int(y1)))
    y2 = max(1, min(H, int(y2)))
    if x2 <= x1:
        x2 = min(W, x1 + 1)
    if y2 <= y1:
        y2 = min(H, y1 + 1)
    return x1, y1, x2, y2


def make_id(text, page="", index=0, kind="cell"):
    """A C++-safe, stable id: only [a-z0-9._-], never empty, never duplicate.

    Lowercase because NTFS folds case while the C++ dedup set does not: Q1 and q1
    would silently overwrite one crop file. The id keys on the semantic label, not
    on emission order, so a reordered model reply keeps the approved template's ids.
    """
    parts = [p for p in (page, kind, text) if str(p)]
    raw = "_".join(str(p) for p in parts)
    raw = raw.replace("&", "and").replace(" ", "_")
    raw = _ID_BAD.sub("_", raw)
    raw = re.sub(r"_+", "_", raw).strip("_-.").lower()
    return raw[:80] or "box_%03d" % index


def dedupe_ids(boxes):
    seen = set()
    for b in boxes:
        base, n = str(b["id"]).lower(), 0
        while base in seen:
            n += 1
            base = "%s_%d" % (str(b["id"])[:76].lower(), n)
        seen.add(base)
        b["id"] = base
    return boxes


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix = max(0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    ua = max(0, ax2 - ax1) * max(0, ay2 - ay1) + max(0, bx2 - bx1) * max(0, by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def _first(d, keys, default=None):
    for k in keys:
        if isinstance(d, dict) and d.get(k) not in (None, ""):
            return d[k]
    return default


def parse_vlm_json(text):
    """Pull a list of box objects out of a VLM reply: bare JSON, fenced, or embedded."""
    if text is None:
        raise BoxError("empty response")
    if isinstance(text, (list, dict)):
        return _as_list(text)
    t = str(text).strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.M).strip()
    for candidate in _json_candidates(t):
        try:
            obj = json.loads(candidate)
        except Exception:
            continue
        try:
            return _as_list(obj)
        except BoxError:
            continue
    raise BoxError("no JSON box list found in response: " + t[:200])


def _json_candidates(t):
    yield t
    for open_c, close_c in (("[", "]"), ("{", "}")):
        i = t.find(open_c)
        while i >= 0:
            j = t.rfind(close_c)
            if j > i:
                yield t[i:j + 1]
            i = t.find(open_c, i + 1)
            if i > 4000:
                break


def _as_list(obj):
    if isinstance(obj, dict):
        for key in ("boxes", "regions", "items", "results", "data"):
            if isinstance(obj.get(key), list):
                return obj[key]
        return [obj]
    if isinstance(obj, list):
        return [o for o in obj if isinstance(o, (dict, list))]
    raise BoxError("unsupported JSON root: %s" % type(obj).__name__)


def extract_box(item):
    """Return [x1,y1,x2,y2] in whatever space the model used, or None."""
    if isinstance(item, list):
        return item if len(item) == 4 else None
    if not isinstance(item, dict):
        return None
    for k in _BOX_KEYS:
        v = item.get(k)
        if isinstance(v, (list, tuple)) and len(v) == 4:
            return [float(x) for x in v]
        if isinstance(v, str):
            nums = re.findall(r"-?\d+(?:\.\d+)?", v)
            if len(nums) >= 4:
                return [float(x) for x in nums[:4]]
    if all(k in item for k in ("x", "y", "w", "h")):
        return [item["x"], item["y"], item["x"] + item["w"], item["y"] + item["h"]]
    if all(k in item for k in ("x1", "x2", "y1", "y2")):
        return [item["x1"], item["y1"], item["x2"], item["y2"]]
    return None


def to_pixel_boxes(raw_items, W, H, page="", allow_1000=True):
    """Turn parsed VLM items into validated pixel boxes in the C++ schema."""
    boxes = []
    for i, item in enumerate(raw_items):
        rel = extract_box(item)
        if rel is None:
            continue
        if allow_1000:
            x1, y1, x2, y2 = rel_to_px(rel, W, H)
        else:
            x1, y1, x2, y2 = clamp_box(*(int(round(v)) for v in rel), W=W, H=H)
        if x2 - x1 < 8 or y2 - y1 < 8:
            continue
        label = ""
        if isinstance(item, dict):
            label = str(_first(item, ("label", "name", "title"), "") or "")[:120]
            question = str(_first(item, _ALT_KEYS["question"], "") or "")[:300]
            kind = str(_first(item, _ALT_KEYS["kind"], "") or "").lower()[:20]
            qnum = _first(item, _ALT_KEYS["q"], None)
        else:
            question = kind = ""
            qnum = None
        if kind not in ("question", "answer", "header", "mcq", "table", "figure", "note"):
            kind = "answer" if re.search(r"answer|region|cell|space", label + " " + kind, re.I) else \
                   "question" if re.search(r"question|prompt", label + " " + kind, re.I) else "cell"
        key = ("q%s" % qnum) if qnum is not None else (label or kind)
        b = {"id": make_id(key, page, i, kind),
             "x1": x1, "y1": y1, "x2": x2, "y2": y2,
             "kind": kind, "label": label, "question": question}
        if qnum is not None:
            b["q"] = qnum
        boxes.append(b)
    return dedupe_ids(boxes)


def write_cpp_boxes(path, boxes, meta=None):
    """Write the file imgproc.exe --crop-boxes reads.

    The C++ parser (src/crop.cpp:174) only looks up id / x1 / y1 / x2 / y2 / gap and ignores
    anything else, so the semantic fields survive in the same file the engine consumes.
    """
    payload = {"boxes": []}
    for b in boxes:
        rec = {"id": b["id"], "x1": int(b["x1"]), "y1": int(b["y1"]),
               "x2": int(b["x2"]), "y2": int(b["y2"])}
        if b.get("gap", -1) >= 0:
            rec["gap"] = int(b["gap"])
        for k in ("kind", "q", "label", "question", "votes", "snapped", "pass"):
            if b.get(k) not in (None, "", [], {}):
                rec[k] = b[k]
        payload["boxes"].append(rec)
    if meta:
        payload["meta"] = meta
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    return payload


def read_boxes(path):
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    boxes = doc["boxes"] if isinstance(doc, dict) and "boxes" in doc else doc
    if not isinstance(boxes, list):
        raise BoxError("%s: expected a list of boxes" % path)
    return boxes, (doc.get("meta") if isinstance(doc, dict) else None)


def check_cpp_schema(boxes):
    """Mirror the C++ parser's rejections so failures surface before the crop run."""
    errors = []
    seen = set()
    for i, b in enumerate(boxes):
        where = "box #%d (%r)" % (i, b.get("id"))
        if not isinstance(b, dict):
            errors.append("%s: not an object" % where)
            continue
        bid = b.get("id")
        if not isinstance(bid, (str, int)) or str(bid) == "":
            errors.append("%s: id missing or empty" % where)
            continue
        if _ID_BAD.sub("", str(bid)) != str(bid):
            errors.append("%s: id has characters outside [A-Za-z0-9._-]" % where)
        if str(bid).lower() in seen:
            errors.append("%s: duplicate id (case-insensitive: crop files collide on Windows)" % where)
        seen.add(str(bid).lower())
        try:
            x1, y1 = int(b["x1"]), int(b["y1"])
            x2, y2 = int(b["x2"]), int(b["y2"])
        except Exception as e:
            errors.append("%s: coordinates unreadable (%s)" % (where, e))
            continue
        if x2 <= x1 or y2 <= y1:
            errors.append("%s: empty or inverted box %d,%d-%d,%d" % (where, x1, y1, x2, y2))
    names = [str(b.get("id")) for b in boxes if isinstance(b, dict)]
    fold = {n: _ID_BAD.sub("_", n).lower() for n in names}
    for a in sorted(fold):
        for b_ in sorted(fold):
            if a < b_ and fold[a] == fold[b_]:
                errors.append("ids %r and %r map to the same crop file" % (a, b_))
    return errors
