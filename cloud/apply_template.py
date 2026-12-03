"""Map approved template boxes from a reference scan onto another scan of the same form.

    python apply_template.py --template boxes.json --ref picked_template.jpg \
                             --page student_page.jpg -o boxes_target.json [--overlay ov.png]

The template lives in the reference image's pixel space. Every student scan differs by an
unknown crop/scale/skew, so coordinate arithmetic cannot move it - a feature-based
homography can. Boxes are warped corner-by-corner and re-boxed axis-aligned, which is what
imgproc.exe --crop-boxes consumes.
"""
import argparse
import json
import sys

import cv2
import numpy as np

from qwen_locator import boxes as B
from qwen_locator import render as R


def _feat(name):
    if name == "sift":
        return cv2.SIFT_create(nfeatures=8000)
    return cv2.ORB_create(nfeatures=12000)


def register(ref_gray, page_gray, method="sift"):
    """Return (H, inliers, kp_counts) mapping ref pixels -> page pixels, or (None, 0, ...)."""
    f = _feat(method)
    k1, d1 = f.detectAndCompute(ref_gray, None)
    k2, d2 = f.detectAndCompute(page_gray, None)
    if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8:
        return None, 0, (len(k1 or ()), len(k2 or ()))
    if method == "sift":
        matcher = cv2.BFMatcher()
        pairs = matcher.knnMatch(d1, d2, k=2)
        good = [m for m, n in pairs if m.distance < 0.75 * n.distance]
    else:
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        good = matcher.match(d1, d2)
    if len(good) < 8:
        return None, len(good), (len(k1), len(k2))
    src = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0, maxIters=5000)
    if H is None:
        return None, 0, (len(k1), len(k2))
    return H, int(mask.sum()), (len(k1), len(k2))


def warp_box(b, H):
    pts = np.float32([[b["x1"], b["y1"]], [b["x2"], b["y1"]],
                      [b["x2"], b["y2"]], [b["x1"], b["y2"]]]).reshape(-1, 1, 2)
    w = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
    x1, y1 = w.min(axis=0)
    x2, y2 = w.max(axis=0)
    return int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="apply_template")
    ap.add_argument("--template", required=True)
    ap.add_argument("--ref", required=True, help="image the template boxes were measured in")
    ap.add_argument("--page", required=True, help="target scan of the same form")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--overlay", default=None)
    ap.add_argument("--method", choices=["sift", "orb"], default="sift")
    ap.add_argument("--min-inliers", type=int, default=25)
    args = ap.parse_args(argv)

    tpl, meta = B.read_boxes(args.template)
    ref = cv2.imread(args.ref, cv2.IMREAD_GRAYSCALE)
    page = cv2.imread(args.page, cv2.IMREAD_GRAYSCALE)
    if ref is None or page is None:
        sys.exit("cannot read --ref or --page image")
    H, inliers, kps = register(ref, page, args.method)
    if H is None or inliers < args.min_inliers:
        if H is not None and args.method == "sift":
            H, inliers, kps = register(ref, page, "orb")
        if H is None or inliers < args.min_inliers:
            sys.exit("registration failed: %d inliers (need %d), keypoints %s - "
                     "are ref and page the same form type?" % (inliers, args.min_inliers, kps))
    HpH, HpW = page.shape[0], page.shape[1]
    out = []
    for b in tpl:
        e = dict(b)
        e["x1"], e["y1"], e["x2"], e["y2"] = warp_box(b, H)
        e["x1"], e["y1"], e["x2"], e["y2"] = B.clamp_box(e["x1"], e["y1"], e["x2"], e["y2"], HpW, HpH)
        out.append(e)
    errs = B.check_cpp_schema(out)
    if errs:
        for e in errs:
            print("  schema: " + e)
        sys.exit("warped boxes failed the C++ schema check")
    B.write_cpp_boxes(args.out, out, meta={**(meta or {}), "warped_to": args.page,
                                           "inliers": inliers, "method": args.method,
                                           "width": HpW, "height": HpH})
    print("registered with %d inliers (%s, keypoints %s)" % (inliers, args.method, kps))
    print("wrote %d boxes -> %s" % (len(out), args.out))
    if args.overlay:
        R.overlay(args.page, out, args.overlay)
        print("overlay -> %s" % args.overlay)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
