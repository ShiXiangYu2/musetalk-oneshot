"""Region-wise sharpness (Laplacian variance) comparison between two clips.

Usage:
    python eval_regions.py ref.mp4 test1.mp4 test2.mp4 ...

Frames are sampled at the same indices for every clip, and each clip's face
box is taken from the matching .pkl (same stem). Ratios are printed against
the FIRST clip, which should be the untouched source footage.
"""
import sys
import pickle
import os

import cv2
import numpy as np

# vertical bands as fractions of the face box height
BANDS = {
    "upper_face": (0.15, 0.35),
    "upper_lip": (0.60, 0.68),
    "lower_lip": (0.68, 0.78),
    "chin": (0.90, 1.00),
}


def load_bbox(video_path):
    pkl = os.path.splitext(video_path)[0] + ".pkl"
    if not os.path.exists(pkl):
        return None
    d = pickle.load(open(pkl, "rb"))
    if isinstance(d, dict):
        d = d.get("coords") or d.get("coord_list") or d.get("bbox")
    return d[0] if d else None


def band_scores(video_path, n=40):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        return None, None
    bbox = load_bbox(video_path)
    idxs = np.linspace(5, max(6, total - 5), n).astype(int)
    scores = {k: [] for k in BANDS}
    cur = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cur += 1
        if cur not in idxs:
            continue
        h, w = frame.shape[:2]
        if bbox is None:
            x, y, x1, y1 = 0, int(h * .1), w, int(h * .9)
        else:
            x, y, x1, y1 = bbox
            x, y, x1, y1 = x * w / 896 if w != 896 else x, y, x1, y1
        fh = y1 - y
        cx = (x + x1) // 2
        half = int((x1 - x) * 0.25)
        for name, (a, b) in BANDS.items():
            ya, yb = int(y + fh * a), int(y + fh * b)
            ya, yb = max(0, ya), min(h, yb)
            if yb - ya < 3:
                continue
            patch = frame[ya:yb, max(0, cx - half):min(w, cx + half)]
            if patch.size == 0:
                continue
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            scores[name].append(cv2.Laplacian(gray, cv2.CV_64F).var())
    cap.release()
    return {k: float(np.mean(v)) for k, v in scores.items() if v}, total


def main():
    vids = sys.argv[1:]
    if len(vids) < 2:
        print("need at least 2 videos")
        return
    results = []
    for v in vids:
        s, total = band_scores(v)
        results.append((os.path.basename(v), s, total))
    names = [k for k in BANDS]
    print(f"{'clip':36s} " + " ".join(f"{k:>11s}" for k in names))
    ref = results[0][1]
    for name, s, total in results:
        if not s:
            print(f"{name:36s} (no frames)")
            continue
        cells = []
        for k in names:
            v = s.get(k, 0)
            r = v / ref.get(k, 1) * 100 if ref.get(k) else 0
            cells.append(f"{v:6.1f}/{r:4.0f}%")
        print(f"{name:36s} " + " ".join(f"{c:>11s}" for c in cells))
    print("\n(value / % of first clip)")


if __name__ == "__main__":
    main()
