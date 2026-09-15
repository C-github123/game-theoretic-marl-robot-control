import argparse
import csv
from pathlib import Path
import cv2
import numpy as np

def roi(frame):
    h, w = frame.shape[:2]
    y1, y2 = int(h * 0.18), int(h * 0.92)
    x1, x2 = int(w * 0.08), int(w * 0.92)
    return frame[y1:y2, x1:x2]

def score_video(path, min_sec=2.0):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None

    fps = cap.get(cv2.CAP_PROP_FPS) or 50
    min_frame = int(min_sec * fps)

    ok, prev = cap.read()
    if not ok:
        return None

    prev_g = cv2.cvtColor(roi(prev), cv2.COLOR_BGR2GRAY)
    best = (0.0, -1)

    idx = 1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cur_g = cv2.cvtColor(roi(frame), cv2.COLOR_BGR2GRAY)
        diff = float(np.mean(cv2.absdiff(cur_g, prev_g)))
        if idx >= min_frame and diff > best[0]:
            best = (diff, idx)
        prev_g = cur_g
        idx += 1

    cap.release()
    best_diff, best_idx = best
    return best_diff, best_idx / fps

parser = argparse.ArgumentParser()
parser.add_argument("--scan-dir", required=True)
parser.add_argument("--out-csv", required=True)
parser.add_argument("--best-out", required=True)
parser.add_argument("--threshold", type=float, default=18.0)
args = parser.parse_args()

rows = []
for p in sorted(Path(args.scan_dir).glob("baseline_seed*_raw.mp4")):
    seed = int(p.stem.split("seed")[1].split("_")[0])
    result = score_video(p)
    if result is None:
        continue
    diff, t = result
    rows.append({"seed": seed, "score": diff, "time": t, "path": str(p)})

rows.sort(key=lambda r: r["score"], reverse=True)

with open(args.out_csv, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["seed", "score", "time", "path"])
    writer.writeheader()
    writer.writerows(rows)

candidates = [r for r in rows if r["score"] >= args.threshold]
if candidates:
    best = candidates[0]
else:
    best = rows[0] if rows else None

if best is None:
    raise RuntimeError("No scan videos found.")

Path(args.best_out).write_text(str(best["seed"]))
print("Top candidates:")
for r in rows[:8]:
    print(f"seed={r['seed']} score={r['score']:.2f} time={r['time']:.2f}s")
print(f"BEST_SEED={best['seed']} score={best['score']:.2f} time={best['time']:.2f}s")
