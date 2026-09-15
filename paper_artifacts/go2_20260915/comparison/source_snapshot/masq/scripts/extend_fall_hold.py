import argparse
from pathlib import Path
import cv2
import numpy as np

def crop_side(frame, side):
    h, w = frame.shape[:2]
    if side == "left":
        frame = frame[:, : w // 2]
    elif side == "right":
        frame = frame[:, w // 2 :]

    rh, rw = frame.shape[:2]
    y1 = int(rh * 0.18)
    y2 = int(rh * 0.92)
    x1 = int(rw * 0.08)
    x2 = int(rw * 0.92)
    return frame[y1:y2, x1:x2]

def main(args):
    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open input video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 50
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    hold_frames = int(round(args.hold_sec * fps))
    min_frame = int(round(args.min_sec * fps))

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    ok, prev = cap.read()
    if not ok:
        raise RuntimeError("empty input video")

    writer.write(prev)
    prev_gray = cv2.cvtColor(crop_side(prev, args.side), cv2.COLOR_BGR2GRAY)
    prev_frame = prev.copy()

    frame_idx = 1
    cuts = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        cur_gray = cv2.cvtColor(crop_side(frame, args.side), cv2.COLOR_BGR2GRAY)
        diff = float(np.mean(cv2.absdiff(cur_gray, prev_gray)))

        if frame_idx >= min_frame and diff >= args.threshold and cuts < args.max_cuts:
            print(f"hold fall frame at {frame_idx / fps:.2f}s, diff={diff:.2f}")
            for _ in range(hold_frames):
                writer.write(prev_frame)
            cuts += 1

        writer.write(frame)
        prev_gray = cur_gray
        prev_frame = frame.copy()
        frame_idx += 1

    cap.release()
    writer.release()
    print(f"saved: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--side", default="left", choices=["left", "right", "full"])
    parser.add_argument("--threshold", type=float, default=18.0)
    parser.add_argument("--hold-sec", type=float, default=3.5)
    parser.add_argument("--min-sec", type=float, default=2.0)
    parser.add_argument("--max-cuts", type=int, default=1)
    main(parser.parse_args())
