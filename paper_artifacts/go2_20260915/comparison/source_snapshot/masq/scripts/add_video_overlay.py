import argparse
import cv2
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--subtitle", required=True)
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {args.input}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 50
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        args.output,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w, h),
    )

    font = cv2.FONT_HERSHEY_SIMPLEX

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        overlay = frame.copy()
        cv2.rectangle(overlay, (28, 24), (760, 118), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.45, frame, 0.55, 0)

        cv2.putText(frame, args.title, (48, 62), font, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, args.subtitle, (48, 100), font, 0.62, (230, 230, 230), 2, cv2.LINE_AA)

        writer.write(frame)

    cap.release()
    writer.release()

if __name__ == "__main__":
    main()
