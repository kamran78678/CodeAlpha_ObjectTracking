"""
Object Detection and Tracking (CodeAlpha AI Internship - Task 4)

- Video from webcam (default) or a video file
- YOLOv8 (pre-trained on COCO) detects objects in every frame
- Deep SORT assigns a persistent ID to each object
- Boxes, labels and IDs are drawn live. Press 'q' to quit.

Usage:
    python track.py                    # webcam
    python track.py --source video.mp4
    python track.py --source video.mp4 --save output.mp4
"""

import argparse

import cv2
from deep_sort_realtime.deepsort_tracker import DeepSort
from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="0", help="0 for webcam or path to a video file")
    p.add_argument("--model", default="yolov8n.pt", help="YOLO weights (downloaded automatically)")
    p.add_argument("--conf", type=float, default=0.4, help="minimum detection confidence")
    p.add_argument("--save", default=None, help="optional path to save the output video")
    return p.parse_args()


def color_for_id(track_id):
    """Give every track ID its own repeatable colour."""
    return ((track_id * 37) % 255, (track_id * 91) % 255, (track_id * 53) % 255)


def main():
    args = parse_args()

    model = YOLO(args.model)
    class_names = model.names
    tracker = DeepSort(max_age=30)

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source: {args.source}")

    writer = None
    if args.save:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # 1) detect
        results = model(frame, verbose=False)[0]
        detections = []
        for box in results.boxes:
            conf = float(box.conf[0])
            if conf < args.conf:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls = int(box.cls[0])
            # Deep SORT wants ([left, top, width, height], confidence, class)
            detections.append(([x1, y1, x2 - x1, y2 - y1], conf, cls))

        # 2) track
        tracks = tracker.update_tracks(detections, frame=frame)

        # 3) draw
        for track in tracks:
            if not track.is_confirmed():
                continue
            x1, y1, x2, y2 = map(int, track.to_ltrb())
            label = f"{class_names[int(track.det_class)]} #{track.track_id}"
            color = color_for_id(int(track.track_id))

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, max(y1 - 8, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        cv2.imshow("Object Detection & Tracking", frame)
        if writer:
            writer.write(frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
