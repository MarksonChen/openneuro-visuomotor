#!/usr/bin/env python3
"""Live object detection demo using ObjectDetector on a webcam stream.

Run:
    uv run object_detection_demo.py --source 0
    uv run object_detection_demo.py --source 0 --prompts person face hand
    uv run object_detection_demo.py --source 0 --resolution 560
"""

from __future__ import annotations

import argparse

import cv2
import numpy as np

from object_detection import ObjectDetector
from utils import (
    FPSTracker,
    VideoSource,
    center_crop_and_resize,
    choose_camera,
    make_prompt_colors,
)


def draw_detections(frame_bgr, detector: ObjectDetector, dets, prompt_colors, score_thresh: float = 0.4):
    """Draw bounding boxes and scores onto *frame_bgr*, return a copy."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]

    for pi, prompt in enumerate(detector.prompts):
        color = prompt_colors.get(prompt, (200, 200, 200))
        for si in range(dets.scores.shape[1]):
            score = float(dets.scores[pi, si])
            if score < score_thresh:
                continue
            x1, y1, x2, y2 = dets.boxes[pi, si].astype(int).tolist()
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            text = f"{prompt}:{score:.2f}"
            cv2.putText(out, text, (x1, max(0, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)
    return out


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=None, help="Webcam index or URL.")
    ap.add_argument("--resolution", type=int, default=336)
    ap.add_argument("--prompts", nargs="+", default=["hand", "head", "eye"])
    ap.add_argument("--det_thresh", type=float, default=0.5)
    ap.add_argument("--new_det_thresh", type=float, default=0.85)
    ap.add_argument("--score_thresh", type=float, default=0.4)
    ap.add_argument("--session_ttl", type=int, default=1)
    ap.add_argument("--device", default="auto")
    return ap.parse_args()


def main():
    args = parse_args()

    cam_backend = None
    if args.source is None:
        cam_index, cam_backend = choose_camera()
        args.source = str(cam_index)

    detector = ObjectDetector(
        args.prompts,
        resolution=args.resolution,
        det_thresh=args.det_thresh,
        new_det_thresh=args.new_det_thresh,
        session_ttl=args.session_ttl,
        device=args.device,
    )

    prompt_colors = make_prompt_colors(args.prompts)
    fps = FPSTracker()

    with VideoSource(args.source, backend=cam_backend) as video:
        for frame_bgr in video:
            frame_crop = center_crop_and_resize(frame_bgr, args.resolution)
            frame_rgb = cv2.cvtColor(frame_crop, cv2.COLOR_BGR2RGB)

            fps.tick()
            dets = detector(frame_rgb)
            fps.tock()

            vis = draw_detections(frame_crop, detector, dets, prompt_colors,
                                  score_thresh=args.score_thresh)
            cv2.putText(vis, f"FPS: {fps.fps:.1f}", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

            cv2.imshow("Object Detection", vis)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
