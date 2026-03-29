#!/usr/bin/env python3
"""Live object detection demo using ObjectDetector on a webcam stream.

Run:
    uv run object_detection_demo.py --source 0
    uv run object_detection_demo.py --source 0 --prompts person face hand
    uv run object_detection_demo.py --source 0 --resolution 560

    # use ovd_client (VR virtual driver) instead of webcam
    uv run object_detection_demo.py --ovd
    uv run object_detection_demo.py --ovd --width 480 --height 480
"""

from __future__ import annotations

import argparse
import threading
import time

import cv2
import numpy as np
import torch

from object_detection import ObjectDetector
from utils import (
    FPSTracker,
    VideoSource,
    choose_camera,
    make_prompt_colors,
)


# ---------------------------------------------------------------------------
# ovd_client helpers
# ---------------------------------------------------------------------------

def _ovd_frame_to_rgb(data: bytes, width: int, height: int) -> np.ndarray:
    """Convert raw BGRA eye bytes from ovd_client to an RGB uint8 array."""
    bgra = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 4)
    return bgra[:, :, [2, 1, 0]]


def _resize_and_crop(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize to cover target dimensions, then center-crop to exact size."""
    h_src, w_src = frame.shape[:2]
    scale = max(width / w_src, height / h_src)
    w_s = int(round(w_src * scale))
    h_s = int(round(h_src * scale))
    resized = cv2.resize(frame, (w_s, h_s), interpolation=cv2.INTER_LINEAR)
    y0 = (h_s - height) // 2
    x0 = (w_s - width) // 2
    return resized[y0 : y0 + height, x0 : x0 + width]


class OVDFrameReader:
    """Daemon thread that reads left-eye frames from ovd_client.

    Converts BGRA→RGB and optionally resize-and-crops to (width, height).
    """

    def __init__(self, frame_iter, width: int = 640, height: int = 640):
        self._iter = frame_iter
        self._width = width
        self._height = height
        self._lock = threading.Lock()
        self._latest = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        for frame in self._iter:
            if self._stop.is_set():
                break
            rgb = _ovd_frame_to_rgb(frame.left, frame.width, frame.height)
            rgb = _resize_and_crop(rgb, self._width, self._height)
            with self._lock:
                self._latest = rgb

    def get(self):
        with self._lock:
            latest = self._latest
            self._latest = None
            return latest

    def stop(self):
        self._stop.set()


def _gpu_mem_str() -> str:
    """Return current GPU memory usage as a short string, or 'n/a'."""
    if torch.cuda.is_available():
        mb = torch.cuda.memory_allocated() / (1024 * 1024)
        return f"{mb:.0f}M"
    return "n/a"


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
    ap.add_argument("--prompts", nargs="+", default=["hand", "3D character", "table", "chair", "bench"])
    ap.add_argument("--det_thresh", type=float, default=0.5)
    ap.add_argument("--new_det_thresh", type=float, default=0.85)
    ap.add_argument("--score_thresh", type=float, default=0.4)
    ap.add_argument("--session_ttl", type=int, default=1)
    ap.add_argument("--device", default="auto")

    # ovd_client (VR virtual driver) as frame source
    ap.add_argument("--ovd", action="store_true", help="Use ovd_client instead of webcam.")
    ap.add_argument("--host", default="127.0.0.1", help="ovd_client host.")
    ap.add_argument("--port", type=int, default=21213, help="ovd_client port.")
    ap.add_argument("--width", type=int, default=640, help="Target frame width for ovd_client.")
    ap.add_argument("--height", type=int, default=640, help="Target frame height for ovd_client.")

    return ap.parse_args()


def _run_webcam(args):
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
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

            fps.tick()
            dets, frame_crop_rgb = detector(frame_rgb)
            fps.tock()

            mem = _gpu_mem_str()
            print(f"\rFPS: {fps} | dev: {mem}   ", end="", flush=True)

            frame_crop_bgr = cv2.cvtColor(frame_crop_rgb, cv2.COLOR_RGB2BGR)
            vis = draw_detections(frame_crop_bgr, detector, dets, prompt_colors,
                                  score_thresh=args.score_thresh)
            cv2.putText(vis, f"FPS: {fps.fps:.1f}  mem: {mem}", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

            cv2.imshow("Object Detection", vis)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break

    print()
    cv2.destroyAllWindows()


def _run_ovd(args):
    from ovd_client import Client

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

    client = Client(host=args.host, port=args.port)
    reader = None

    try:
        client.connect()
        with client.frame_stream() as frames:
            print(f"[info] ovd_client connected ({args.width}x{args.height})")
            reader = OVDFrameReader(frames, width=args.width, height=args.height)

            while True:
                frame_rgb = reader.get()
                if frame_rgb is None:
                    time.sleep(0.001)
                    continue

                fps.tick()
                dets, frame_crop_rgb = detector(frame_rgb)
                fps.tock()

                mem = _gpu_mem_str()
                print(f"\rFPS: {fps} | dev: {mem}   ", end="", flush=True)

                frame_crop_bgr = cv2.cvtColor(frame_crop_rgb, cv2.COLOR_RGB2BGR)
                vis = draw_detections(frame_crop_bgr, detector, dets, prompt_colors,
                                      score_thresh=args.score_thresh)
                cv2.putText(vis, f"FPS: {fps.fps:.1f}  mem: {mem}", (10, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

                cv2.imshow("SAM3 via ovd_client (press q to quit)", vis)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
    finally:
        print()
        if reader is not None:
            reader.stop()
        cv2.destroyAllWindows()
        client.disconnect()


def main():
    args = parse_args()
    if args.ovd:
        _run_ovd(args)
    else:
        _run_webcam(args)


if __name__ == "__main__":
    main()
