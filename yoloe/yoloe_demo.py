#!/usr/bin/env python3
"""Live YOLOE open-vocabulary instance segmentation demo.

Run:
    uv run yoloe_demo.py --source 0
    uv run yoloe_demo.py --source 0 --phrases hand head eye
    uv run yoloe_demo.py --source 0 --model large
    uv run yoloe_demo.py --source 0 --track_high_thresh 0.1
    uv run yoloe_demo.py --ovd
    uv run yoloe_demo.py --ovd --model large --conf 0.10
    uv run yoloe_demo.py --source 0 --no_display

Arguments:
    --source            Webcam index or video URL (auto-selects if omitted).
    --ovd               Use ovd_client VR virtual driver instead of webcam.
    --model             Model size: small|medium|large|giant (maps to yoloe-26{s,m,l,x}-seg.pt).
    --phrases           Space-separated open-vocabulary class names to detect.
    --conf              Pre-NMS confidence threshold; detections below this are discarded.
    --iou               NMS IoU threshold; overlapping boxes above this are suppressed.
    --retina_masks      Compute masks at full input resolution for sharper edges (more VRAM).
    --no_tracking       Disable BoT-SORT tracking (enabled by default).
    --device            Force device: cuda|cpu|mps (auto-detected if omitted).
    --alpha             Mask overlay opacity (0=transparent, 1=opaque).
    --no_overlay        Show raw camera feed without any detection drawing.
    --no_display        Headless mode; no cv2 window (for benchmarking).
    --width/--height    Target frame dimensions (both webcam and ovd paths resize-and-crop to this).
    --host/--port       ovd_client connection address.

Tracker params (BoT-SORT, all optional overrides):
    --tracker_type      Backend: botsort or bytetrack.
    --track_high_thresh First-pass match threshold; lower keeps weak detections in tracks.
    --track_low_thresh  Second-pass recovery threshold for partially occluded objects.
    --new_track_thresh  Min confidence to start a new track; higher reduces spurious IDs.
    --track_buffer      Frames to keep a lost track alive before deletion.
    --match_thresh      IoU/cost cutoff for associating detections to existing tracks.
    --fuse_score        Fuse detection confidence into the matching cost matrix.
    --gmc_method        Camera motion compensation: sparseOptFlow|orb|sift|ecc|none.
    --proximity_thresh  Min IoU for two tracks to be considered for ReID comparison.
    --appearance_thresh Min appearance similarity for ReID re-association.
    --with_reid         Enable Re-ID model for appearance-based track recovery.

Note: keep conf ≤ track_low_thresh ≤ track_high_thresh for the full two-pass association to work as intended
        
Fixed internals (not exposed as arguments):
    imgsz=640           Input resolution fed to the model (fixed 640x640).
    half=True           FP16 inference on CUDA for ~2x speed, negligible accuracy loss.
    max_det=16          Hard cap on detections per frame after NMS.
    rect=True           Rectangular inference to avoid wasting compute on padding.
    agnostic_nms=False  Per-class NMS so overlapping objects of different classes coexist.
    verbose=False       Suppresses ultralytics per-frame logging.
    persist=True        Keeps tracker state across frames for consistent track IDs.
"""

from __future__ import annotations

import argparse
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Iterator

import cv2
import numpy as np
import torch
from ultralytics import YOLOE


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Detection:
    """A single detected instance."""
    phrase_index: int
    phrase: str
    score: float
    box_xyxy: list[float]
    box_xywh: list[float]
    mask: np.ndarray | None
    mask_polygon_xy: Any
    mask_polygon_xyn: Any
    class_id: int
    track_id: int | None


@dataclass
class YoloeResult:
    """Per-frame grouped output from YoloeSegmenter."""
    phrases: list[str]
    detections_by_phrase: list[list[Detection]]

    @property
    def all_detections(self) -> list[Detection]:
        return [d for group in self.detections_by_phrase for d in group]

    @property
    def count(self) -> int:
        return sum(len(g) for g in self.detections_by_phrase)


# ---------------------------------------------------------------------------
# Phrase parsing
# ---------------------------------------------------------------------------

def parse_phrase_csv(s: str) -> list[str]:
    out = []
    seen = set()
    for raw in s.split(","):
        p = raw.strip()
        if not p:
            continue
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


# ---------------------------------------------------------------------------
# Model name mapping
# ---------------------------------------------------------------------------

_MODEL_MAP = {
    "small": "yoloe-26s-seg.pt",
    "medium": "yoloe-26m-seg.pt",
    "large": "yoloe-26l-seg.pt",
    "giant": "yoloe-26x-seg.pt",
}


# ---------------------------------------------------------------------------
# YOLOE segmenter wrapper
# ---------------------------------------------------------------------------

class YoloeSegmenter:
    """Thin wrapper around Ultralytics YOLOE for open-vocab segmentation."""

    def __init__(
        self,
        checkpoint: str = "yoloe-26s-seg.pt",
        conf: float = 0.25,
        iou: float = 0.7,
        device: str | None = None,
        half: bool = True,
        max_det: int = 16,
        retina_masks: bool = False,
        tracker_yaml: str | None = None,
    ) -> None:
        self.model = YOLOE(checkpoint)
        self.conf = conf
        self.iou = iou
        self.device = device
        self.half = half
        self.max_det = max_det
        self.retina_masks = retina_masks
        self.tracker_yaml = tracker_yaml

        self.phrases: list[str] = []
        self._phrase_tuple: tuple[str, ...] = ()

    def set_phrases(self, phrases: list[str]) -> None:
        phrases = [p.strip() for p in phrases if p and p.strip()]
        dedup = []
        seen = set()
        for p in phrases:
            if p not in seen:
                dedup.append(p)
                seen.add(p)

        phrase_tuple = tuple(dedup)
        if phrase_tuple == self._phrase_tuple:
            return

        self.model.set_classes(dedup)
        self.phrases = dedup
        self._phrase_tuple = phrase_tuple

    def _run(self, frame):
        kwargs = dict(
            imgsz=640,
            conf=self.conf,
            iou=self.iou,
            rect=True,
            half=self.half,
            max_det=self.max_det,
            retina_masks=self.retina_masks,
            agnostic_nms=False,
            verbose=False,
        )
        if self.device is not None:
            kwargs["device"] = self.device

        if self.tracker_yaml is not None:
            return self.model.track(frame, persist=True, tracker=self.tracker_yaml, **kwargs)
        return self.model.predict(frame, **kwargs)

    def infer_frame(self, frame, phrases: list[str] | None = None) -> YoloeResult:
        if phrases is not None:
            self.set_phrases(phrases)
        if not self.phrases:
            raise ValueError("No phrases configured")

        results = self._run(frame)
        result = results[0]

        grouped: list[list[Detection]] = [[] for _ in self.phrases]

        boxes = result.boxes
        masks = result.masks

        if boxes is None or len(boxes) == 0:
            return YoloeResult(phrases=list(self.phrases), detections_by_phrase=grouped)

        xyxy = boxes.xyxy.cpu().numpy()
        xywh = boxes.xywh.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)

        track_ids = None
        if getattr(boxes, "is_track", False) and boxes.id is not None:
            track_ids = boxes.id.int().cpu().numpy()

        mask_data = masks.data.cpu().numpy() if masks is not None else None
        mask_xy = masks.xy if masks is not None else None
        mask_xyn = masks.xyn if masks is not None else None

        for i in range(len(cls)):
            c = int(cls[i])
            if c < 0 or c >= len(self.phrases):
                continue

            grouped[c].append(
                Detection(
                    phrase_index=c,
                    phrase=self.phrases[c],
                    score=float(conf[i]),
                    box_xyxy=xyxy[i].tolist(),
                    box_xywh=xywh[i].tolist(),
                    mask=None if mask_data is None else mask_data[i],
                    mask_polygon_xy=None if mask_xy is None else mask_xy[i],
                    mask_polygon_xyn=None if mask_xyn is None else mask_xyn[i],
                    class_id=c,
                    track_id=None if track_ids is None else int(track_ids[i]),
                )
            )

        return YoloeResult(phrases=list(self.phrases), detections_by_phrase=grouped)

    def infer_stream(self, source, phrases: list[str] | None = None) -> Iterator[YoloeResult]:
        if phrases is not None:
            self.set_phrases(phrases)

        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open source: {source}")

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield self.infer_frame(frame)
        finally:
            cap.release()


# ---------------------------------------------------------------------------
# ovd_client helpers
# ---------------------------------------------------------------------------

def _ovd_frame_to_rgb(data: bytes, width: int, height: int) -> np.ndarray:
    bgra = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 4)
    return bgra[:, :, [2, 1, 0]]


def _resize_and_crop(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    h_src, w_src = frame.shape[:2]
    scale = max(width / w_src, height / h_src)
    w_s = int(round(w_src * scale))
    h_s = int(round(h_src * scale))
    resized = cv2.resize(frame, (w_s, h_s), interpolation=cv2.INTER_LINEAR)
    y0 = (h_s - height) // 2
    x0 = (w_s - width) // 2
    return resized[y0 : y0 + height, x0 : x0 + width]


class OVDFrameReader:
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


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def _gpu_mem_str() -> str:
    if torch.cuda.is_available():
        mb = torch.cuda.memory_allocated() / (1024 * 1024)
        return f"{mb:.0f}M"
    return "n/a"


def overlay_detections(
    frame_bgr: np.ndarray,
    result: YoloeResult,
    prompt_colors: dict,
    alpha: float = 0.45,
) -> np.ndarray:
    out = frame_bgr.copy()
    h, w = out.shape[:2]

    for pi, phrase in enumerate(result.phrases):
        color = prompt_colors.get(phrase, (200, 200, 200))
        dets = result.detections_by_phrase[pi]

        for det in dets:
            # mask overlay
            if det.mask is not None:
                mask = det.mask.astype(bool)
                if mask.shape != (h, w):
                    mask = cv2.resize(
                        mask.astype(np.uint8), (w, h),
                        interpolation=cv2.INTER_NEAREST,
                    ).astype(bool)
                out[mask] = (
                    out[mask] * (1.0 - alpha)
                    + np.array(color, dtype=np.float32) * alpha
                ).astype(np.uint8)

            # bounding box
            x1, y1, x2, y2 = [int(v) for v in det.box_xyxy]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

            # label
            tid = f" id={det.track_id}" if det.track_id is not None else ""
            text = f"{det.phrase}:{det.score:.2f}{tid}"
            cv2.putText(
                out, text, (x1, max(0, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA,
            )

    return out


# ---------------------------------------------------------------------------
# Tracker config
# ---------------------------------------------------------------------------

_TRACKER_DEFAULTS = {
    "tracker_type": "botsort",
    "track_high_thresh": 0.25,
    "track_low_thresh": 0.1,
    "new_track_thresh": 0.25,
    "track_buffer": 30,
    "match_thresh": 0.8,
    "fuse_score": True,
    "gmc_method": "sparseOptFlow",
    "proximity_thresh": 0.5,
    "appearance_thresh": 0.8,
    "with_reid": False,
    "model": "auto",
}

_TRACKER_KEYS = [k for k in _TRACKER_DEFAULTS if k != "model"]


def _build_tracker_yaml(args) -> str:
    """Build a temp tracker YAML from CLI args merged with defaults."""
    cfg = dict(_TRACKER_DEFAULTS)
    for k in _TRACKER_KEYS:
        v = getattr(args, k, None)
        if v is not None:
            cfg[k] = v

    lines = [f"{k}: {v}" for k, v in cfg.items()]
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", prefix="tracker_", delete=False,
    )
    tmp.write("\n".join(lines) + "\n")
    tmp.close()
    return tmp.name


# ---------------------------------------------------------------------------
# CLI + main
# ---------------------------------------------------------------------------

from utils import FPSTracker, VideoSource, choose_camera, make_prompt_colors


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=None, help="Webcam index or URL.")
    ap.add_argument("--model", default="small", choices=["small", "medium", "large", "giant"],
                     help="Model size: small|medium|large|giant.")
    ap.add_argument("--phrases", nargs="+", default=["hand", "people", "head", "chair", "bench"])
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--retina_masks", action="store_true")
    ap.add_argument("--no_tracking", action="store_true", help="Disable BoT-SORT tracking.")
    # Tracker params
    ap.add_argument("--tracker_type", default=None, choices=["botsort", "bytetrack"])
    ap.add_argument("--track_high_thresh", type=float, default=None)
    ap.add_argument("--track_low_thresh", type=float, default=None)
    ap.add_argument("--new_track_thresh", type=float, default=None)
    ap.add_argument("--track_buffer", type=int, default=None)
    ap.add_argument("--match_thresh", type=float, default=None)
    ap.add_argument("--fuse_score", type=lambda x: x.lower() in ("1", "true", "yes"), default=None)
    ap.add_argument("--gmc_method", default=None, choices=["sparseOptFlow", "orb", "sift", "ecc", "none"])
    ap.add_argument("--proximity_thresh", type=float, default=None)
    ap.add_argument("--appearance_thresh", type=float, default=None)
    ap.add_argument("--with_reid", type=lambda x: x.lower() in ("1", "true", "yes"), default=None)
    ap.add_argument("--device", default=None, help="cuda|cpu|mps (None=auto)")
    ap.add_argument("--alpha", type=float, default=0.45, help="Mask overlay alpha.")
    ap.add_argument("--no_overlay", action="store_true")
    ap.add_argument("--no_display", action="store_true")

    # ovd_client
    ap.add_argument("--ovd", action="store_true", help="Use ovd_client instead of webcam.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=21213)
    ap.add_argument("--width", type=int, default=640, help="Target frame width.")
    ap.add_argument("--height", type=int, default=640, help="Target frame height.")

    return ap.parse_args()


def _make_segmenter(args) -> YoloeSegmenter:
    checkpoint = _MODEL_MAP[args.model]
    use_tracking = not args.no_tracking
    tracker_yaml = _build_tracker_yaml(args) if use_tracking else None

    return YoloeSegmenter(
        checkpoint=checkpoint,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        half=True,
        retina_masks=args.retina_masks,
        tracker_yaml=tracker_yaml,
    )


def _run_webcam(args):
    cam_backend = None
    if args.source is None:
        cam_index, cam_backend = choose_camera()
        args.source = str(cam_index)

    segmenter = _make_segmenter(args)
    segmenter.set_phrases(args.phrases)

    prompt_colors = make_prompt_colors(args.phrases)
    fps = FPSTracker()

    print(f"[info] model={args.model} phrases={args.phrases} tracking={not args.no_tracking}")

    try:
        with VideoSource(args.source, backend=cam_backend, width=args.width, height=args.height) as video:
            for frame_bgr in video:
                frame_bgr = _resize_and_crop(frame_bgr, args.width, args.height)
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

                fps.tick()
                result = segmenter.infer_frame(frame_rgb)
                fps.tock()

                mem = _gpu_mem_str()
                print(
                    f"\rFPS: {fps} | dev: {mem} | dets: {result.count}   ",
                    end="", flush=True,
                )

                if args.no_overlay:
                    vis = frame_bgr
                else:
                    vis = overlay_detections(
                        frame_bgr, result, prompt_colors,
                        alpha=args.alpha,
                    )
                    cv2.putText(
                        vis, f"FPS: {fps.fps:.1f}  mem: {mem}", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA,
                    )

                if not args.no_display:
                    cv2.imshow("YOLOE Segmentation (press q to quit)", vis)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break
    finally:
        print()
        cv2.destroyAllWindows()


def _run_ovd(args):
    from ovd_client import Client

    segmenter = _make_segmenter(args)
    segmenter.set_phrases(args.phrases)

    prompt_colors = make_prompt_colors(args.phrases)
    fps = FPSTracker()

    print(f"[info] model={args.model} phrases={args.phrases} tracking={not args.no_tracking}")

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
                result = segmenter.infer_frame(frame_rgb)
                fps.tock()

                mem = _gpu_mem_str()
                print(
                    f"\rFPS: {fps} | dev: {mem} | dets: {result.count}   ",
                    end="", flush=True,
                )

                frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

                if args.no_overlay:
                    vis = frame_bgr
                else:
                    vis = overlay_detections(
                        frame_bgr, result, prompt_colors,
                        alpha=args.alpha,
                    )
                    cv2.putText(
                        vis, f"FPS: {fps.fps:.1f}  mem: {mem}", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA,
                    )

                if not args.no_display:
                    cv2.imshow("YOLOE via ovd_client (press q to quit)", vis)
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
