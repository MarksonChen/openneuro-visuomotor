#!/usr/bin/env python3
"""
Live SAM3 Video (PCS) demo:
1) Capture frames from webcam OR a URL (e.g., tcp://127.0.0.1:8090)
2) Run SAM3 Video streaming inference with text prompts
3) Overlay instance masks + boxes + labels in real time

Refs (HF docs): Sam3VideoModel/Sam3VideoProcessor streaming mode:
- init_video_session(...)
- add_text_prompt(...)
- per-frame: model(inference_session=..., frame=inputs.pixel_values[0], reverse=False)
- postprocess_outputs(..., original_sizes=inputs.original_sizes)

Setup:
uv init --python 3.12
uv add "transformers[torch]" opencv-python pillow numpy av
uvx hf auth login
uv sync
uv run python sam3_demo.py --source 0 --resolution 336   # Webcam (fastest, ~9x vs default)
uv run python sam3_demo.py --source 0 --resolution 336 --no_overlay --no_display
uv run python sam3_demo.py --source 0 --resolution 336
uv run python sam3_demo.py --source 0 --resolution 560   # Webcam (balanced)
uv run python sam3_demo.py --source tcp://127.0.0.1:8090 --use_pyav --resolution 336  # ffmpeg TCP
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import cv2
import torch
from cv2_enumerate_cameras import enumerate_cameras
from transformers import Sam3VideoConfig, Sam3VideoModel, Sam3VideoProcessor


# ---------------------------------------------------------------------------
# Device / dtype helpers
# ---------------------------------------------------------------------------

def get_device(device_str: str) -> torch.device:
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_str)


def get_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "mps":
        return torch.float32  # float16 causes NaN in tracker mask decoder on MPS
    return torch.float32


# ---------------------------------------------------------------------------
# FPS tracker
# ---------------------------------------------------------------------------

class FPSTracker:
    """Exponential moving average FPS counter."""

    def __init__(self, smoothing: float = 0.9):
        self._smoothing = smoothing
        self._t0: float | None = None
        self._fps: float | None = None

    def tick(self):
        self._t0 = time.time()

    def tock(self) -> float:
        dt = time.time() - self._t0
        inst = (1.0 / dt) if dt > 0 else 0.0
        self._fps = inst if self._fps is None else (self._smoothing * self._fps + (1 - self._smoothing) * inst)
        return self._fps

    @property
    def fps(self) -> float:
        return self._fps or 0.0

    def __str__(self) -> str:
        return f"{self.fps:.1f}"


# ---------------------------------------------------------------------------
# Video source
# ---------------------------------------------------------------------------

def choose_camera() -> tuple[int, int]:
    """List available cameras, prompt for selection, return (index, backend)."""
    cameras = enumerate_cameras()
    if not cameras:
        raise RuntimeError("No cameras found.")
    print("\nAvailable cameras:\n")
    for i, cam in enumerate(cameras):
        print(f"  [{i}] {cam.name}")
    print()
    while True:
        try:
            choice = int(input(f"Select camera [0-{len(cameras) - 1}]: "))
            if 0 <= choice < len(cameras):
                cam = cameras[choice]
                print(f"  -> {cam.name}\n")
                return cam.index, cam.backend
        except (ValueError, EOFError):
            pass
        print(f"  Enter a number between 0 and {len(cameras) - 1}.")


class VideoSource:
    """Context manager that yields BGR frames from a webcam or URL."""

    def __init__(self, source: str, *, use_pyav: bool = False, pyav_format: str = "mpegts", backend: int | None = None):
        self._source = source
        self._use_pyav = use_pyav
        self._pyav_format = pyav_format
        self._backend = backend
        self._cap = None

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        if self._cap is not None:
            self._cap.release()

    def __iter__(self):
        if self._use_pyav and not self._source.isdigit():
            yield from self._frames_pyav()
        else:
            yield from self._frames_cv2()

    def _frames_cv2(self):
        src = self._source
        if src.isdigit():
            idx = int(src)
            self._cap = cv2.VideoCapture(idx, self._backend) if self._backend is not None else cv2.VideoCapture(idx)
        else:
            self._cap = cv2.VideoCapture(src)
        if not self._cap.isOpened():
            raise RuntimeError(
                f"Could not open '{src}' via OpenCV. "
                f"Try --use_pyav and `pip install av` (especially for tcp:// streams)."
            )
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self._cap.set(cv2.CAP_PROP_FPS, 24)
        while True:
            ok, frame = self._cap.read()
            if not ok:
                continue
            yield frame

    def _frames_pyav(self):
        import av
        container = av.open(self._source, format=self._pyav_format)
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for packet in container.demux(stream):
            for frame in packet.decode():
                yield frame.to_ndarray(format="bgr24")


# ---------------------------------------------------------------------------
# SAM3 pipeline
# ---------------------------------------------------------------------------

MODEL_ID = "facebook/sam3"


class SAM3Pipeline:
    """Wraps SAM3 model + processor + streaming inference session."""

    def __init__(
        self,
        resolution: int = 336,
        det_thresh: float = 0.5,
        new_det_thresh: float = 0.85,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        self.device = device or get_device("auto")
        self.dtype = dtype or get_dtype(self.device)
        self.resolution = resolution

        config = Sam3VideoConfig.from_pretrained(MODEL_ID)
        config.image_size = resolution
        config.score_threshold_detection = det_thresh
        config.new_det_thresh = new_det_thresh
        config.max_num_objects = 16

        self.model = Sam3VideoModel.from_pretrained(MODEL_ID, config=config).to(self.device, self.dtype)
        self.model.eval()

        self.processor = Sam3VideoProcessor.from_pretrained(MODEL_ID, target_size=resolution)
        self.processor.image_processor.size = {"height": resolution, "width": resolution}

        self.session = self.processor.init_video_session(
            inference_device=self.device,
            inference_state_device=self.device,
            processing_device="cpu",
            video_storage_device="cpu",
            dtype=self.dtype,
        )

    def add_prompts(self, prompts: list[str]):
        self.session = self.processor.add_text_prompt(inference_session=self.session, text=prompts)

    def process_frame(self, frame_bgr) -> dict:
        """Run one frame through the pipeline: preprocess -> infer -> purge dead tracklets -> postprocess."""
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=frame_rgb, device=self.device, return_tensors="pt")

        with torch.inference_mode():
            outputs = self.model(
                inference_session=self.session,
                frame=inputs.pixel_values[0],
                reverse=False,
            )

        self._purge_dead_tracklets(outputs)

        return self.processor.postprocess_outputs(
            self.session,
            outputs,
            original_sizes=inputs.original_sizes,
        )

    def _purge_dead_tracklets(self, outputs: dict):
        """Remove objects with NaN or all-negative masks (dead tracklets).

        In streaming mode the upstream hotstart cleanup is disabled,
        so these would accumulate forever and cause new duplicates.
        """
        masks = outputs["obj_id_to_mask"]
        scores = outputs["obj_id_to_score"]
        dead_ids = [oid for oid, m in masks.items() if m.isnan().any() or (m <= 0).all()]
        for oid in dead_ids:
            self.session.remove_object(oid, strict=False)
            masks.pop(oid, None)
            scores.pop(oid, None)
            print(f"popped {oid}")


# ---------------------------------------------------------------------------
# Visualization helpers
# ---------------------------------------------------------------------------

def center_crop_and_resize(frame_bgr, target_res: int):
    """Center-crop to the largest square, then resize to target_res x target_res."""
    h, w = frame_bgr.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    cropped = frame_bgr[y0 : y0 + side, x0 : x0 + side]
    if side == target_res:
        return cropped
    return cv2.resize(cropped, (target_res, target_res), interpolation=cv2.INTER_AREA)


def make_prompt_colors(prompts):
    palette = [
        (0, 255, 0),    # green
        (255, 0, 0),    # blue
        (0, 0, 255),    # red
        (255, 255, 0),  # cyan
        (255, 0, 255),  # magenta
        (0, 255, 255),  # yellow
    ]
    return {p: palette[i % len(palette)] for i, p in enumerate(prompts)}


def overlay_instances(
    frame_bgr,
    processed: dict,
    prompt_colors: dict,
    alpha: float = 0.45,
    score_thresh: float = 0.4,
    max_per_prompt: int = 6,
):
    """Draw instance masks, boxes, and labels onto `frame_bgr`.

    processed keys (per HF docs):
      object_ids, scores, boxes (XYXY), masks (N,H,W binary), prompt_to_obj_ids
    """
    out = frame_bgr.copy()
    h, w = out.shape[:2]

    obj_ids = processed["object_ids"]
    scores = processed["scores"]
    boxes = processed["boxes"]
    masks = processed["masks"]
    prompt_to_obj_ids = processed.get("prompt_to_obj_ids", {}) or {}

    # Torch -> numpy
    if torch.is_tensor(obj_ids):
        obj_ids = obj_ids.detach().cpu().numpy()
    if torch.is_tensor(scores):
        scores = scores.detach().cpu().numpy()
    if torch.is_tensor(boxes):
        boxes = boxes.detach().cpu().numpy()
    if torch.is_tensor(masks):
        masks = masks.detach().cpu().numpy()

    # Build obj_id -> prompt
    obj_id_to_prompt = {}
    for prompt, ids in prompt_to_obj_ids.items():
        if torch.is_tensor(ids):
            ids = ids.detach().cpu().tolist()
        for oid in ids:
            obj_id_to_prompt.setdefault(int(oid), str(prompt))

    # Limit per prompt by score
    keep = np.ones(len(obj_ids), dtype=bool)
    if max_per_prompt is not None and prompt_to_obj_ids:
        prompt_to_indices: dict[str, list[int]] = {}
        for i, oid in enumerate(obj_ids):
            p = obj_id_to_prompt.get(int(oid))
            if p is not None:
                prompt_to_indices.setdefault(p, []).append(i)
        for p, idxs in prompt_to_indices.items():
            idxs_sorted = sorted(idxs, key=lambda i: float(scores[i]), reverse=True)
            for i in idxs_sorted[max_per_prompt:]:
                keep[i] = False

    for i in range(len(obj_ids)):
        if not keep[i] or float(scores[i]) < score_thresh:
            continue

        mask = masks[i].astype(bool)
        if mask.shape != (h, w):
            mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)

        oid = int(obj_ids[i])
        prompt = obj_id_to_prompt.get(oid, "object")
        color = prompt_colors.get(prompt, (200, 200, 200))

        out[mask] = (out[mask] * (1.0 - alpha) + np.array(color, dtype=np.float32) * alpha).astype(np.uint8)

        x1, y1, x2, y2 = boxes[i].astype(int).tolist()
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

        label = f"{prompt}:{scores[i]:.2f} id={oid}"
        cv2.putText(out, label, (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)

    return out


def compose_output(display_bgr, crop_bgr, processed, prompt_colors, *, fps: float, alpha: float, score_thresh: float, max_per_prompt: int):
    """Overlay detections on the cropped frame and paste back into the full display frame."""
    vis_crop = overlay_instances(crop_bgr, processed, prompt_colors, alpha=alpha, score_thresh=score_thresh, max_per_prompt=max_per_prompt)

    dh, dw = display_bgr.shape[:2]
    side = min(dh, dw)
    y0 = (dh - side) // 2
    x0 = (dw - side) // 2
    vis = display_bgr.copy()
    vis[y0 : y0 + side, x0 : x0 + side] = cv2.resize(vis_crop, (side, side), interpolation=cv2.INTER_LINEAR)

    cv2.putText(vis, f"FPS: {fps:.1f}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return vis


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=None, help="Webcam index (e.g. 0) OR URL (e.g. tcp://127.0.0.1:8090). If omitted, lists available cameras and prompts for selection.")
    ap.add_argument("--use_pyav", action="store_true", help="Use PyAV for URL sources (recommended for tcp mpegts).")
    ap.add_argument("--pyav_format", default="mpegts", help="PyAV format hint for URL sources (default: mpegts).")
    ap.add_argument("--resolution", type=int, default=336, help="Model input resolution (must be divisible by 14). 336=fastest, 560=balanced, 1008=default.")
    ap.add_argument("--det_thresh", type=float, default=0.5, help="Min detection confidence to keep (score_threshold_detection).")
    ap.add_argument("--new_det_thresh", type=float, default=0.85, help="Min confidence to add a detection as a new tracked object.")
    ap.add_argument("--device", default="auto", help="auto|cuda|cpu|mps")
    ap.add_argument("--prompts", nargs="+", default=["hand", "head", "eye"])
    ap.add_argument("--alpha", type=float, default=0.45)
    ap.add_argument("--score_thresh", type=float, default=0.4)
    ap.add_argument("--max_per_prompt", type=int, default=6)
    ap.add_argument("--no_overlay", action="store_true", help="Skip overlay rendering (masks/boxes/labels).")
    ap.add_argument("--no_display", action="store_true", help="Disable cv2.imshow (headless).")
    ap.add_argument("--out", default="", help="Optional output video file path (e.g., out.mp4).")
    return ap.parse_args()


def run_demo(args):
    device = get_device(args.device)
    dtype = get_dtype(device)
    assert args.resolution % 14 == 0, f"--resolution must be divisible by 14 (patch_size), got {args.resolution}"

    # Select camera before loading the (slow) model
    cam_backend = None
    if args.source is None:
        cam_index, cam_backend = choose_camera()
        args.source = str(cam_index)

    print(f"[info] device={device} dtype={dtype} resolution={args.resolution} prompts={args.prompts}")

    pipeline = SAM3Pipeline(resolution=args.resolution, det_thresh=args.det_thresh, new_det_thresh=args.new_det_thresh, device=device, dtype=dtype)
    pipeline.add_prompts(args.prompts)

    prompt_colors = make_prompt_colors(args.prompts)
    fps = FPSTracker()
    writer = None

    try:
        with VideoSource(args.source, use_pyav=args.use_pyav, pyav_format=args.pyav_format, backend=cam_backend) as video:
            for frame_bgr in video:
                display_bgr = frame_bgr
                frame_crop = center_crop_and_resize(frame_bgr, args.resolution)

                fps.tick()
                processed = pipeline.process_frame(frame_crop)
                fps.tock()
                print(f"\rFPS: {fps}", end="", flush=True)

                if args.no_overlay:
                    vis = display_bgr
                else:
                    vis = compose_output(display_bgr, frame_crop, processed, prompt_colors, fps=fps.fps, alpha=args.alpha, score_thresh=args.score_thresh, max_per_prompt=args.max_per_prompt)

                if args.out:
                    if writer is None:
                        h, w = vis.shape[:2]
                        writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (w, h))
                    writer.write(vis)

                if not args.no_display:
                    cv2.imshow("SAM3 PCS (hand/head/eye)", vis)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break
    finally:
        print()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


def main():
    run_demo(parse_args())


if __name__ == "__main__":
    main()
