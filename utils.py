"""Shared utilities for demo scripts (SAM3, DA3, etc.)."""

from __future__ import annotations

import time

import numpy as np
import cv2
import torch
from cv2_enumerate_cameras import enumerate_cameras


# ---------------------------------------------------------------------------
# Device / dtype helpers
# ---------------------------------------------------------------------------

def auto_device(device_str: str = "auto") -> torch.device:
    """Select the best available torch device."""
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_str)


def auto_dtype(device: torch.device) -> torch.dtype:
    """Select the best torch dtype for *device*.

    float16 causes NaN on MPS; float32 is the only safe choice for MPS/CPU.
    """
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


# ---------------------------------------------------------------------------
# FPS tracker
# ---------------------------------------------------------------------------

class FPSTracker:
    """Exponential moving average FPS counter."""

    def __init__(self, smoothing: float = 0.5):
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

    def __init__(self, source: str, *, backend: int | None = None,
                 width: int = 1280, height: int = 720, fps: int = 24):
        self._source = source
        self._backend = backend
        self._width = width
        self._height = height
        self._fps = fps
        self._cap = None

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        if self._cap is not None:
            self._cap.release()

    def __iter__(self):
        src = self._source
        if src.isdigit():
            idx = int(src)
            self._cap = cv2.VideoCapture(idx, self._backend) if self._backend is not None else cv2.VideoCapture(idx)
        else:
            self._cap = cv2.VideoCapture(src)
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open '{src}' via OpenCV.")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        self._cap.set(cv2.CAP_PROP_FPS, self._fps)
        while True:
            ok, frame = self._cap.read()
            if not ok:
                continue
            yield frame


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
