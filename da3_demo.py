#!/usr/bin/env python3
"""
Live DA3METRIC-LARGE webcam demo:
- Capture webcam frames (OpenCV)
- Run DA3METRIC-LARGE to get focal-normalized depth (net_output)
- Convert to metric depth (meters): metric_depth = focal_px * net_output / 300
- Colorize + overlay on RGB feed for visualization

Notes:
- K is *approximate* from FOV; metric scale will only be as good as your intrinsics.
- For speed, reduce --process_res (e.g., 336/420). Quality improves with larger values.


Run:
uv run da3_demo.py --source 0 --process_res 504
# faster (lower res)
uv run da3_demo.py --source 0 --process_res 336
# save output
uv run da3_demo.py --source 0 --out out.mp4

Quit: press 'q'
"""

from __future__ import annotations

import os
import math
import argparse
from typing import Optional

import numpy as np
import cv2
import torch

from demo_utils import (
    FPSTracker,
    VideoSource,
    auto_device,
    auto_dtype,
    choose_camera,
)


# ---------------------------------------------------------------------------
# DA3-specific helpers
# ---------------------------------------------------------------------------

def K_from_resolution(
    width: int,
    height: int,
    hfov_deg: float = 67.0,
    vfov_deg: Optional[float] = None,
    cx: Optional[float] = None,
    cy: Optional[float] = None,
    dtype=np.float32,
) -> np.ndarray:
    """
    Approximate pinhole camera intrinsics K from image resolution and FOV.

    Assumptions (unless overridden):
      - principal point at image center: (cx, cy) = (W/2, H/2)
      - square pixels (fy = fx) if vfov_deg is not provided
      - no skew
    """
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive integers")
    if hfov_deg <= 0 or hfov_deg >= 179:
        raise ValueError("hfov_deg must be in (0, 179) degrees")
    if vfov_deg is not None and (vfov_deg <= 0 or vfov_deg >= 179):
        raise ValueError("vfov_deg must be in (0, 179) degrees")

    cx = (width / 2.0) if cx is None else float(cx)
    cy = (height / 2.0) if cy is None else float(cy)

    hfov = math.radians(hfov_deg)
    fx = (width / 2.0) / math.tan(hfov / 2.0)

    if vfov_deg is None:
        fy = fx
    else:
        vfov = math.radians(vfov_deg)
        fy = (height / 2.0) / math.tan(vfov / 2.0)

    K = np.array([[fx, 0.0, cx],
                  [0.0, fy, cy],
                  [0.0, 0.0, 1.0]], dtype=dtype)
    return K


def colorize_depth_m(depth_m: np.ndarray, pmin: float = 2.0, pmax: float = 98.0) -> np.ndarray:
    """
    depth_m: (H,W) float meters
    returns: (H,W,3) uint8 BGR colormap
    """
    d = depth_m.astype(np.float32)

    # Robust scaling via percentiles (ignore invalid)
    valid = np.isfinite(d) & (d > 0)
    if not np.any(valid):
        return np.zeros((d.shape[0], d.shape[1], 3), dtype=np.uint8)

    lo = float(np.percentile(d[valid], pmin))
    hi = float(np.percentile(d[valid], pmax))
    hi = max(hi, lo + 1e-6)

    dn = (np.clip(d, lo, hi) - lo) / (hi - lo)
    img8 = (dn * 255.0).astype(np.uint8)

    cmap = cv2.COLORMAP_TURBO if hasattr(cv2, "COLORMAP_TURBO") else cv2.COLORMAP_JET
    return cv2.applyColorMap(img8, cmap)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=None, help="Webcam index (e.g. 0) or URL/path. If omitted, lists available cameras.")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=24)

    ap.add_argument("--device", default="auto", help="auto|cuda|mps|cpu")
    ap.add_argument("--model", default="depth-anything/DA3METRIC-LARGE")

    ap.add_argument("--process_res", type=int, default=504, help="DA3 processing resolution (smaller=faster).")
    ap.add_argument("--process_res_method", default="upper_bound_resize",
                    choices=["upper_bound_resize", "lower_bound_resize"])

    # Camera intrinsics approximation (for focal in pixels)
    ap.add_argument("--hfov", type=float, default=67.0)
    ap.add_argument("--vfov", type=float, default=None)

    # Visualization controls
    ap.add_argument("--alpha", type=float, default=0.45, help="Overlay alpha for depth colormap.")
    ap.add_argument("--pmin", type=float, default=2.0, help="Depth percentile low for visualization scaling.")
    ap.add_argument("--pmax", type=float, default=98.0, help="Depth percentile high for visualization scaling.")

    ap.add_argument("--no_display", action="store_true")
    ap.add_argument("--out", default="", help="Optional output video path (e.g. out.mp4).")
    return ap.parse_args()


def run_demo(args):
    cam_backend = None
    if args.source is None:
        cam_index, cam_backend = choose_camera()
        args.source = str(cam_index)

    # Reduce DA3 internal logging spam (INFO is default)
    os.environ.setdefault("DA3_LOG_LEVEL", "WARN")

    device = auto_device(args.device)
    dtype = auto_dtype(device)
    print(f"[info] device={device} dtype={dtype} model={args.model} process_res={args.process_res}")

    # Import DA3 API
    from depth_anything_3.api import DepthAnything3

    # Load model from HF hub
    model = DepthAnything3.from_pretrained(args.model).to(device=device, dtype=dtype)
    model.eval()

    fps = FPSTracker()
    writer = None

    try:
        with VideoSource(args.source, backend=cam_backend,
                         width=args.width, height=args.height, fps=args.fps) as video:
            for frame_bgr in video:
                fps.tick()

                # DA3 accepts numpy RGB HxWx3
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

                # Run DA3 (single-image list)
                with torch.inference_mode():
                    pred = model.inference(
                        image=[frame_rgb],
                        process_res=args.process_res,
                        process_res_method=args.process_res_method,
                    )

                # pred.depth is [N,H,W] float32 (net_output for DA3METRIC-LARGE)
                net_output = pred.depth[0].astype(np.float32)
                Hproc, Wproc = net_output.shape[:2]

                # Compute focal(px) for the *processed resolution* (since net_output is at Hproc x Wproc)
                K = K_from_resolution(Wproc, Hproc, hfov_deg=args.hfov, vfov_deg=args.vfov)
                focal_px = float(0.5 * (K[0, 0] + K[1, 1]))

                # Convert to meters: metric_depth = focal * net_output / 300
                depth_m = (focal_px * net_output) / 300.0

                # Colorize depth at processed resolution, then resize to display resolution
                depth_color_proc = colorize_depth_m(depth_m, pmin=args.pmin, pmax=args.pmax)
                depth_color = cv2.resize(
                    depth_color_proc,
                    (frame_bgr.shape[1], frame_bgr.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )

                vis = cv2.addWeighted(frame_bgr, 1.0 - args.alpha, depth_color, args.alpha, 0.0)

                fps.tock()

                # Depth stats
                valid = np.isfinite(depth_m) & (depth_m > 0)
                dmin = float(np.min(depth_m[valid])) if np.any(valid) else float("nan")
                dmax = float(np.max(depth_m[valid])) if np.any(valid) else float("nan")

                cv2.putText(vis, f"FPS: {fps.fps:.1f}", (10, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(vis, f"Depth(m): [{dmin:.2f}, {dmax:.2f}]  focal_px(proc): {focal_px:.1f}",
                            (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

                # Optional output video
                if args.out:
                    if writer is None:
                        h, w = vis.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(args.out, fourcc, float(args.fps), (w, h))
                    writer.write(vis)

                if not args.no_display:
                    cv2.imshow("DA3METRIC-LARGE depth overlay (press q to quit)", vis)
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
