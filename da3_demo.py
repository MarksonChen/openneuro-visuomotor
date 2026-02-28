#!/usr/bin/env python3
"""
Live DA3 webcam demo — supports DA3METRIC-LARGE and DA3NESTED-GIANT-LARGE.

- Capture webcam frames (OpenCV)
- DA3METRIC-LARGE:  focal-normalized depth → metric via  focal_px * output / 300
- DA3NESTED-GIANT-LARGE: outputs metric depth directly (is_metric=1)
- Colorize + overlay on RGB feed for visualization

Notes:
- K is *approximate* from FOV; metric scale will only be as good as your intrinsics.
- For speed, reduce --process_res (e.g., 336/420). Quality improves with larger values.


Run:
uv run da3_demo.py --source 0 --process_res 504 --plot_3d
uv run da3_demo.py --source 0 --plot_3d --model depth-anything/DA3NESTED-GIANT-LARGE --process_res 504

# nested model (metric depth out of the box, heavier)
uv run da3_demo.py --source 0 --model depth-anything/DA3NESTED-GIANT-LARGE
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

from utils import (
    FPSTracker,
    VideoSource,
    auto_device,
    auto_dtype,
    choose_camera,
)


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


def static_c2w(t: np.ndarray = np.array([0.0, 0.0, 1.0]),
               R: np.ndarray = np.eye(3)) -> np.ndarray:
    """Dummy camera-to-world for a static camera. Default: looking along +Z, placed at (0,0,1)."""
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, :3] = R.astype(np.float32)
    c2w[:3, 3] = t.astype(np.float32)
    return c2w


def deproject_to_world(depth_m: np.ndarray, K: np.ndarray, c2w: np.ndarray,
                       stride: int = 16) -> np.ndarray:
    """
    Deproject a depth map to world-frame 3D points.

    Returns (M, 3) float32 array of valid world-frame XYZ points.
    """
    H, W = depth_m.shape
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    u, v = np.meshgrid(np.arange(0, W, stride), np.arange(0, H, stride))
    d = depth_m[::stride, ::stride]

    X = (u - cx) * d / fx
    Y = (v - cy) * d / fy
    Z = d

    pts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)

    valid = np.isfinite(pts).all(axis=1) & (pts[:, 2] > 0)
    pts = pts[valid]

    R = c2w[:3, :3]
    t = c2w[:3, 3]
    return (pts @ R.T + t).astype(np.float32)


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


class WorldPlotter:
    """Accumulates world-frame point clouds across frames and shows a 3D scatter plot."""

    def __init__(self, max_frames: int = 10, max_points_per_frame: int = 2000,
                 update_every: int = 5):
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

        self._plt = plt
        self.max_frames = max_frames
        self.max_pts = max_points_per_frame
        self.update_every = update_every
        self.frames: list[tuple[np.ndarray, int]] = []   # (points, frame_idx)
        self.frame_count = 0

        plt.ion()
        self.fig = plt.figure("World-frame point cloud", figsize=(9, 7))
        self.ax = self.fig.add_subplot(111, projection="3d")

    def add_frame(self, points: np.ndarray) -> None:
        if len(points) > self.max_pts:
            idx = np.random.choice(len(points), self.max_pts, replace=False)
            points = points[idx]

        self.frames.append((points, self.frame_count))
        self.frame_count += 1

        if len(self.frames) > self.max_frames:
            self.frames.pop(0)

        if self.frame_count % self.update_every == 0:
            self._redraw()

    def _redraw(self) -> None:
        self.ax.cla()
        cmap = self._plt.cm.plasma
        n = len(self.frames)

        for i, (pts, _) in enumerate(self.frames):
            frac = i / max(n - 1, 1)
            color = cmap(frac)
            alpha = 0.2 + 0.8 * frac          # older frames more transparent
            self.ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
                            s=0.5, c=[color], alpha=alpha)

        oldest, newest = self.frames[0][1], self.frames[-1][1]
        self.ax.set_xlim(-0.8, 0.8)
        self.ax.set_ylim(-0.8, 0.8)
        self.ax.set_zlim(1.0, 2.6)
        self.ax.set_xlabel("X (m)")
        self.ax.set_ylabel("Y (m)")
        self.ax.set_zlabel("Z (m)")
        self.ax.set_title(f"Frames {oldest}–{newest}  ({n} stored)")

        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def close(self) -> None:
        self._plt.close(self.fig)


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

    # 3D world-frame plotting
    ap.add_argument("--plot_3d", action="store_true", help="Enable 3D world-frame point cloud plot.")
    ap.add_argument("--plot_stride", type=int, default=16, help="Pixel stride for deprojection downsampling.")
    ap.add_argument("--plot_max_frames", type=int, default=10, help="Max frames kept in the 3D plot.")
    ap.add_argument("--plot_max_points", type=int, default=2000, help="Max points per frame in the 3D plot.")
    ap.add_argument("--plot_update_every", type=int, default=5, help="Redraw the 3D plot every N frames.")
    ap.add_argument("--cam_x", type=float, default=0.0, help="Static camera world X position.")
    ap.add_argument("--cam_y", type=float, default=0.0, help="Static camera world Y position.")
    ap.add_argument("--cam_z", type=float, default=1.0, help="Static camera world Z position.")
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
    model = DepthAnything3.from_pretrained(args.model).to(device=device)
    model.eval()

    fps = FPSTracker()
    writer = None
    K_cam = K_from_resolution(args.width, args.height, hfov_deg=args.hfov, vfov_deg=args.vfov)

    # 3D world-frame plotting
    c2w = static_c2w(t=np.array([args.cam_x, args.cam_y, args.cam_z])) if args.plot_3d else None
    plotter = WorldPlotter(
        max_frames=args.plot_max_frames,
        max_points_per_frame=args.plot_max_points,
        update_every=args.plot_update_every,
    ) if args.plot_3d else None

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
                        intrinsics=K_cam[np.newaxis],
                        process_res=args.process_res,
                        process_res_method=args.process_res_method,
                    )

                raw_depth = pred.depth[0].astype(np.float32)
                Hproc, Wproc = raw_depth.shape[:2]

                # Compute K at processed resolution (needed for deprojection & focal conversion)
                K = K_from_resolution(Wproc, Hproc, hfov_deg=args.hfov, vfov_deg=args.vfov)
                focal_px = float(0.5 * (K[0, 0] + K[1, 1]))

                if pred.is_metric:
                    # Nested model outputs metric depth directly
                    depth_m = raw_depth
                else:
                    # da3metric-large outputs focal-normalized depth
                    depth_m = (focal_px * raw_depth) / 300.0

                # Deproject to world-frame 3D and feed the plotter
                if plotter is not None:
                    pts_world = deproject_to_world(depth_m, K, c2w, stride=args.plot_stride)
                    plotter.add_frame(pts_world)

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
                depth_info = f"Depth(m): [{dmin:.2f}, {dmax:.2f}]"
                if not pred.is_metric:
                    depth_info += f"  focal_px(proc): {focal_px:.1f}"
                cv2.putText(vis, depth_info,
                            (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

                # Optional output video
                if args.out:
                    if writer is None:
                        h, w = vis.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(args.out, fourcc, float(args.fps), (w, h))
                    writer.write(vis)

                if not args.no_display:
                    model_short = args.model.rsplit("/", 1)[-1]
                    cv2.imshow(f"{model_short} depth overlay (press q to quit)", vis)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break

    finally:
        print()
        if plotter is not None:
            plotter.close()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


def main():
    run_demo(parse_args())


if __name__ == "__main__":
    main()
