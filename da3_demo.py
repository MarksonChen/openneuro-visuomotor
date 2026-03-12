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

# use ovd_client (VR virtual driver) instead of webcam
uv run da3_demo.py --ovd --process_res 504
uv run da3_demo.py --ovd --ovd_scale 0.5 --plot_3d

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

import threading
import time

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


def resize_and_crop(
    img: np.ndarray, width: int, height: int,
) -> np.ndarray:
    """Resize (cover) + center-crop an image to (height, width)."""
    Hsrc, Wsrc = img.shape[:2]
    scale = max(width / Wsrc, height / Hsrc)
    Ws = int(round(Wsrc * scale))
    Hs = int(round(Hsrc * scale))
    img = cv2.resize(img, (Ws, Hs), interpolation=cv2.INTER_LINEAR)
    y0 = (Hs - height) // 2
    x0 = (Ws - width) // 2
    return img[y0 : y0 + height, x0 : x0 + width]


def resize_depth_and_K(
    depth_m: np.ndarray,
    K: np.ndarray,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Resize + center-crop a depth map to (height, width) and adjust intrinsics K.

    The depth map is scaled so the smaller axis matches the target,
    then center-cropped on the larger axis to exactly (height, width).

    Returns (depth_crop, K_adj).
    """
    Hsrc, Wsrc = depth_m.shape

    # Scale so the smaller dimension fits, preserving aspect ratio
    scale = max(width / Wsrc, height / Hsrc)
    Ws = int(round(Wsrc * scale))
    Hs = int(round(Hsrc * scale))
    depth_m = cv2.resize(depth_m, (Ws, Hs), interpolation=cv2.INTER_LINEAR)

    # Center-crop to (height, width)
    y0 = (Hs - height) // 2
    x0 = (Ws - width) // 2
    depth_m = depth_m[y0 : y0 + height, x0 : x0 + width]

    # Adjust intrinsics: scale then shift principal point for the crop
    K = K.copy()
    K[0, 0] *= scale          # fx
    K[1, 1] *= scale          # fy
    K[0, 2] = K[0, 2] * scale - x0  # cx
    K[1, 2] = K[1, 2] * scale - y0  # cy

    return depth_m, K




def _ovd_frame_to_rgb(frame, scale: float = 1.0) -> np.ndarray:
    """Convert an ovd_client Frame (BGRA bytes) to an RGB uint8 numpy array."""
    bgra = np.frombuffer(frame.data, dtype=np.uint8).reshape(
        frame.height, frame.width, 4
    )
    rgb = bgra[:, :, [2, 1, 0]]  # BGRA → RGB (drop alpha)
    if scale != 1.0:
        new_w = int(round(frame.width * scale))
        new_h = int(round(frame.height * scale))
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return rgb


class OVDFrameReader:
    """Daemon thread that reads left-eye frames from ovd_client.

    Keeps only the *latest* frame in a single-slot buffer so the main loop
    always processes the freshest data.
    """

    def __init__(self, frame_iter, scale: float = 1.0):
        self._iter = frame_iter
        self._scale = scale
        self._lock = threading.Lock()
        self._latest = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        for frame in self._iter:
            if self._stop.is_set():
                break
            if frame.eye == 0:  # left eye only
                rgb = _ovd_frame_to_rgb(frame, self._scale)
                with self._lock:
                    self._latest = (rgb, frame)

    def get(self):
        """Return the latest (rgb, raw_frame) or None."""
        with self._lock:
            latest = self._latest
            self._latest = None
            return latest

    def stop(self):
        self._stop.set()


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

    # ovd_client (VR virtual driver) as frame source
    ap.add_argument("--ovd", action="store_true", help="Use ovd_client instead of webcam.")
    ap.add_argument("--host", default="127.0.0.1", help="ovd_client host.")
    ap.add_argument("--port", type=int, default=21213, help="ovd_client port.")
    ap.add_argument("--ovd_scale", type=float, default=1.0,
                    help="Downscale factor for ovd_client frames (e.g. 0.5 = half res).")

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
    ap.add_argument("--pmin", type=float, default=2.0, help="Depth percentile for visualization scaling (symmetric: pmin and 100-pmin).")

    ap.add_argument("--no_display", action="store_true")
    ap.add_argument("--out", default="", help="Optional output video path (e.g. out.mp4).")

    # 3D world-frame plotting
    ap.add_argument("--plot_3d", action="store_true", help="Enable 3D world-frame point cloud plot.")
    ap.add_argument("--plot_stride", type=int, default=16, help="Pixel stride for deprojection downsampling.")
    ap.add_argument("--depth_width", type=int, default=None, help="Resize depth to this width before deprojection.")
    ap.add_argument("--depth_height", type=int, default=None, help="Resize depth to this height before deprojection.")
    ap.add_argument("--plot_max_frames", type=int, default=10, help="Max frames kept in the 3D plot.")
    ap.add_argument("--plot_max_points", type=int, default=2000, help="Max points per frame in the 3D plot.")
    ap.add_argument("--plot_update_every", type=int, default=5, help="Redraw the 3D plot every N frames.")
    ap.add_argument("--cam_x", type=float, default=0.0, help="Static camera world X position.")
    ap.add_argument("--cam_y", type=float, default=0.0, help="Static camera world Y position.")
    ap.add_argument("--cam_z", type=float, default=1.0, help="Static camera world Z position.")
    return ap.parse_args()


def _process_frame(frame_rgb, frame_bgr, K_cam, args, model, apply_metric_scaling, visualize_depth):
    """Run DA3 on a single frame and return (vis, depth_m, K, pred)."""
    with torch.inference_mode():
        pred = model.inference(
            image=[frame_rgb],
            intrinsics=K_cam[np.newaxis],
            process_res=args.process_res,
            process_res_method=args.process_res_method,
        )

    raw_depth = pred.depth[0].astype(np.float32)
    Hproc, Wproc = raw_depth.shape[:2]

    # Compute K at processed resolution (needed for deprojection & metric scaling)
    K = K_from_resolution(Wproc, Hproc, hfov_deg=args.hfov, vfov_deg=args.vfov)

    if pred.is_metric:
        depth_m = raw_depth
    else:
        depth_t = torch.from_numpy(raw_depth).float()[None, None]
        K_t = torch.from_numpy(K).float()[None, None]
        depth_m = apply_metric_scaling(depth_t, K_t)[0, 0].numpy()

    # Optionally resize depth and frame to target dimensions
    if args.depth_width and args.depth_height:
        depth_m, K = resize_depth_and_K(
            depth_m, K, args.depth_width, args.depth_height,
        )
        frame_bgr = resize_and_crop(
            frame_bgr, args.depth_width, args.depth_height,
        )

    # Colorize depth at processed resolution, then resize to display resolution
    depth_color_proc = visualize_depth(depth_m, percentile=args.pmin)
    depth_color_proc = cv2.cvtColor(depth_color_proc, cv2.COLOR_RGB2BGR)
    depth_color = cv2.resize(
        depth_color_proc,
        (frame_bgr.shape[1], frame_bgr.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )

    vis = cv2.addWeighted(frame_bgr, 1.0 - args.alpha, depth_color, args.alpha, 0.0)
    return vis, depth_m, K, pred


def _draw_hud(vis, fps, depth_m, K, pred, args):
    """Draw FPS and depth stats on the visualisation frame."""
    valid = np.isfinite(depth_m) & (depth_m > 0)
    dmin = float(np.min(depth_m[valid])) if np.any(valid) else float("nan")
    dmax = float(np.max(depth_m[valid])) if np.any(valid) else float("nan")

    cv2.putText(vis, f"FPS: {fps.fps:.1f}", (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    depth_info = f"Depth(m): [{dmin:.2f}, {dmax:.2f}]"
    if not pred.is_metric:
        focal_px = float(0.5 * (K[0, 0] + K[1, 1]))
        depth_info += f"  focal_px(proc): {focal_px:.1f}"
    cv2.putText(vis, depth_info,
                (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)


def run_demo(args):
    if args.ovd:
        _run_demo_ovd(args)
    else:
        _run_demo_webcam(args)


def _run_demo_webcam(args):
    cam_backend = None
    if args.source is None:
        cam_index, cam_backend = choose_camera()
        args.source = str(cam_index)

    # Reduce DA3 internal logging spam (INFO is default)
    os.environ.setdefault("DA3_LOG_LEVEL", "WARN")

    device = auto_device(args.device)
    dtype = auto_dtype(device)
    print(f"[info] device={device} dtype={dtype} model={args.model} process_res={args.process_res}")

    from depth_anything_3.api import DepthAnything3
    from depth_anything_3.utils.alignment import apply_metric_scaling
    from depth_anything_3.utils.visualize import visualize_depth

    model = DepthAnything3.from_pretrained(args.model).to(device=device)
    model.eval()

    fps = FPSTracker()
    writer = None
    K_cam = K_from_resolution(args.width, args.height, hfov_deg=args.hfov, vfov_deg=args.vfov)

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
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

                vis, depth_m, K, pred = _process_frame(
                    frame_rgb, frame_bgr, K_cam, args, model,
                    apply_metric_scaling, visualize_depth,
                )

                if plotter is not None:
                    pts_world = deproject_to_world(depth_m, K, c2w, stride=args.plot_stride)
                    plotter.add_frame(pts_world)

                fps.tock()
                _draw_hud(vis, fps, depth_m, K, pred, args)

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


def _run_demo_ovd(args):
    from ovd_client import Client

    os.environ.setdefault("DA3_LOG_LEVEL", "WARN")

    device = auto_device(args.device)
    dtype = auto_dtype(device)
    print(f"[info] device={device} dtype={dtype} model={args.model} process_res={args.process_res}")

    from depth_anything_3.api import DepthAnything3
    from depth_anything_3.utils.alignment import apply_metric_scaling
    from depth_anything_3.utils.visualize import visualize_depth

    model = DepthAnything3.from_pretrained(args.model).to(device=device)
    model.eval()

    fps = FPSTracker()
    writer = None
    plotter = WorldPlotter(
        max_frames=args.plot_max_frames,
        max_points_per_frame=args.plot_max_points,
        update_every=args.plot_update_every,
    ) if args.plot_3d else None

    client = Client(host=args.host, port=args.port)
    reader = None

    try:
        client.connect()
        with client.frame_stream() as frames:
            K_native = client.get_intrinsics().astype(np.float32)
            K_cam = K_native.copy()
            K_cam[:2] *= args.ovd_scale

            print(f"[info] ovd_client connected  fx(scaled)={K_cam[0,0]:.1f}")

            reader = OVDFrameReader(frames, scale=args.ovd_scale)

            while True:
                pair = reader.get()
                if pair is None:
                    time.sleep(0.001)
                    continue

                frame_rgb, raw_frame = pair
                frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

                fps.tick()

                vis, depth_m, K, pred = _process_frame(
                    frame_rgb, frame_bgr, K_cam, args, model,
                    apply_metric_scaling, visualize_depth,
                )

                if plotter is not None:
                    w2c = client.get_extrinsics(raw_frame)
                    c2w = np.linalg.inv(w2c).astype(np.float32)
                    pts = deproject_to_world(depth_m, K, c2w, stride=args.plot_stride)
                    plotter.add_frame(pts)

                fps.tock()
                _draw_hud(vis, fps, depth_m, K, pred, args)

                if args.out:
                    if writer is None:
                        h, w = vis.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(args.out, fourcc, 30.0, (w, h))
                    writer.write(vis)

                if not args.no_display:
                    model_short = args.model.rsplit("/", 1)[-1]
                    cv2.imshow(f"{model_short} depth overlay (press q to quit)", vis)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break

    finally:
        print()
        if reader is not None:
            reader.stop()
        if plotter is not None:
            plotter.close()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        client.disconnect()


def main():
    run_demo(parse_args())


if __name__ == "__main__":
    main()
