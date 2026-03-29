#!/usr/bin/env python3
"""
Live stereo depth demo — Fast-FoundationStereo + ovd_client.

Reads binocular frames from the OpenVR virtual driver via ovd_client,
runs Fast-FoundationStereo (FFS) to produce disparity / metric depth,
and displays a colorized overlay in real time.

No rectification is needed: ovd_client renders from virtual pinhole
cameras offset horizontally by IPD — already a rectified stereo pair.

Performance defaults are tuned for real-time use:
  --scale 0.5   (540×540 instead of 1080×1080)
  --valid_iters 4  (fewer GRU refinement steps)

Run:
uv run ffs_demo.py
uv run ffs_demo.py --scale 0.5 --valid_iters 4
uv run ffs_demo.py --scale 1.0 --valid_iters 8        # higher quality
uv run ffs_demo.py --plot_3d                           # with 3-D point cloud
uv run ffs_demo.py --out stereo_depth.mp4              # save video

Quit: press 'q'
"""

from __future__ import annotations

import os
import sys
import argparse
import threading
import time

import numpy as np
import cv2
import torch

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from core.utils.utils import InputPadder  # noqa: E402
from Utils import vis_disparity            # noqa: E402
from utils import FPSTracker, auto_device  # noqa: E402
from ovd_client import Client, Frame        # noqa: E402


# ---------------------------------------------------------------------------
# Depth / 3-D helpers (copied from da3_demo to keep this file self-contained)
# ---------------------------------------------------------------------------

def deproject_to_world(depth_m: np.ndarray, K: np.ndarray, c2w: np.ndarray,
                       stride: int = 16) -> np.ndarray:
    """Deproject a depth map to world-frame 3D points.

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
    """Resize + center-crop a depth map to (height, width) and adjust intrinsics K."""
    Hsrc, Wsrc = depth_m.shape

    scale = max(width / Wsrc, height / Hsrc)
    Ws = int(round(Wsrc * scale))
    Hs = int(round(Hsrc * scale))
    depth_m = cv2.resize(depth_m, (Ws, Hs), interpolation=cv2.INTER_LINEAR)

    y0 = (Hs - height) // 2
    x0 = (Ws - width) // 2
    depth_m = depth_m[y0 : y0 + height, x0 : x0 + width]

    K = K.copy()
    K[0, 0] *= scale          # fx
    K[1, 1] *= scale          # fy
    K[0, 2] = K[0, 2] * scale - x0  # cx
    K[1, 2] = K[1, 2] * scale - y0  # cy

    return depth_m, K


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
        self.frames: list[tuple[np.ndarray, int]] = []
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
            alpha = 0.2 + 0.8 * frac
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


# ---------------------------------------------------------------------------
# Frame helpers
# ---------------------------------------------------------------------------

def _eye_to_rgb(data: bytes, width: int, height: int, scale: float = 1.0) -> np.ndarray:
    """Convert raw BGRA eye bytes to an RGB uint8 numpy array."""
    bgra = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 4)
    rgb = bgra[:, :, [2, 1, 0]]  # BGRA → RGB (drop alpha)
    if scale != 1.0:
        new_w = int(round(width * scale))
        new_h = int(round(height * scale))
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return rgb


class StereoFrameReader:
    """Daemon thread that reads stereo Frame objects from ovd_client.

    Each Frame contains .left and .right (raw bytes) from the same
    Present() call.  Keeps only the *latest* pair in a single-slot
    buffer so stale frames are silently discarded.
    """

    def __init__(self, frame_iter, scale: float = 1.0):
        self._iter = frame_iter
        self._scale = scale
        self._lock = threading.Lock()
        self._pair: tuple[np.ndarray, np.ndarray, Frame] | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    # -- background -----------------------------------------------------------
    def _run(self):
        for frame in self._iter:
            if self._stop.is_set():
                break
            left_rgb = _eye_to_rgb(frame.left, frame.width, frame.height, self._scale)
            right_rgb = _eye_to_rgb(frame.right, frame.width, frame.height, self._scale)
            with self._lock:
                self._pair = (left_rgb, right_rgb, frame)

    # -- public ---------------------------------------------------------------
    def get(self):
        """Return the latest (left_rgb, right_rgb, frame) or None."""
        with self._lock:
            pair = self._pair
            self._pair = None
            return pair

    def stop(self):
        self._stop.set()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser(
        description="Real-time stereo depth with Fast-FoundationStereo + ovd_client",
    )

    # ovd_client connection
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=21213)

    # FFS model
    default_model = os.path.join(
        _SCRIPT_DIR, "weights", "23-36-37", "model_best_bp2_serialize.pth",
    )
    ap.add_argument("--model_path", default=default_model)
    ap.add_argument("--valid_iters", type=int, default=4,
                    help="GRU refinement iterations (lower = faster, 8 = higher quality).")
    ap.add_argument("--max_disp", type=int, default=192)

    # Processing
    ap.add_argument("--scale", type=float, default=0.5,
                    help="Downscale factor for input frames (e.g. 0.5 = half res).")
    ap.add_argument("--device", default="auto", help="auto|cuda|cpu")

    # Visualization
    ap.add_argument("--alpha", type=float, default=0.45,
                    help="Overlay alpha for disparity colormap.")
    ap.add_argument("--no_display", action="store_true")
    ap.add_argument("--out", default="", help="Optional output video path.")

    # 3-D world-frame plotting
    ap.add_argument("--plot_3d", action="store_true",
                    help="Enable 3-D world-frame point cloud plot.")
    ap.add_argument("--plot_stride", type=int, default=16)
    ap.add_argument("--depth_width", type=int, default=None)
    ap.add_argument("--depth_height", type=int, default=None)
    ap.add_argument("--plot_max_frames", type=int, default=10)
    ap.add_argument("--plot_max_points", type=int, default=2000)
    ap.add_argument("--plot_update_every", type=int, default=5)

    return ap.parse_args()


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run_demo(args):
    device = auto_device(args.device)
    print(f"[info] device={device}  model={args.model_path}")
    print(f"[info] scale={args.scale}  valid_iters={args.valid_iters}  max_disp={args.max_disp}")

    # -- load FFS model -------------------------------------------------------
    print("[info] Loading FFS model …")
    model = torch.load(args.model_path, map_location="cpu", weights_only=False)
    model.args.valid_iters = args.valid_iters
    model.args.max_disp = args.max_disp
    model.to(device).eval()
    torch.autograd.set_grad_enabled(False)

    fps = FPSTracker()
    writer = None
    plotter = (
        WorldPlotter(
            max_frames=args.plot_max_frames,
            max_points_per_frame=args.plot_max_points,
            update_every=args.plot_update_every,
        )
        if args.plot_3d
        else None
    )

    # -- pre-allocated GPU buffers (created on first frame) -------------------
    t0_buf = None
    t1_buf = None
    padder = None
    frame_H = frame_W = 0

    # -- connect to VR driver -------------------------------------------------
    client = Client(host=args.host, port=args.port)
    reader = None

    try:
        client.connect()
        with client.frame_stream() as frames:
            # Camera calibration happens inside frame_stream(); intrinsics
            # are now valid.
            K_native = client.get_intrinsics().astype(np.float32)
            baseline = client._camera.ipd  # metres

            K = K_native.copy()
            K[:2] *= args.scale  # adjust for downscaling

            print(f"[info] baseline={baseline:.4f}m  fx(scaled)={K[0,0]:.1f}")
            print("[info] First inference may be slow (torch.compile warmup) …")

            reader = StereoFrameReader(frames, scale=args.scale)

            while True:
                pair = reader.get()
                if pair is None:
                    time.sleep(0.001)
                    continue

                left_rgb, right_rgb, frame = pair
                H, W = left_rgb.shape[:2]

                fps.tick()

                # -- one-time buffer allocation --------------------------------
                if t0_buf is None or H != frame_H or W != frame_W:
                    frame_H, frame_W = H, W
                    t0_buf = torch.empty(1, 3, H, W, dtype=torch.float32, device=device)
                    t1_buf = torch.empty(1, 3, H, W, dtype=torch.float32, device=device)
                    padder = InputPadder(t0_buf.shape, divis_by=32, force_square=False)

                # -- copy to GPU -----------------------------------------------
                t0_buf.copy_(
                    torch.as_tensor(left_rgb, device=device)
                    .float()
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                )
                t1_buf.copy_(
                    torch.as_tensor(right_rgb, device=device)
                    .float()
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                )
                t0_pad, t1_pad = padder.pad(t0_buf, t1_buf)

                # -- inference -------------------------------------------------
                with torch.amp.autocast("cuda", enabled=True, dtype=torch.float16):
                    disp = model.forward(
                        t0_pad, t1_pad,
                        iters=args.valid_iters,
                        test_mode=True,
                        optimize_build_volume="pytorch1",
                    )

                disp = padder.unpad(disp.float())
                disp = disp.data.cpu().numpy().reshape(H, W).clip(0, None)

                # -- disparity → metric depth ----------------------------------
                depth_m = K[0, 0] * baseline / np.maximum(disp, 1e-6)

                fps.tock()

                # -- optional depth resize for 3-D plot ------------------------
                K_plot = K.copy()
                depth_plot = depth_m
                left_bgr_plot = cv2.cvtColor(left_rgb, cv2.COLOR_RGB2BGR)
                if args.depth_width and args.depth_height:
                    depth_plot, K_plot = resize_depth_and_K(
                        depth_m, K, args.depth_width, args.depth_height,
                    )
                    left_bgr_plot = resize_and_crop(
                        left_bgr_plot, args.depth_width, args.depth_height,
                    )

                if plotter is not None:
                    w2c = client.get_extrinsics(frame, eye=0)
                    c2w = np.linalg.inv(w2c).astype(np.float32)
                    pts = deproject_to_world(
                        depth_plot, K_plot, c2w, stride=args.plot_stride,
                    )
                    plotter.add_frame(pts)

                # -- visualisation ---------------------------------------------
                disp_color = vis_disparity(disp, color_map=cv2.COLORMAP_TURBO)
                disp_color_bgr = disp_color[:, :, ::-1].copy()

                left_bgr = cv2.cvtColor(left_rgb, cv2.COLOR_RGB2BGR)
                right_bgr = cv2.cvtColor(right_rgb, cv2.COLOR_RGB2BGR)
                overlay = cv2.addWeighted(
                    left_bgr, 1.0 - args.alpha, disp_color_bgr, args.alpha, 0.0,
                )

                # Depth stats
                valid = np.isfinite(depth_m) & (depth_m > 0) & (depth_m < 100)
                dmin = float(np.min(depth_m[valid])) if np.any(valid) else float("nan")
                dmax = float(np.max(depth_m[valid])) if np.any(valid) else float("nan")

                cv2.putText(
                    overlay, f"FPS: {fps.fps:.1f}", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA,
                )
                cv2.putText(
                    overlay,
                    f"Depth(m): [{dmin:.2f}, {dmax:.2f}]  disp: [{disp.min():.1f}, {disp.max():.1f}]",
                    (10, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA,
                )

                # Stereo pair + depth overlay side by side:
                # [left | right | depth overlay]
                stereo_pair = np.concatenate([left_bgr, right_bgr], axis=1)
                # Scale stereo pair to match overlay height
                pair_h = overlay.shape[0]
                pair_scale = pair_h / stereo_pair.shape[0]
                pair_w = int(round(stereo_pair.shape[1] * pair_scale))
                stereo_pair = cv2.resize(stereo_pair, (pair_w, pair_h),
                                         interpolation=cv2.INTER_LINEAR)
                vis = np.concatenate([stereo_pair, overlay], axis=1)

                # Optional output video
                if args.out:
                    if writer is None:
                        h, w = vis.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(args.out, fourcc, 30.0, (w, h))
                    writer.write(vis)

                if not args.no_display:
                    cv2.imshow("FFS stereo depth (press q to quit)", vis)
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
