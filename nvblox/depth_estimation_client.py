#!/usr/bin/env python3
"""
Depth estimation client -- mirrors object_estimation_demo.py but offloads
FFS stereo depth + nvblox TSDF to a remote depth_estimation_server.

Pipeline (per frame):
  1. Capture stereo pair from VR headset (ovd_client, local)
  2. Send stereo images + camera pose to remote server (HTTP)
  3. Server runs FFS -> D_live, TSDF integrate, TSDF render -> D_map
  4. YOLOE segmentation on left eye image (runs locally, in parallel with #2)
  5. Receive D_live + D_map from server
  6. ObjectLocator: project masks onto D_map -> 3D object centres (local)
  7. Annotate and display results

Requirements (client-side):
    pip install httpx opencv-python torch ultralytics
    # ovd_client for VR headset connection
    # No nvblox_torch needed on the client

Run:
    python depth_estimation_client.py \\
        --server_url http://<runpod-ip>:8000 \\
        --phrases hand head chair

    python depth_estimation_client.py \\
        --server_url http://<runpod-ip>:8000 \\
        --scale 0.5 --voxel_size 0.05 \\
        --phrases hand chair table \\
        --yoloe_model small --conf 0.15

Differences from object_estimation_demo.py:
    - FFS + nvblox run on a remote GPU server (depth_estimation_server.py)
    - Depth maps transferred as compressed float16 (~negligible precision loss)
    - No Open3D mesh viewer (mesh stays server-side)
    - YOLOE segmentation runs in parallel with the server round-trip
    - HUD shows server round-trip time (srv: Xms)

Quit: press 'q' in the OpenCV window.
"""

from __future__ import annotations

import os
import sys
import argparse
import io
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import cv2
import torch
import httpx

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
_YOLOE_DIR = os.path.join(_PROJECT_ROOT, "yoloe")

for _p in (_PROJECT_ROOT, _YOLOE_DIR, _SCRIPT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from utils import FPSTracker, auto_device, make_prompt_colors  # noqa: E402
from ovd_client import Client, Frame  # noqa: E402
from yoloe_demo import (  # noqa: E402
    YoloeSegmenter, YoloeResult, Detection,
    overlay_detections, _MODEL_MAP, _build_tracker_yaml,
)


# ---------------------------------------------------------------------------
# Stereo frame reader (from nvblox_demo -- copied to avoid nvblox_torch dep)
# ---------------------------------------------------------------------------

def _eye_to_rgb(data: bytes, width: int, height: int,
                scale: float = 1.0) -> np.ndarray:
    bgra = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 4)
    rgb = np.ascontiguousarray(bgra[:, :, [2, 1, 0]])
    if scale != 1.0:
        new_w = int(round(width * scale))
        new_h = int(round(height * scale))
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return rgb


class StereoFrameReader:
    """Daemon thread that keeps only the latest stereo pair."""

    def __init__(self, frame_iter, scale: float = 1.0):
        self._iter = frame_iter
        self._scale = scale
        self._lock = threading.Lock()
        self._pair: tuple[np.ndarray, np.ndarray, Frame] | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        for frame in self._iter:
            if self._stop.is_set():
                break
            left = _eye_to_rgb(frame.left, frame.width, frame.height,
                               self._scale)
            right = _eye_to_rgb(frame.right, frame.width, frame.height,
                                self._scale)
            with self._lock:
                self._pair = (left, right, frame)

    def get(self):
        with self._lock:
            pair = self._pair
            self._pair = None
            return pair

    def stop(self):
        self._stop.set()


# ---------------------------------------------------------------------------
# Camera state (from object_estimation_demo -- no nvblox dependency)
# ---------------------------------------------------------------------------

@dataclass
class CameraState:
    """Scaled camera intrinsics + per-frame extrinsic helpers."""
    K: np.ndarray
    K_torch: torch.Tensor
    fx: float
    fy: float
    cx: float
    cy: float
    baseline: float

    @classmethod
    def from_client(cls, client: Client, scale: float) -> CameraState:
        K = client.get_intrinsics().astype(np.float32)
        K[:2] *= scale
        return cls(
            K=K,
            K_torch=torch.tensor(K, dtype=torch.float32),
            fx=float(K[0, 0]), fy=float(K[1, 1]),
            cx=float(K[0, 2]), cy=float(K[1, 2]),
            baseline=client._camera.ipd,
        )

    def get_pose(self, client: Client, frame, eye: int = 0) -> torch.Tensor:
        """Return camera-to-world (4x4, CPU) in OpenCV convention."""
        w2c = client.get_extrinsics(frame, eye=eye)
        c2w = np.linalg.inv(w2c).astype(np.float32)
        c2w[:3, 1] *= -1  # flip Y  (OpenGL -> OpenCV)
        c2w[:3, 2] *= -1  # flip Z  (OpenGL -> OpenCV)
        return torch.from_numpy(c2w).float()


# ---------------------------------------------------------------------------
# Remote depth estimator
# ---------------------------------------------------------------------------

class RemoteDepthEstimator:
    """Wraps HTTP calls to the depth_estimation_server."""

    def __init__(self, server_url: str, timeout: float = 30.0,
                 jpeg_quality: int = 95):
        self.server_url = server_url.rstrip("/")
        self.session_id: str | None = None
        self._client = httpx.Client(timeout=timeout)
        self._jpeg_params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]

    def create_session(self, cam: CameraState, width: int, height: int,
                       **tsdf_kwargs) -> str:
        """Create a remote session with camera params and TSDF config."""
        body = {
            "fx": cam.fx, "fy": cam.fy, "cx": cam.cx, "cy": cam.cy,
            "baseline": cam.baseline,
            "width": width, "height": height,
            **tsdf_kwargs,
        }
        r = self._client.post(f"{self.server_url}/session", json=body)
        r.raise_for_status()
        self.session_id = r.json()["session_id"]
        return self.session_id

    def process_frame(self, left_rgb: np.ndarray, right_rgb: np.ndarray,
                      t_w_c_np: np.ndarray,
                      render_max_steps: int = 100,
                      ) -> tuple[np.ndarray, np.ndarray]:
        """Send stereo pair + pose, return (D_live, D_map) as float32 numpy."""
        _, left_jpg = cv2.imencode(
            ".jpg", cv2.cvtColor(left_rgb, cv2.COLOR_RGB2BGR),
            self._jpeg_params)
        _, right_jpg = cv2.imencode(
            ".jpg", cv2.cvtColor(right_rgb, cv2.COLOR_RGB2BGR),
            self._jpeg_params)

        r = self._client.post(
            f"{self.server_url}/session/{self.session_id}/frame",
            files={
                "left_image": ("left.jpg", left_jpg.tobytes(), "image/jpeg"),
                "right_image": ("right.jpg", right_jpg.tobytes(), "image/jpeg"),
            },
            data={
                "pose": json.dumps(t_w_c_np.tolist()),
                "render_max_steps": str(render_max_steps),
            },
        )
        r.raise_for_status()

        npz = np.load(io.BytesIO(r.content))
        return npz["d_live"].astype(np.float32), npz["d_map"].astype(np.float32)

    def decay(self):
        self._client.post(
            f"{self.server_url}/session/{self.session_id}/decay",
        ).raise_for_status()

    def clear(self):
        self._client.post(
            f"{self.server_url}/session/{self.session_id}/clear",
        ).raise_for_status()

    def info(self) -> dict:
        r = self._client.get(
            f"{self.server_url}/session/{self.session_id}/info")
        r.raise_for_status()
        return r.json()

    def close(self):
        if self.session_id:
            try:
                self._client.delete(
                    f"{self.server_url}/session/{self.session_id}")
            except Exception:
                pass
        self._client.close()


# ---------------------------------------------------------------------------
# Object localization (from object_estimation_demo -- no nvblox dependency)
# ---------------------------------------------------------------------------

def _geometric_median(points: torch.Tensor,
                      num_iters: int = 20) -> torch.Tensor:
    """Weiszfeld iterative algorithm for the geometric (L1) median."""
    center = points.median(dim=0).values
    for _ in range(num_iters):
        dists = (torch.linalg.norm(points - center, dim=1, keepdim=True)
                 .clamp(min=1e-8))
        w = 1.0 / dists
        center = (points * w).sum(0) / w.sum()
    return center


@dataclass
class ObjectPosition:
    """One detected object with its estimated 3D world position (or None)."""
    detection: Detection
    world_pos: np.ndarray | None


class ObjectLocator:
    """Projects YOLOE masks onto depth to get 3D object centres."""

    def __init__(self, depth_tolerance: float = 0.3,
                 min_pixels: int = 50,
                 weiszfeld_iters: int = 20,
                 gate_with_live: bool = True):
        self.depth_tolerance = depth_tolerance
        self.min_pixels = min_pixels
        self.weiszfeld_iters = weiszfeld_iters
        self.gate_with_live = gate_with_live

    def locate(self, D_map: torch.Tensor, detections: list[Detection],
               cam: CameraState, t_w_c: torch.Tensor,
               H: int, W: int,
               D_live: torch.Tensor | None = None) -> list[ObjectPosition]:
        device = D_map.device
        R = t_w_c[:3, :3].to(device)
        t = t_w_c[:3, 3].to(device)

        results: list[ObjectPosition] = []
        for det in detections:
            pos = self._locate_one(det, D_map, D_live, R, t,
                                   cam, H, W, device)
            results.append(ObjectPosition(det, pos))
        return results

    def _locate_one(self, det: Detection,
                    D_map: torch.Tensor, D_live: torch.Tensor | None,
                    R: torch.Tensor, t: torch.Tensor,
                    cam: CameraState, H: int, W: int,
                    device: torch.device) -> np.ndarray | None:
        if det.mask is None:
            return None

        mask = det.mask
        if mask.shape != (H, W):
            mask = cv2.resize(mask.astype(np.uint8), (W, H),
                              interpolation=cv2.INTER_NEAREST)
        mask_gpu = torch.as_tensor(mask > 0.5, device=device)

        valid = (D_map > 0) & mask_gpu

        if self.gate_with_live and D_live is not None:
            live_ok = D_live > 0
            agree = torch.abs(D_map - D_live) < self.depth_tolerance
            valid = valid & (agree | ~live_ok)

        if valid.sum().item() < self.min_pixels:
            return None

        vs, us = torch.where(valid)
        z = D_map[vs, us]
        x = (us.float() - cam.cx) * z / cam.fx
        y = (vs.float() - cam.cy) * z / cam.fy
        pts_cam = torch.stack([x, y, z], dim=-1)

        pts_world = (R @ pts_cam.T).T + t
        return _geometric_median(pts_world,
                                 self.weiszfeld_iters).cpu().numpy()


# ---------------------------------------------------------------------------
# Visualisation helpers (from object_estimation_demo)
# ---------------------------------------------------------------------------

def draw_positions(vis: np.ndarray, positions: list[ObjectPosition],
                   prompt_colors: dict, H: int):
    for op in positions:
        if op.world_pos is None:
            continue
        p = op.world_pos
        x1, _, _, y2 = (int(v) for v in op.detection.box_xyxy)
        ty = min(H - 6, y2 + 16)
        txt = f"({p[0]:+.2f}, {p[1]:+.2f}, {p[2]:+.2f})"
        color = prompt_colors.get(op.detection.phrase, (255, 255, 255))
        cv2.putText(vis, txt, (x1 + 1, ty + 1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(vis, txt, (x1, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    color, 1, cv2.LINE_AA)


def draw_depth_inset(vis: np.ndarray, D_map: torch.Tensor):
    H, W = vis.shape[:2]
    D_np = D_map.cpu().numpy() if isinstance(D_map, torch.Tensor) else D_map
    D_vis = np.where(D_np > 0, D_np, 0.0)
    d_max = D_vis.max()
    if d_max <= 0:
        return
    D_u8 = (255.0 * D_vis / d_max).astype(np.uint8)
    D_color = cv2.applyColorMap(D_u8, cv2.COLORMAP_TURBO)
    ih, iw = H // 4, W // 4
    vis[4:4 + ih, W - iw - 4:W - 4] = cv2.resize(D_color, (iw, ih))


def draw_hud(vis: np.ndarray, fps_val: float, frame_count: int,
             tsdf_blocks: int, n_estimated: int, n_detected: int,
             vram_used_mb: float, vram_total_mb: float,
             server_ms: float = 0.0):
    cv2.putText(
        vis,
        f"FPS:{fps_val:.1f}  f:{frame_count}  "
        f"blk:{tsdf_blocks}  3d:{n_estimated}/{n_detected}  "
        f"VRAM:{vram_used_mb:.0f}/{vram_total_mb:.0f}M  "
        f"srv:{server_ms:.0f}ms",
        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50,
        (255, 255, 255), 2, cv2.LINE_AA,
    )


def log_positions(frame_count: int, positions: list[ObjectPosition]):
    parts = []
    for op in positions:
        if op.world_pos is None:
            continue
        p = op.world_pos
        tid = (f"#{op.detection.track_id}"
               if op.detection.track_id is not None else "")
        parts.append(f"{op.detection.phrase}{tid}@"
                     f"({p[0]:+.2f},{p[1]:+.2f},{p[2]:+.2f})")
    if parts:
        print(f"\r[f{frame_count:>4d}] {' | '.join(parts)}   ",
              end="", flush=True)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run_demo(args):
    device = auto_device(args.device)
    torch.autograd.set_grad_enabled(False)
    print(f"[info] local_device={device}  server={args.server_url}")

    # -- Remote depth estimator -----------------------------------------------
    remote = RemoteDepthEstimator(
        args.server_url, timeout=args.timeout,
        jpeg_quality=args.jpeg_quality,
    )

    # -- Local YOLOE segmenter ------------------------------------------------
    tracker_yaml = None if args.no_tracking else _build_tracker_yaml(args)
    segmenter = YoloeSegmenter(
        checkpoint=_MODEL_MAP[args.yoloe_model],
        conf=args.conf, iou=args.iou,
        half=(device.type == "cuda"),
        max_det=args.max_det, retina_masks=args.retina_masks,
        tracker_yaml=tracker_yaml,
    )
    segmenter.set_phrases(args.phrases)
    prompt_colors = make_prompt_colors(args.phrases)

    # -- Local object locator -------------------------------------------------
    locator = ObjectLocator(
        depth_tolerance=args.depth_tolerance,
        min_pixels=args.min_object_pixels,
        weiszfeld_iters=args.weiszfeld_iters,
        gate_with_live=not args.no_depth_gate,
    )

    fps = FPSTracker()
    frame_count = 0
    tsdf_blocks = 0
    vram_used_mb = vram_total_mb = 0.0
    server_ms = 0.0
    executor = ThreadPoolExecutor(max_workers=1)

    # -- Connect to VR headset ------------------------------------------------
    client = Client(host=args.host, port=args.port)
    reader = None

    try:
        client.connect()
        with client.frame_stream() as frames:
            cam = CameraState.from_client(client, args.scale)
            print(f"[info] baseline={cam.baseline:.4f}m  "
                  f"fx={cam.fx:.1f}  fy={cam.fy:.1f}")

            reader = StereoFrameReader(frames, scale=args.scale)

            # Wait for first frame to get dimensions
            pair = None
            while pair is None:
                pair = reader.get()
                time.sleep(0.01)

            left_rgb, _, _ = pair
            H, W = left_rgb.shape[:2]

            # Create remote session
            session_id = remote.create_session(
                cam, W, H,
                min_depth=args.min_depth,
                max_depth=args.max_depth,
                voxel_size=args.voxel_size,
                max_integ_dist=args.max_integ_dist,
                trunc_dist_vox=args.trunc_dist_vox,
                max_weight=args.max_weight,
                weighting_mode=args.weighting_mode,
                invalid_depth_decay=args.invalid_depth_decay,
                mesh_min_weight=args.mesh_min_weight,
                no_mesh_weld=args.no_mesh_weld,
                decay_factor=args.decay_factor,
                decay_threshold=args.decay_threshold,
            )
            print(f"[info] Remote session {session_id} ({W}x{H})")

            CV_WIN = "Object 3D estimation [remote] (press q to quit)"
            cv2.namedWindow(CV_WIN, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(CV_WIN, 960, 540)

            # Main loop -- first iteration uses the pair we already have
            while True:
                if pair is None:
                    pair = reader.get()
                    if pair is None:
                        time.sleep(0.001)
                        continue

                left_rgb, right_rgb, frame = pair
                pair = None
                H, W = left_rgb.shape[:2]
                fps.tick()

                # Pose (computed locally from VR tracking)
                t_w_c = cam.get_pose(client, frame)

                # Run server depth + local YOLOE in parallel
                def _timed_process(left, right, pose, steps):
                    t = time.monotonic()
                    res = remote.process_frame(left, right, pose, steps)
                    return res, (time.monotonic() - t) * 1000

                future = executor.submit(
                    _timed_process,
                    left_rgb, right_rgb, t_w_c.numpy(),
                    args.render_max_steps,
                )
                yoloe_result = segmenter.infer_frame(left_rgb)
                (d_live_np, d_map_np), server_ms = future.result()

                D_live = torch.from_numpy(d_live_np).to(device)
                D_map = torch.from_numpy(d_map_np).to(device)

                # Object localization (local, lightweight)
                positions = locator.locate(
                    D_map, yoloe_result.all_detections,
                    cam, t_w_c, H, W,
                    D_live=D_live,
                )
                fps.tock()

                # -- Visualise ------------------------------------------------
                vis = overlay_detections(
                    cv2.cvtColor(left_rgb, cv2.COLOR_RGB2BGR),
                    yoloe_result, prompt_colors, alpha=args.alpha,
                )
                draw_positions(vis, positions, prompt_colors, H)
                draw_depth_inset(vis, D_map)

                frame_count += 1

                if frame_count % 30 == 0:
                    try:
                        info = remote.info()
                        tsdf_blocks = info.get("tsdf_blocks", 0)
                        vram_used_mb = info.get("vram_used_mb", 0)
                        vram_total_mb = info.get("vram_total_mb", 0)
                    except Exception:
                        pass

                n_est = sum(1 for op in positions
                            if op.world_pos is not None)
                draw_hud(vis, fps.fps, frame_count, tsdf_blocks,
                         n_est, yoloe_result.count,
                         vram_used_mb, vram_total_mb, server_ms)

                cv2.imshow(CV_WIN, vis)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break

                if frame_count % 30 == 0:
                    log_positions(frame_count, positions)

                # Maintenance
                if (args.decay_every > 0
                        and frame_count % args.decay_every == 0):
                    try:
                        remote.decay()
                    except Exception:
                        pass

                if (args.max_vram_mb > 0
                        and vram_used_mb > args.max_vram_mb):
                    print(f"\n[info] Server VRAM {vram_used_mb:.0f}MB > cap, "
                          f"clearing map")
                    try:
                        remote.clear()
                        vram_used_mb = 0  # prevent re-clearing every frame
                    except Exception:
                        pass

    finally:
        print()
        if reader is not None:
            reader.stop()
        executor.shutdown(wait=False)
        remote.close()
        cv2.destroyAllWindows()
        client.disconnect()
        print(f"[info] Processed {frame_count} frames")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser(
        description="3D object estimation (remote depth server)",
    )

    # Server connection
    ap.add_argument("--server_url", required=True,
                    help="URL of the depth estimation server "
                         "(e.g. http://1.2.3.4:8000).")
    ap.add_argument("--timeout", type=float, default=30.0,
                    help="HTTP request timeout in seconds.")
    ap.add_argument("--jpeg_quality", type=int, default=95,
                    help="JPEG quality for image compression (1-100).")

    # ovd_client (VR headset)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=21213)

    # Frame scaling
    ap.add_argument("--scale", type=float, default=0.5,
                    help="Downscale factor for input frames.")

    # nvblox (passed to server at session creation)
    ap.add_argument("--voxel_size", type=float, default=0.05)
    ap.add_argument("--max_depth", type=float, default=10.0)
    ap.add_argument("--min_depth", type=float, default=0.2)
    ap.add_argument("--max_integ_dist", type=float, default=10.0)
    ap.add_argument("--trunc_dist_vox", type=float, default=3.0)
    ap.add_argument("--max_weight", type=float, default=3.0)
    ap.add_argument("--weighting_mode", default="constant",
                    choices=["constant", "inverse_square",
                             "inverse_square_tsdf_distance"])
    ap.add_argument("--invalid_depth_decay", type=float, default=0.9)
    ap.add_argument("--mesh_min_weight", type=float, default=0.1)
    ap.add_argument("--no_mesh_weld", action="store_true")
    ap.add_argument("--decay_every", type=int, default=100)
    ap.add_argument("--decay_factor", type=float, default=0.95)
    ap.add_argument("--decay_threshold", type=float, default=0.001)
    ap.add_argument("--render_max_steps", type=int, default=100)

    # VRAM cap (monitored via server info endpoint)
    ap.add_argument("--max_vram_mb", type=float, default=7000)

    # YOLOE (runs locally)
    ap.add_argument("--yoloe_model", default="small",
                    choices=["small", "medium", "large", "giant"])
    ap.add_argument("--phrases", nargs="+",
                    default=["hand", "people", "head", "chair", "bench"])
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--retina_masks", action="store_true", default=True)
    ap.add_argument("--no_retina_masks", dest="retina_masks",
                    action="store_false")
    ap.add_argument("--no_tracking", action="store_true")
    ap.add_argument("--max_det", type=int, default=16)

    # YOLOE tracker
    ap.add_argument("--tracker_type", default=None,
                    choices=["botsort", "bytetrack"])
    ap.add_argument("--track_high_thresh", type=float, default=None)
    ap.add_argument("--track_low_thresh", type=float, default=None)
    ap.add_argument("--new_track_thresh", type=float, default=None)
    ap.add_argument("--track_buffer", type=int, default=None)
    ap.add_argument("--match_thresh", type=float, default=None)
    ap.add_argument("--fuse_score",
                    type=lambda x: x.lower() in ("1", "true", "yes"),
                    default=None)
    ap.add_argument("--gmc_method", default=None)
    ap.add_argument("--proximity_thresh", type=float, default=None)
    ap.add_argument("--appearance_thresh", type=float, default=None)
    ap.add_argument("--with_reid",
                    type=lambda x: x.lower() in ("1", "true", "yes"),
                    default=None)

    # 3D estimation (runs locally)
    ap.add_argument("--depth_tolerance", type=float, default=0.3)
    ap.add_argument("--no_depth_gate", action="store_true")
    ap.add_argument("--min_object_pixels", type=int, default=50)
    ap.add_argument("--weiszfeld_iters", type=int, default=20)

    # Display
    ap.add_argument("--alpha", type=float, default=0.45)
    ap.add_argument("--device", default="auto",
                    help="Local device for YOLOE + object localization.")

    return ap.parse_args()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    run_demo(parse_args())


if __name__ == "__main__":
    main()
