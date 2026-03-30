#!/usr/bin/env python3
"""
Object 3D location estimation demo.

Combines:
  - Fast-FoundationStereo (FFS) for per-frame stereo depth estimation
  - nvblox TSDF fusion for stable 3D map reconstruction
  - YOLOE open-vocabulary segmentation for per-object masks
  - Sphere-traced TSDF rendering for stable depth queries

Pipeline (per frame):
  1. FFS stereo -> live depth D_live(u,v)
  2. nvblox TSDF integration of D_live + RGB + camera pose
  3. YOLOE segmentation -> per-object boolean masks
  4. Sphere-trace the fused TSDF from current camera -> D_map(u,v)
     (frustum-limited, frontmost surface only via z-buffer behaviour)
  5. For each object mask:
     a. Intersect mask with valid D_map pixels
     b. Optionally reject where |D_map - D_live| > tolerance
     c. Deproject surviving pixels to 3D via K^-1 + camera-to-world
     d. Geometric median (Weiszfeld) -> robust 3D object centre
  6. Annotate and display results

Run:
    DISPLAY=:0 WAYLAND_DISPLAY= PATH=/usr/local/cuda-12.8/bin:$PATH \\
        uv run nvblox/object_estimation_demo.py --phrases hand head chair

    DISPLAY=:0 WAYLAND_DISPLAY= PATH=/usr/local/cuda-12.8/bin:$PATH \\
        uv run nvblox/object_estimation_demo.py \\
        --scale 0.5 --voxel_size 0.05 --phrases hand chair table \\
        --yoloe_model small --conf 0.15

Quit: press 'q' in the OpenCV window, or close the Open3D viewer.
"""

from __future__ import annotations

import os
import sys
import argparse
import time
from dataclasses import dataclass

os.environ.setdefault("GLOG_minloglevel", "1")

import numpy as np
import cv2
import torch

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
_YOLOE_DIR = os.path.join(_PROJECT_ROOT, "yoloe")

for _p in (_PROJECT_ROOT, _YOLOE_DIR, _SCRIPT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.utils.utils import InputPadder                          # noqa: E402
from utils import FPSTracker, auto_device, make_prompt_colors      # noqa: E402
from ovd_client import Client                                      # noqa: E402

from nvblox_torch.mapper import Mapper                             # noqa: E402
from nvblox_torch.mapper_params import MapperParams                # noqa: E402
from nvblox_torch.sensor import Sensor                             # noqa: E402
from nvblox_torch.projective_integrator_types import (             # noqa: E402
    ProjectiveIntegratorType,
)
from nvblox_torch.rendering import render_depth_image              # noqa: E402

from nvblox_demo import (                                          # noqa: E402
    StereoFrameReader, MeshViewer, _NoViewer, WEIGHTING_MODES,
)
from yoloe_demo import (                                           # noqa: E402
    YoloeSegmenter, YoloeResult, Detection,
    overlay_detections, _MODEL_MAP, _build_tracker_yaml,
)


# ---------------------------------------------------------------------------
# Camera state
# ---------------------------------------------------------------------------

@dataclass
class CameraState:
    """Scaled camera intrinsics + per-frame extrinsic helpers."""
    K: np.ndarray        # (3,3) scaled intrinsics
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
# FFS depth estimator
# ---------------------------------------------------------------------------

class FFSDepthEstimator:
    """Wraps Fast-FoundationStereo model loading and per-frame inference."""

    def __init__(self, model_path: str, device: torch.device,
                 valid_iters: int = 4, max_disp: int = 192):
        self._device = device
        self._valid_iters = valid_iters

        self._model = torch.load(model_path, map_location="cpu",
                                 weights_only=False)
        self._model.args.valid_iters = valid_iters
        self._model.args.max_disp = max_disp
        self._model.to(device).eval()

        self._t0 = self._t1 = self._padder = None
        self._H = self._W = 0

    def _ensure_buffers(self, H: int, W: int):
        if H == self._H and W == self._W:
            return
        self._H, self._W = H, W
        self._t0 = torch.empty(1, 3, H, W, dtype=torch.float32,
                                device=self._device)
        self._t1 = torch.empty(1, 3, H, W, dtype=torch.float32,
                                device=self._device)
        self._padder = InputPadder(self._t0.shape, divis_by=32,
                                    force_square=False)

    def _to_nchw(self, rgb: np.ndarray, buf: torch.Tensor):
        buf.copy_(
            torch.as_tensor(rgb, device=self._device)
            .float().permute(2, 0, 1).unsqueeze(0)
        )

    def estimate(self, left_rgb: np.ndarray, right_rgb: np.ndarray,
                 cam: CameraState,
                 min_depth: float, max_depth: float) -> torch.Tensor:
        """Return metric depth (H, W) on GPU. Invalid pixels are 0."""
        H, W = left_rgb.shape[:2]
        self._ensure_buffers(H, W)
        self._to_nchw(left_rgb, self._t0)
        self._to_nchw(right_rgb, self._t1)

        t0_pad, t1_pad = self._padder.pad(self._t0, self._t1)
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.float16):
            disp = self._model.forward(
                t0_pad, t1_pad,
                iters=self._valid_iters,
                test_mode=True,
                optimize_build_volume="pytorch1",
            )
        disp = self._padder.unpad(disp.float()).reshape(H, W)

        depth = torch.where(disp > 1e-3,
                            (cam.fx * cam.baseline) / disp,
                            torch.zeros(1, device=self._device))
        depth = torch.where((depth > min_depth) & (depth < max_depth),
                            depth,
                            torch.zeros(1, device=self._device))
        return depth


# ---------------------------------------------------------------------------
# TSDF mapper
# ---------------------------------------------------------------------------

class TSDFMap:
    """Wraps nvblox mapper: creation, integration, rendering, maintenance."""

    def __init__(self, args):
        params = MapperParams()

        proj = params.get_projective_integrator_params()
        proj._c_params.set_projective_integrator_max_integration_distance_m(
            args.max_integ_dist)
        proj._c_params.set_projective_integrator_truncation_distance_vox(
            args.trunc_dist_vox)
        proj._c_params.set_projective_integrator_max_weight(args.max_weight)
        proj._c_params.set_projective_integrator_weighting_mode(
            WEIGHTING_MODES[args.weighting_mode])
        proj._c_params.set_projective_tsdf_integrator_invalid_depth_decay_factor(
            args.invalid_depth_decay)
        params.set_projective_integrator_params(proj)

        mesh_p = params.get_mesh_integrator_params()
        mesh_p._c_params.set_mesh_integrator_min_weight(args.mesh_min_weight)
        mesh_p._c_params.set_mesh_integrator_weld_vertices(
            not args.no_mesh_weld)
        params.set_mesh_integrator_params(mesh_p)

        decay_p = params.get_tsdf_decay_integrator_params()
        decay_p._c_params.set_tsdf_decay_factor(args.decay_factor)
        decay_p._c_params.set_tsdf_decayed_weight_threshold(
            args.decay_threshold)
        params.set_tsdf_decay_integrator_params(decay_p)

        self._mapper = Mapper(
            voxel_sizes_m=args.voxel_size,
            integrator_types=ProjectiveIntegratorType.TSDF,
            mapper_parameters=params,
        )
        self._max_integ_dist = args.max_integ_dist
        self._sensor: Sensor | None = None

    def _ensure_sensor(self, cam: CameraState, W: int, H: int):
        if self._sensor is not None:
            return
        self._sensor = Sensor.from_camera(
            fu=cam.fx, fv=cam.fy, cu=cam.cx, cv=cam.cy,
            width=W, height=H,
        )

    def integrate(self, depth: torch.Tensor, color: torch.Tensor,
                  t_w_c: torch.Tensor, cam: CameraState):
        H, W = depth.shape
        self._ensure_sensor(cam, W, H)
        self._mapper.add_depth_frame(depth, t_w_c, self._sensor)
        self._mapper.add_color_frame(color, t_w_c, self._sensor)

    def render_depth(self, t_w_c: torch.Tensor, cam: CameraState,
                     H: int, W: int, max_steps: int = 100) -> torch.Tensor:
        """Sphere-trace the TSDF -> (H, W) depth; -1 = miss."""
        # NOTE: render_depth_image takes camera-to-world (T_W_C)
        # despite its docstring saying "world to camera".
        # Confirmed by test_rendering.py and nvblox convention.
        return render_depth_image(
            self._mapper.tsdf_layer_view(),
            t_w_c, cam.K_torch, H, W,
            max_ray_length=float(self._max_integ_dist),
            max_steps=max_steps,
        )

    def num_blocks(self) -> int:
        return self._mapper.tsdf_layer_view().num_blocks()

    def decay(self):
        self._mapper.decay()

    def update_mesh(self):
        self._mapper.update_color_mesh()
        return self._mapper.get_color_mesh()

    def clear(self):
        self._mapper.clear()

    def save_mesh(self, path: str):
        self._mapper.update_color_mesh()
        self._mapper.get_color_mesh().save(path)


# ---------------------------------------------------------------------------
# 3D object locator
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
    world_pos: np.ndarray | None   # (3,) xyz in metres, or None


class ObjectLocator:
    """Projects YOLOE masks onto the TSDF-rendered depth to get 3D centres."""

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

        # Deproject to camera-frame 3D
        vs, us = torch.where(valid)
        z = D_map[vs, us]
        x = (us.float() - cam.cx) * z / cam.fx
        y = (vs.float() - cam.cy) * z / cam.fy
        pts_cam = torch.stack([x, y, z], dim=-1)

        pts_world = (R @ pts_cam.T).T + t
        return _geometric_median(pts_world,
                                 self.weiszfeld_iters).cpu().numpy()


# ---------------------------------------------------------------------------
# Visualisation helpers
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
    D_np = D_map.cpu().numpy()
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
             vram_used_mb: float, vram_total_mb: float):
    cv2.putText(
        vis,
        f"FPS:{fps_val:.1f}  f:{frame_count}  "
        f"blk:{tsdf_blocks}  3d:{n_estimated}/{n_detected}  "
        f"VRAM:{vram_used_mb:.0f}/{vram_total_mb:.0f}M",
        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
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
# VRAM monitor
# ---------------------------------------------------------------------------

def check_vram(tsdf_map: TSDFMap, max_vram_mb: float):
    """Clear the map if VRAM exceeds the cap. Returns (used, total) MB."""
    try:
        free, total = torch.cuda.mem_get_info()
        used = (total - free) / (1024 * 1024)
        total_mb = total / (1024 * 1024)
    except Exception:
        return 0.0, 0.0
    if max_vram_mb > 0 and used > max_vram_mb:
        print(f"\n[info] VRAM {used:.0f}MB > cap, clearing map")
        tsdf_map.clear()
    return used, total_mb


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser(
        description="3D object location estimation: FFS + nvblox + YOLOE",
    )

    # ovd_client
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=21213)

    # FFS
    default_model = os.path.join(
        _PROJECT_ROOT, "ffs", "weights", "23-36-37",
        "model_best_bp2_serialize.pth",
    )
    ap.add_argument("--model_path", default=default_model)
    ap.add_argument("--valid_iters", type=int, default=4)
    ap.add_argument("--max_disp", type=int, default=96)
    ap.add_argument("--scale", type=float, default=0.5,
                    help="Downscale factor for input frames.")

    # nvblox — geometry
    ap.add_argument("--voxel_size", type=float, default=0.05,
                    help="TSDF voxel size in metres.")
    ap.add_argument("--max_depth", type=float, default=10.0,
                    help="Clamp depth above this (metres).")
    ap.add_argument("--min_depth", type=float, default=0.2,
                    help="Clamp depth below this (metres).")

    # nvblox — projective integrator
    ap.add_argument("--max_integ_dist", type=float, default=10.0)
    ap.add_argument("--trunc_dist_vox", type=float, default=3.0)
    ap.add_argument("--max_weight", type=float, default=3.0)
    ap.add_argument("--weighting_mode", default="constant",
                    choices=list(WEIGHTING_MODES.keys()))
    ap.add_argument("--invalid_depth_decay", type=float, default=0.9)

    # nvblox — mesh
    ap.add_argument("--mesh_every", type=int, default=5)
    ap.add_argument("--mesh_min_weight", type=float, default=0.1)
    ap.add_argument("--no_mesh_weld", action="store_true")

    # nvblox — decay
    ap.add_argument("--decay_every", type=int, default=100)
    ap.add_argument("--decay_factor", type=float, default=0.95)
    ap.add_argument("--decay_threshold", type=float, default=0.001)

    # VRAM
    ap.add_argument("--max_vram_mb", type=float, default=7000)

    # YOLOE
    ap.add_argument("--yoloe_model", default="small",
                    choices=["small", "medium", "large", "giant"])
    ap.add_argument("--phrases", nargs="+",
                    default=["hand", "people", "head", "chair", "bench"])
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--retina_masks", action="store_true", default=True,
                    help="Full-resolution masks (on by default).")
    ap.add_argument("--no_retina_masks", dest="retina_masks",
                    action="store_false")
    ap.add_argument("--no_tracking", action="store_true")
    ap.add_argument("--max_det", type=int, default=16)

    # YOLOE tracker (passed through to _build_tracker_yaml)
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

    # 3D estimation
    ap.add_argument("--depth_tolerance", type=float, default=0.3,
                    help="Max |D_map - D_live| to keep a pixel (metres).")
    ap.add_argument("--no_depth_gate", action="store_true",
                    help="Disable live-depth gating.")
    ap.add_argument("--min_object_pixels", type=int, default=50,
                    help="Min valid pixels per mask for 3D estimate.")
    ap.add_argument("--weiszfeld_iters", type=int, default=20)
    ap.add_argument("--render_max_steps", type=int, default=100,
                    help="Sphere-tracing steps for D_map rendering.")

    # Display / output
    ap.add_argument("--alpha", type=float, default=0.45,
                    help="Segmentation mask overlay opacity.")
    ap.add_argument("--no_viewer", action="store_true",
                    help="Disable Open3D 3D mesh viewer.")
    ap.add_argument("--save", default="",
                    help="Save final mesh to this path on exit.")
    ap.add_argument("--device", default="auto")

    return ap.parse_args()


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run_demo(args):
    device = auto_device(args.device)
    torch.autograd.set_grad_enabled(False)
    print(f"[info] device={device}  scale={args.scale}  "
          f"voxel_size={args.voxel_size}m")

    # -- Build pipeline components ----------------------------------------
    depth_est = FFSDepthEstimator(args.model_path, device,
                                  args.valid_iters, args.max_disp)
    tsdf_map = TSDFMap(args)
    locator = ObjectLocator(
        depth_tolerance=args.depth_tolerance,
        min_pixels=args.min_object_pixels,
        weiszfeld_iters=args.weiszfeld_iters,
        gate_with_live=not args.no_depth_gate,
    )

    tracker_yaml = None if args.no_tracking else _build_tracker_yaml(args)
    segmenter = YoloeSegmenter(
        checkpoint=_MODEL_MAP[args.yoloe_model],
        conf=args.conf, iou=args.iou, half=True,
        max_det=args.max_det, retina_masks=args.retina_masks,
        tracker_yaml=tracker_yaml,
    )
    segmenter.set_phrases(args.phrases)
    prompt_colors = make_prompt_colors(args.phrases)

    viewer = _NoViewer() if args.no_viewer else MeshViewer()
    fps = FPSTracker()
    frame_count = 0
    tsdf_blocks = 0
    vram_used_mb = vram_total_mb = 0.0

    # -- Connect to OVD and run -------------------------------------------
    client = Client(host=args.host, port=args.port)
    reader = None

    try:
        client.connect()
        with client.frame_stream() as frames:
            cam = CameraState.from_client(client, args.scale)
            print(f"[info] baseline={cam.baseline:.4f}m  "
                  f"fx={cam.fx:.1f}  fy={cam.fy:.1f}")

            reader = StereoFrameReader(frames, scale=args.scale)
            CV_WIN = "Object 3D estimation (press q to quit)"
            cv2.namedWindow(CV_WIN, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(CV_WIN, 960, 540)

            while viewer.alive:
                pair = reader.get()
                if pair is None:
                    time.sleep(0.001)
                    continue

                left_rgb, right_rgb, frame = pair
                H, W = left_rgb.shape[:2]
                fps.tick()

                # 1. Depth
                D_live = depth_est.estimate(left_rgb, right_rgb, cam,
                                            args.min_depth, args.max_depth)
                # 2. Pose
                t_w_c = cam.get_pose(client, frame)

                # 3. TSDF integrate
                color_gpu = torch.as_tensor(left_rgb, device=device)
                tsdf_map.integrate(D_live, color_gpu, t_w_c, cam)
                frame_count += 1

                # 4. Segment
                yoloe_result = segmenter.infer_frame(left_rgb)

                # 5. Render stable map depth
                D_map = tsdf_map.render_depth(t_w_c, cam, H, W,
                                              args.render_max_steps)

                # 6. Locate objects
                positions = locator.locate(
                    D_map, yoloe_result.all_detections,
                    cam, t_w_c, H, W,
                    D_live=D_live,
                )
                fps.tock()

                # -- Visualise --------------------------------------------
                vis = overlay_detections(
                    cv2.cvtColor(left_rgb, cv2.COLOR_RGB2BGR),
                    yoloe_result, prompt_colors, alpha=args.alpha,
                )
                draw_positions(vis, positions, prompt_colors, H)
                draw_depth_inset(vis, D_map)

                if frame_count % 10 == 0:
                    tsdf_blocks = tsdf_map.num_blocks()
                    vram_used_mb, vram_total_mb = check_vram(
                        tsdf_map, args.max_vram_mb)

                n_est = sum(1 for op in positions
                            if op.world_pos is not None)
                draw_hud(vis, fps.fps, frame_count, tsdf_blocks,
                         n_est, yoloe_result.count,
                         vram_used_mb, vram_total_mb)

                cv2.imshow(CV_WIN, vis)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break

                if frame_count % 30 == 0:
                    log_positions(frame_count, positions)

                # Maintenance
                if args.decay_every > 0 and frame_count % args.decay_every == 0:
                    tsdf_map.decay()
                if frame_count % args.mesh_every == 0:
                    viewer.update(tsdf_map.update_mesh().to_open3d())

    finally:
        print()
        if reader is not None:
            reader.stop()
        if args.save and frame_count > 0:
            print(f"[info] Saving mesh to {args.save} ...")
            tsdf_map.save_mesh(args.save)
            print(f"[info] Saved ({args.save})")
        viewer.close()
        cv2.destroyAllWindows()
        client.disconnect()
        print(f"[info] Processed {frame_count} frames")


def main():
    run_demo(parse_args())


if __name__ == "__main__":
    main()
