#!/usr/bin/env python3
"""
Live 3D reconstruction demo — FFS depth + nvblox TSDF + ovd_client.

Reads binocular frames from the OpenVR virtual driver, estimates depth
with Fast-FoundationStereo, feeds RGB-D into nvblox for TSDF fusion,
and visualises the resulting mesh in an Open3D window.

Run:
    uv run nvblox/nvblox_demo.py
    DISPLAY=:0 WAYLAND_DISPLAY= uv run nvblox/nvblox_demo.py
    uv run nvblox/nvblox_demo.py --scale 0.5 --voxel_size 0.02
    uv run nvblox/nvblox_demo.py --mesh_every 10 --save mesh.ply

    DISPLAY=:0 WAYLAND_DISPLAY= PATH=/usr/local/cuda-12.8/bin:$PATH \
        PYTHONPATH=libs/nvblox/nvblox_torch uv run nvblox/nvblox_demo.py \
        --scale 1.0 --valid_iters 4 --max_disp 96 --voxel_size 0.05 \
        --min_depth 0.2 --max_depth 10.0 --max_integ_dist 10.0 \
        --trunc_dist_vox 3 --max_weight 2.0 --weighting_mode constant \
        --invalid_depth_decay 0.9 --mesh_every 5 --mesh_min_weight 0.1 \
        --decay_every 100 --decay_factor 0.95
    

Quit: press 'q' in the OpenCV window, or close the Open3D viewer.

Parameters reference (all tunable via CLI flags):
  --scale               FFS input downscale factor; 0.5 = half res, faster; 1.0 = full quality
  --valid_iters         FFS GRU refinement steps; fewer = faster, more = better depth
  --max_disp            FFS maximum disparity search range in pixels
  --voxel_size          Side length of each TSDF voxel in metres; smaller = finer detail, more VRAM
  --max_depth           Depth values above this (metres) are zeroed before integration
  --min_depth           Depth values below this (metres) are zeroed before integration
  --max_integ_dist      nvblox internal max integration distance (metres); depth beyond this is ignored
  --trunc_dist_vox      TSDF truncation band in voxels; surface influence region = trunc_dist_vox * voxel_size
  --max_weight          Max accumulated weight per voxel; lower = adapts faster, higher = more stable
  --weighting_mode      How depth observations are weighted: constant, inverse_square, inverse_square_tsdf_distance
  --invalid_depth_decay Factor to decay voxels seen through with invalid depth; -1 = disabled
  --mesh_min_weight     Minimum voxel weight to include in extracted mesh; filters low-confidence geometry
  --no_mesh_weld        Disable welding of duplicate mesh vertices (welding is on by default)
  --mesh_every          Mesh is re-extracted every N frames; lower = smoother viz, higher = faster loop
  --decay_factor        Per-call weight multiplier when mapper.decay() is used; 0.95 = slow forget
  --decay_threshold     Voxels below this weight are deallocated during decay
  --max_vram_mb         Clear the entire map when VRAM exceeds this (MB); 0 = no limit
  --no_viewer           Disable the Open3D 3D mesh viewer window
  --save                Save final mesh to this file path on exit (e.g. mesh.ply)
"""

from __future__ import annotations

import os
import sys
import argparse
import threading
import time

os.environ.setdefault("GLOG_minloglevel", "1")

import numpy as np
import cv2
import torch

# ---------------------------------------------------------------------------
# Path setup — mirrors ffs_demo.py
# ---------------------------------------------------------------------------

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
_NVBLOX_TORCH_ROOT = os.path.join(_PROJECT_ROOT, "libs", "nvblox", "nvblox_torch")

if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
if _NVBLOX_TORCH_ROOT not in sys.path:
    sys.path.insert(0, _NVBLOX_TORCH_ROOT)

from core.utils.utils import InputPadder          # noqa: E402
from Utils import vis_disparity                    # noqa: E402
from utils import FPSTracker, auto_device          # noqa: E402
from ovd_client import Client, Frame               # noqa: E402

from nvblox_torch.mapper import Mapper, QueryType  # noqa: E402
from nvblox_torch.mapper_params import MapperParams  # noqa: E402
from nvblox_torch.sensor import Sensor             # noqa: E402
from nvblox_torch.projective_integrator_types import ProjectiveIntegratorType  # noqa: E402

WEIGHTING_MODES = {
    "constant": "kConstantWeight",
    "inverse_square": "kInverseSquareWeight",
    "inverse_square_tsdf_distance": "kInverseSquareTsdfDistanceWeight",
}


# ---------------------------------------------------------------------------
# OVD stereo frame reader (from ffs_demo)
# ---------------------------------------------------------------------------

def _eye_to_rgb(data: bytes, width: int, height: int, scale: float = 1.0) -> np.ndarray:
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
            left = _eye_to_rgb(frame.left, frame.width, frame.height, self._scale)
            right = _eye_to_rgb(frame.right, frame.width, frame.height, self._scale)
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
# Open3D live mesh viewer (runs in its own thread)
# ---------------------------------------------------------------------------

class MeshViewer:
    """Non-blocking Open3D mesh viewer that updates in a background thread."""

    def __init__(self):
        import open3d as o3d
        self._o3d = o3d
        self._lock = threading.Lock()
        self._mesh: o3d.geometry.TriangleMesh | None = None
        self._updated = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        o3d = self._o3d
        vis = o3d.visualization.Visualizer()
        try:
            vis.create_window("nvblox TSDF mesh", width=1280, height=720)
        except Exception as e:
            print(f"[warn] Could not create Open3D window: {e}")
            self._stop.set()
            return

        opt = vis.get_render_option()
        if opt is not None:
            opt.mesh_show_back_face = True

        current_mesh = o3d.geometry.TriangleMesh()
        vis.add_geometry(current_mesh)

        first_update = True

        while not self._stop.is_set():
            with self._lock:
                if self._updated and self._mesh is not None:
                    current_mesh.vertices = self._mesh.vertices
                    current_mesh.triangles = self._mesh.triangles
                    current_mesh.vertex_colors = self._mesh.vertex_colors
                    current_mesh.vertex_normals = self._mesh.vertex_normals
                    self._updated = False
                    need_update = True
                else:
                    need_update = False

            if need_update:
                vis.update_geometry(current_mesh)
                if first_update:
                    vis.reset_view_point(True)
                    first_update = False

            if not vis.poll_events():
                self._stop.set()
                break
            vis.update_renderer()
            time.sleep(0.016)  # ~60 Hz

        vis.destroy_window()

    def update(self, o3d_mesh):
        with self._lock:
            self._mesh = o3d_mesh
            self._updated = True

    @property
    def alive(self) -> bool:
        return not self._stop.is_set()

    def close(self):
        self._stop.set()


class _NoViewer:
    """Stub viewer when --no_viewer is used."""

    def update(self, o3d_mesh):
        pass

    @property
    def alive(self) -> bool:
        return True

    def close(self):
        pass


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser(
        description="Real-time 3D reconstruction: FFS depth + nvblox TSDF",
    )

    # ovd_client
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=21213)

    # FFS model
    default_model = os.path.join(
        _PROJECT_ROOT, "ffs", "weights", "23-36-37", "model_best_bp2_serialize.pth",
    )
    ap.add_argument("--model_path", default=default_model)
    ap.add_argument("--valid_iters", type=int, default=4)
    ap.add_argument("--max_disp", type=int, default=192)
    ap.add_argument("--scale", type=float, default=0.5,
                    help="Downscale factor for input frames.")

    # nvblox — geometry
    ap.add_argument("--voxel_size", type=float, default=0.02,
                    help="TSDF voxel size in metres (smaller = finer but more VRAM).")
    ap.add_argument("--max_depth", type=float, default=5.0,
                    help="Clamp depth values above this (metres) before integration.")
    ap.add_argument("--min_depth", type=float, default=0.1,
                    help="Clamp depth values below this (metres) before integration.")

    # nvblox — projective integrator
    ap.add_argument("--max_integ_dist", type=float, default=7.0,
                    help="nvblox max integration distance in metres.")
    ap.add_argument("--trunc_dist_vox", type=float, default=4.0,
                    help="TSDF truncation distance in voxels.")
    ap.add_argument("--max_weight", type=float, default=5.0,
                    help="Max accumulated voxel weight (lower = adapts faster).")
    ap.add_argument("--weighting_mode", default="inverse_square",
                    choices=list(WEIGHTING_MODES.keys()),
                    help="Observation weighting mode.")
    ap.add_argument("--invalid_depth_decay", type=float, default=-1.0,
                    help="Decay factor for voxels seen with invalid depth (-1 = disabled).")

    # nvblox — mesh extraction
    ap.add_argument("--mesh_every", type=int, default=10,
                    help="Update mesh visualisation every N frames.")
    ap.add_argument("--mesh_min_weight", type=float, default=1e-4,
                    help="Min voxel weight to include in extracted mesh.")
    ap.add_argument("--no_mesh_weld", action="store_true",
                    help="Disable welding of duplicate mesh vertices.")

    # nvblox — decay (applied if --decay_every > 0)
    ap.add_argument("--decay_every", type=int, default=0,
                    help="Run TSDF decay every N frames (0 = never).")
    ap.add_argument("--decay_factor", type=float, default=0.95,
                    help="Per-call weight multiplier during decay.")
    ap.add_argument("--decay_threshold", type=float, default=0.001,
                    help="Voxels below this weight are removed during decay.")

    # VRAM management
    ap.add_argument("--max_vram_mb", type=float, default=0,
                    help="Clear the map when VRAM usage exceeds this (MB). 0 = no limit.")

    # Output
    ap.add_argument("--save", default="", help="Save final mesh to this path (e.g. mesh.ply).")
    ap.add_argument("--no_viewer", action="store_true",
                    help="Disable Open3D mesh viewer (still shows 2D depth overlay).")
    ap.add_argument("--device", default="auto")

    return ap.parse_args()


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run_demo(args):
    device = auto_device(args.device)
    print(f"[info] device={device}  scale={args.scale}  voxel_size={args.voxel_size}m")

    # -- load FFS model -------------------------------------------------------
    print("[info] Loading FFS model …")
    model = torch.load(args.model_path, map_location="cpu", weights_only=False)
    model.args.valid_iters = args.valid_iters
    model.args.max_disp = args.max_disp
    model.to(device).eval()
    torch.autograd.set_grad_enabled(False)

    # -- create nvblox mapper -------------------------------------------------
    mapper_params = MapperParams()

    proj = mapper_params.get_projective_integrator_params()
    proj._c_params.set_projective_integrator_max_integration_distance_m(args.max_integ_dist)
    proj._c_params.set_projective_integrator_truncation_distance_vox(args.trunc_dist_vox)
    proj._c_params.set_projective_integrator_max_weight(args.max_weight)
    proj._c_params.set_projective_integrator_weighting_mode(
        WEIGHTING_MODES[args.weighting_mode])
    proj._c_params.set_projective_tsdf_integrator_invalid_depth_decay_factor(
        args.invalid_depth_decay)
    mapper_params.set_projective_integrator_params(proj)

    mesh_p = mapper_params.get_mesh_integrator_params()
    mesh_p._c_params.set_mesh_integrator_min_weight(args.mesh_min_weight)
    mesh_p._c_params.set_mesh_integrator_weld_vertices(not args.no_mesh_weld)
    mapper_params.set_mesh_integrator_params(mesh_p)

    decay_p = mapper_params.get_tsdf_decay_integrator_params()
    decay_p._c_params.set_tsdf_decay_factor(args.decay_factor)
    decay_p._c_params.set_tsdf_decayed_weight_threshold(args.decay_threshold)
    mapper_params.set_tsdf_decay_integrator_params(decay_p)

    mapper = Mapper(
        voxel_sizes_m=args.voxel_size,
        integrator_types=ProjectiveIntegratorType.TSDF,
        mapper_parameters=mapper_params,
    )
    print(f"[info] nvblox mapper created (voxel_size={args.voxel_size}m, "
          f"trunc={args.trunc_dist_vox}vox, max_weight={args.max_weight}, "
          f"max_integ_dist={args.max_integ_dist}m)")

    # -- Open3D viewer --------------------------------------------------------
    viewer = _NoViewer() if args.no_viewer else MeshViewer()

    fps = FPSTracker()
    frame_count = 0
    tsdf_blocks = 0
    vram_used_mb = vram_total_mb = 0.0
    nvblox_sensor = None

    # GPU buffers (allocated on first frame)
    t0_buf = t1_buf = padder = None
    frame_H = frame_W = 0

    # -- connect to VR driver -------------------------------------------------
    client = Client(host=args.host, port=args.port)
    reader = None

    try:
        client.connect()
        with client.frame_stream() as frames:
            K_native = client.get_intrinsics().astype(np.float32)
            baseline = client._camera.ipd

            K = K_native.copy()
            K[:2] *= args.scale

            print(f"[info] baseline={baseline:.4f}m  fx(scaled)={K[0,0]:.1f}")
            print("[info] First inference may be slow (torch.compile warmup) …")

            reader = StereoFrameReader(frames, scale=args.scale)

            CV_WINDOW = "nvblox demo -- depth (press q to quit)"
            cv2.namedWindow(CV_WINDOW, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(CV_WINDOW, 720, 720)

            while viewer.alive:
                pair = reader.get()
                if pair is None:
                    time.sleep(0.001)
                    continue

                left_rgb, right_rgb, frame = pair
                H, W = left_rgb.shape[:2]

                fps.tick()

                # -- one-time setup on first frame ----------------------------
                if t0_buf is None or H != frame_H or W != frame_W:
                    frame_H, frame_W = H, W
                    t0_buf = torch.empty(1, 3, H, W, dtype=torch.float32, device=device)
                    t1_buf = torch.empty(1, 3, H, W, dtype=torch.float32, device=device)
                    padder = InputPadder(t0_buf.shape, divis_by=32, force_square=False)

                    nvblox_sensor = Sensor.from_camera(
                        fu=float(K[0, 0]),
                        fv=float(K[1, 1]),
                        cu=float(K[0, 2]),
                        cv=float(K[1, 2]),
                        width=W,
                        height=H,
                    )
                    print(f"[info] nvblox sensor: {W}x{H}  "
                          f"fu={K[0,0]:.1f} fv={K[1,1]:.1f} "
                          f"cu={K[0,2]:.1f} cv={K[1,2]:.1f}")

                # -- FFS depth estimation -------------------------------------
                t0_buf.copy_(
                    torch.as_tensor(left_rgb, device=device)
                    .float().permute(2, 0, 1).unsqueeze(0)
                )
                t1_buf.copy_(
                    torch.as_tensor(right_rgb, device=device)
                    .float().permute(2, 0, 1).unsqueeze(0)
                )
                t0_pad, t1_pad = padder.pad(t0_buf, t1_buf)

                with torch.amp.autocast("cuda", enabled=True, dtype=torch.float16):
                    disp = model.forward(
                        t0_pad, t1_pad,
                        iters=args.valid_iters,
                        test_mode=True,
                        optimize_build_volume="pytorch1",
                    )

                disp = padder.unpad(disp.float()).reshape(H, W)

                # -- disparity → depth on GPU (avoids GPU→CPU→GPU round-trip) -
                depth_gpu = torch.where(
                    disp > 1e-3,
                    (K[0, 0] * baseline) / disp,
                    torch.zeros(1, device=device),
                )
                depth_gpu = torch.where(
                    (depth_gpu > args.min_depth) & (depth_gpu < args.max_depth),
                    depth_gpu,
                    torch.zeros(1, device=device),
                )

                # CPU copy only for visualisation
                disp_np = disp.data.cpu().numpy().clip(0, None)

                # -- camera pose (camera-to-world) ----------------------------
                # OVD extrinsics use VR/OpenGL convention (Y up, -Z forward)
                # for the camera local frame, but nvblox's pinhole model uses
                # OpenCV convention (Y down, +Z forward).  Flip Y and Z.
                w2c = client.get_extrinsics(frame, eye=0)
                c2w = np.linalg.inv(w2c).astype(np.float32)
                c2w[:3, 1] *= -1  # flip Y column
                c2w[:3, 2] *= -1  # flip Z column
                t_w_c = torch.from_numpy(c2w).float()  # (4,4) on CPU

                # -- feed into nvblox -----------------------------------------
                color_gpu = torch.as_tensor(left_rgb, device=device)

                mapper.add_depth_frame(depth_gpu, t_w_c, nvblox_sensor)
                mapper.add_color_frame(color_gpu, t_w_c, nvblox_sensor)

                frame_count += 1
                fps.tock()

                # -- optional TSDF decay --------------------------------------
                if args.decay_every > 0 and frame_count % args.decay_every == 0:
                    mapper.decay()

                # -- update mesh periodically ---------------------------------
                if frame_count % args.mesh_every == 0:
                    mapper.update_color_mesh()
                    mesh = mapper.get_color_mesh()
                    o3d_mesh = mesh.to_open3d()
                    viewer.update(o3d_mesh)

                # -- show 2D depth overlay ------------------------------------
                disp_color = vis_disparity(disp_np, color_map=cv2.COLORMAP_TURBO)
                disp_bgr = disp_color[:, :, ::-1].copy()
                left_bgr = cv2.cvtColor(left_rgb, cv2.COLOR_RGB2BGR)
                overlay = cv2.addWeighted(left_bgr, 0.55, disp_bgr, 0.45, 0.0)

                if frame_count % 10 == 0:
                    tsdf_blocks = mapper.tsdf_layer_view().num_blocks()
                    try:
                        nvsmi = torch.cuda.mem_get_info()  # (free, total)
                        vram_used_mb = (nvsmi[1] - nvsmi[0]) / 1024 / 1024
                        vram_total_mb = nvsmi[1] / 1024 / 1024
                    except Exception:
                        vram_used_mb = vram_total_mb = 0.0
                    if args.max_vram_mb > 0 and vram_used_mb > args.max_vram_mb:
                        print(f"[info] VRAM {vram_used_mb:.0f}MB > cap {args.max_vram_mb:.0f}MB, clearing map")
                        mapper.clear()
                cv2.putText(
                    overlay,
                    f"FPS: {fps.fps:.1f}  frames: {frame_count}  "
                    f"blocks: {tsdf_blocks}  VRAM: {vram_used_mb:.0f}/{vram_total_mb:.0f}MB",
                    (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA,
                )
                cv2.imshow(CV_WINDOW, overlay)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break

    finally:
        print()
        if reader is not None:
            reader.stop()

        # Save mesh if requested
        if args.save and frame_count > 0:
            print(f"[info] Saving mesh to {args.save} …")
            mapper.update_color_mesh()
            mesh = mapper.get_color_mesh()
            mesh.save(args.save)
            print(f"[info] Saved ({args.save})")

        viewer.close()
        cv2.destroyAllWindows()
        client.disconnect()
        print(f"[info] Processed {frame_count} frames")


def main():
    run_demo(parse_args())


if __name__ == "__main__":
    main()
