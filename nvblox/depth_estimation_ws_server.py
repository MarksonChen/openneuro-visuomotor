#!/usr/bin/env python3
"""
FFS stereo depth + nvblox TSDF fusion over WebSocket.

Runs on a GPU-equipped cloud instance (vast.ai, RunPod, Lambda, etc.).
The client opens a WebSocket, sends an INIT message with camera + TSDF
config, then streams stereo frames.  The server returns TSDF-fused depth
maps (and optionally live FFS depth + resized stereo JPEGs).

Endpoints:
    GET       /health   Server health / VRAM stats
    WebSocket /ws       Main processing endpoint (binary protocol)

Protocol: see depth_ws_protocol.py

Run:
    python depth_estimation_ws_server.py --model_path /path/to/ffs.pth
    python depth_estimation_ws_server.py --port 8080 --host 0.0.0.0
"""

from __future__ import annotations

import asyncio
import os
import sys
import argparse
import logging
from dataclasses import dataclass

os.environ.setdefault("GLOG_minloglevel", "1")

import numpy as np
import cv2
import torch

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from contextlib import asynccontextmanager

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
for _p in (_PROJECT_ROOT, _SCRIPT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.utils.utils import InputPadder  # noqa: E402

from nvblox_torch.mapper import Mapper  # noqa: E402
from nvblox_torch.mapper_params import MapperParams  # noqa: E402
from nvblox_torch.sensor import Sensor  # noqa: E402
from nvblox_torch.projective_integrator_types import (  # noqa: E402
    ProjectiveIntegratorType,
)
from nvblox_torch.rendering import render_depth_image  # noqa: E402

import depth_ws_protocol as proto  # noqa: E402

logger = logging.getLogger("depth_ws_server")

WEIGHTING_MODES = {
    "constant": "kConstantWeight",
    "inverse_square": "kInverseSquareWeight",
    "inverse_square_tsdf_distance": "kInverseSquareTsdfDistanceWeight",
}


# ---------------------------------------------------------------------------
# Camera params
# ---------------------------------------------------------------------------

@dataclass
class CameraParams:
    fx: float
    fy: float
    cx: float
    cy: float
    baseline: float

    def __post_init__(self):
        self.K = np.array(
            [[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]],
            dtype=np.float32,
        )
        self.K_torch = torch.tensor(self.K, dtype=torch.float32)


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
                 cam: CameraParams,
                 min_depth: float, max_depth: float) -> torch.Tensor:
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
        disp = self._padder.unpad(disp.float()).detach().reshape(H, W)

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

    def __init__(self, *, voxel_size: float, max_integ_dist: float,
                 trunc_dist_vox: float, max_weight: float,
                 weighting_mode: str, invalid_depth_decay: float,
                 mesh_min_weight: float, no_mesh_weld: bool,
                 decay_factor: float, decay_threshold: float):
        params = MapperParams()

        proj = params.get_projective_integrator_params()
        proj._c_params.set_projective_integrator_max_integration_distance_m(
            max_integ_dist)
        proj._c_params.set_projective_integrator_truncation_distance_vox(
            trunc_dist_vox)
        proj._c_params.set_projective_integrator_max_weight(max_weight)
        proj._c_params.set_projective_integrator_weighting_mode(
            WEIGHTING_MODES[weighting_mode])
        proj._c_params.set_projective_tsdf_integrator_invalid_depth_decay_factor(
            invalid_depth_decay)
        params.set_projective_integrator_params(proj)

        mesh_p = params.get_mesh_integrator_params()
        mesh_p._c_params.set_mesh_integrator_min_weight(mesh_min_weight)
        mesh_p._c_params.set_mesh_integrator_weld_vertices(not no_mesh_weld)
        params.set_mesh_integrator_params(mesh_p)

        decay_p = params.get_tsdf_decay_integrator_params()
        decay_p._c_params.set_tsdf_decay_factor(decay_factor)
        decay_p._c_params.set_tsdf_decayed_weight_threshold(decay_threshold)
        params.set_tsdf_decay_integrator_params(decay_p)

        self._mapper = Mapper(
            voxel_sizes_m=voxel_size,
            integrator_types=ProjectiveIntegratorType.TSDF,
            mapper_parameters=params,
        )
        self._max_integ_dist = max_integ_dist
        self._sensor: Sensor | None = None

    def _ensure_sensor(self, cam: CameraParams, W: int, H: int):
        if self._sensor is not None:
            return
        self._sensor = Sensor.from_camera(
            fu=cam.fx, fv=cam.fy, cu=cam.cx, cv=cam.cy,
            width=W, height=H,
        )

    def integrate(self, depth: torch.Tensor, color: torch.Tensor,
                  t_w_c: torch.Tensor, cam: CameraParams):
        H, W = depth.shape
        self._ensure_sensor(cam, W, H)
        self._mapper.add_depth_frame(depth, t_w_c, self._sensor)
        self._mapper.add_color_frame(color, t_w_c, self._sensor)

    def render_depth(self, t_w_c: torch.Tensor, cam: CameraParams,
                     H: int, W: int, max_steps: int = 100) -> torch.Tensor:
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

    def clear(self):
        self._mapper.clear()


# ---------------------------------------------------------------------------
# Session (per-connection state)
# ---------------------------------------------------------------------------

@dataclass
class Session:
    cam: CameraParams
    tsdf: TSDFMap
    width: int
    height: int
    min_depth: float
    max_depth: float
    render_max_steps: int
    jpeg_quality: int
    frame_count: int = 0


# ---------------------------------------------------------------------------
# VRAM helpers
# ---------------------------------------------------------------------------

def _vram_info() -> tuple[float, float]:
    """Return (used_mb, total_mb). (0, 0) if not CUDA."""
    try:
        free, total = torch.cuda.mem_get_info()
        return (total - free) / (1024 * 1024), total / (1024 * 1024)
    except Exception:
        return 0.0, 0.0


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

_ffs: FFSDepthEstimator | None = None
_device: torch.device = torch.device("cpu")
_gpu_lock: asyncio.Lock | None = None
_server_args = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _ffs, _device, _gpu_lock
    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.autograd.set_grad_enabled(False)
    _gpu_lock = asyncio.Lock()
    logger.info("Loading FFS model from %s on %s",
                _server_args.model_path, _device)
    _ffs = FFSDepthEstimator(
        _server_args.model_path, _device,
        _server_args.valid_iters, _server_args.max_disp,
    )
    logger.info("FFS model loaded — warming up CUDA kernels …")
    _dummy_cam = CameraParams(fx=320, fy=320, cx=256, cy=256, baseline=0.063)
    _ffs.estimate(
        np.zeros((512, 512, 3), dtype=np.uint8),
        np.zeros((512, 512, 3), dtype=np.uint8),
        _dummy_cam, 0.2, 10.0,
    )
    logger.info("Warmup done — server ready")
    yield


app = FastAPI(title="Depth Estimation WS Server", lifespan=lifespan)


@app.get("/health")
async def health():
    used, total = _vram_info()
    return {
        "status": "ok",
        "device": str(_device),
        "vram_used_mb": round(used, 1),
        "vram_total_mb": round(total, 1),
    }


# ---------------------------------------------------------------------------
# Frame processing (runs in thread via asyncio.to_thread)
# ---------------------------------------------------------------------------

def _process_frame(
    session: Session,
    left_jpeg: bytes,
    right_jpeg: bytes,
    pose: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bytes | None, bytes | None, bool]:
    """Run FFS + TSDF integrate + render.  Returns numpy arrays on CPU."""
    cam = session.cam

    # Decode JPEGs → RGB
    left_rgb = cv2.cvtColor(
        cv2.imdecode(np.frombuffer(left_jpeg, np.uint8), cv2.IMREAD_COLOR),
        cv2.COLOR_BGR2RGB,
    )
    right_rgb = cv2.cvtColor(
        cv2.imdecode(np.frombuffer(right_jpeg, np.uint8), cv2.IMREAD_COLOR),
        cv2.COLOR_BGR2RGB,
    )
    H, W = left_rgb.shape[:2]

    t_w_c = torch.tensor(pose, dtype=torch.float32)

    # 1. FFS → D_live
    D_live = _ffs.estimate(left_rgb, right_rgb, cam,
                           session.min_depth, session.max_depth)

    # 2. TSDF integrate
    color_gpu = torch.as_tensor(left_rgb, device=_device)
    session.tsdf.integrate(D_live, color_gpu, t_w_c, cam)

    # 3. Sphere-trace → D_map
    D_map = session.tsdf.render_depth(t_w_c, cam, H, W,
                                      session.render_max_steps)

    session.frame_count += 1

    d_map_np = D_map.detach().cpu().numpy()
    d_live_np = D_live.detach().cpu().numpy()

    # Encode resized stereo back as JPEG for client
    q = session.jpeg_quality
    left_bgr = cv2.cvtColor(left_rgb, cv2.COLOR_RGB2BGR)
    right_bgr = cv2.cvtColor(right_rgb, cv2.COLOR_RGB2BGR)
    _, left_out = cv2.imencode(".jpg", left_bgr,
                               [cv2.IMWRITE_JPEG_QUALITY, q])
    _, right_out = cv2.imencode(".jpg", right_bgr,
                                [cv2.IMWRITE_JPEG_QUALITY, q])

    # VRAM check
    used, total = _vram_info()
    vram_warn = (_server_args.vram_warning_mb > 0
                 and used > _server_args.vram_warning_mb)

    return d_map_np, d_live_np, bytes(left_out), bytes(right_out), vram_warn


# ---------------------------------------------------------------------------
# WebSocket handler
# ---------------------------------------------------------------------------

@app.websocket("/ws")
async def ws_handler(ws: WebSocket):
    await ws.accept()
    session: Session | None = None
    logger.info("WebSocket connected")

    try:
        # ---- Wait for INIT --------------------------------------------------
        init_data = await ws.receive_bytes()
        tag = proto.msg_tag(init_data)
        if tag != proto.MSG_INIT:
            await ws.send_bytes(
                proto.pack_error(f"Expected INIT (0x01), got 0x{tag:02x}"))
            await ws.close()
            return

        cfg = proto.unpack_init(init_data)
        cam = CameraParams(
            fx=cfg["fx"], fy=cfg["fy"],
            cx=cfg["cx"], cy=cfg["cy"],
            baseline=cfg["baseline"],
        )
        tsdf = TSDFMap(
            voxel_size=cfg.get("voxel_size", 0.05),
            max_integ_dist=cfg.get("max_integ_dist", 10.0),
            trunc_dist_vox=cfg.get("trunc_dist_vox", 3.0),
            max_weight=cfg.get("max_weight", 3.0),
            weighting_mode=cfg.get("weighting_mode", "constant"),
            invalid_depth_decay=cfg.get("invalid_depth_decay", 0.9),
            mesh_min_weight=cfg.get("mesh_min_weight", 0.1),
            no_mesh_weld=cfg.get("no_mesh_weld", False),
            decay_factor=cfg.get("decay_factor", 0.95),
            decay_threshold=cfg.get("decay_threshold", 0.001),
        )
        session = Session(
            cam=cam, tsdf=tsdf,
            width=cfg.get("width", 512),
            height=cfg.get("height", 512),
            min_depth=cfg.get("min_depth", 0.2),
            max_depth=cfg.get("max_depth", 10.0),
            render_max_steps=cfg.get("render_max_steps", 100),
            jpeg_quality=cfg.get("jpeg_quality", 90),
        )

        used, total = _vram_info()
        await ws.send_bytes(proto.pack_init_ack({
            "status": "ok",
            "vram_used_mb": round(used, 1),
            "vram_total_mb": round(total, 1),
        }))
        logger.info("Session created: %dx%d voxel=%.3fm",
                     session.width, session.height,
                     cfg.get("voxel_size", 0.05))

        # ---- Message loop ----------------------------------------------------
        while True:
            data = await ws.receive_bytes()
            tag = proto.msg_tag(data)

            if tag == proto.MSG_FRAME:
                left_jpeg, right_jpeg, pose = proto.unpack_frame(data)
                try:
                    async with _gpu_lock:
                        d_map, d_live, lj, rj, vwarn = (
                            await asyncio.to_thread(
                                _process_frame, session,
                                left_jpeg, right_jpeg, pose,
                            )
                        )
                    result = proto.pack_frame_result(
                        height=d_map.shape[0],
                        width=d_map.shape[1],
                        d_map=d_map,
                        d_live=d_live,
                        left_jpeg=lj,
                        right_jpeg=rj,
                        vram_warning=vwarn,
                    )
                    await ws.send_bytes(result)
                except torch.cuda.OutOfMemoryError:
                    logger.warning("CUDA OOM -- clearing TSDF map")
                    session.tsdf.clear()
                    await ws.send_bytes(
                        proto.pack_error("CUDA OOM: map cleared"))
                except Exception as exc:
                    logger.exception("Frame processing error")
                    await ws.send_bytes(proto.pack_error(str(exc)))

            elif tag == proto.MSG_DECAY:
                session.tsdf.decay()
                await ws.send_bytes(proto.pack_decay_ack())

            elif tag == proto.MSG_CLEAR:
                session.tsdf.clear()
                await ws.send_bytes(proto.pack_clear_ack())

            elif tag == proto.MSG_CLOSE:
                logger.info("Client sent CLOSE")
                break

            else:
                await ws.send_bytes(
                    proto.pack_error(f"Unknown tag 0x{tag:02x}"))

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected")
    except Exception:
        logger.exception("WebSocket handler error")
    finally:
        if session is not None:
            session.tsdf.clear()
            logger.info("Session cleaned up (%d frames processed)",
                        session.frame_count)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser(
        description="FFS + nvblox TSDF depth server (WebSocket)",
    )
    default_model = os.path.join(
        _PROJECT_ROOT, "ffs", "weights", "23-36-37",
        "model_best_bp2_serialize.pth",
    )
    ap.add_argument("--model_path", default=default_model,
                    help="Path to serialised FFS model checkpoint.")
    ap.add_argument("--valid_iters", type=int, default=4,
                    help="FFS GRU refinement iterations.")
    ap.add_argument("--max_disp", type=int, default=96,
                    help="FFS maximum disparity search range.")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--vram_warning_mb", type=float, default=7000,
                    help="Warn client when VRAM usage exceeds this (MB).")
    return ap.parse_args()


if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    _server_args = parse_args()
    uvicorn.run(app, host=_server_args.host, port=_server_args.port,
                ws_max_size=16 * 1024 * 1024)  # 16 MB
