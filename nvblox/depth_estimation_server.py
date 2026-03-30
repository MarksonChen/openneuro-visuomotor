#!/usr/bin/env python3
"""
Depth estimation server -- FFS stereo depth + nvblox TSDF over FastAPI.

Runs on a GPU-equipped cloud instance (RunPod, Lambda, etc.).
The client sends stereo image pairs + camera poses; the server returns
fused depth maps (D_live from FFS, D_map from TSDF sphere-tracing).

Endpoints:
    POST   /session                  Create session (camera + TSDF config)
    POST   /session/{sid}/frame      Process a stereo frame -> D_live + D_map
    POST   /session/{sid}/decay      Run TSDF weight decay
    POST   /session/{sid}/clear      Clear the TSDF map
    GET    /session/{sid}/info       Session stats (frame count, blocks, VRAM)
    DELETE /session/{sid}            Delete session and free GPU memory
    GET    /health                   Server health check

Install:
    pip install fastapi uvicorn python-multipart

Run:
    python depth_estimation_server.py --model_path /path/to/ffs_model.pth
    python depth_estimation_server.py --port 8080 --host 0.0.0.0
"""

from __future__ import annotations

import io
import os
import sys
import json
import uuid
import argparse
import logging
from dataclasses import dataclass, field
from contextlib import asynccontextmanager

os.environ.setdefault("GLOG_minloglevel", "1")

import numpy as np
import cv2
import torch

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import Response
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Path setup (same as demos -- assumes codebase layout is intact)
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

logger = logging.getLogger("depth_server")

WEIGHTING_MODES = {
    "constant": "kConstantWeight",
    "inverse_square": "kInverseSquareWeight",
    "inverse_square_tsdf_distance": "kInverseSquareTsdfDistanceWeight",
}


# ---------------------------------------------------------------------------
# Camera params (server-side -- no ovd_client dependency)
# ---------------------------------------------------------------------------

@dataclass
class CameraParams:
    fx: float
    fy: float
    cx: float
    cy: float
    baseline: float
    K: np.ndarray = field(init=False, repr=False)
    K_torch: torch.Tensor = field(init=False, repr=False)

    def __post_init__(self):
        self.K = np.array(
            [[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]],
            dtype=np.float32,
        )
        self.K_torch = torch.tensor(self.K, dtype=torch.float32)


# ---------------------------------------------------------------------------
# FFS depth estimator (from object_estimation_demo)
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
        disp = self._padder.unpad(disp.float()).reshape(H, W)

        depth = torch.where(disp > 1e-3,
                            (cam.fx * cam.baseline) / disp,
                            torch.zeros(1, device=self._device))
        depth = torch.where((depth > min_depth) & (depth < max_depth),
                            depth,
                            torch.zeros(1, device=self._device))
        return depth


# ---------------------------------------------------------------------------
# TSDF mapper (from object_estimation_demo)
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
# Session state
# ---------------------------------------------------------------------------

@dataclass
class Session:
    id: str
    cam: CameraParams
    tsdf: TSDFMap
    width: int
    height: int
    min_depth: float
    max_depth: float
    frame_count: int = 0


sessions: dict[str, Session] = {}


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

class CreateSessionRequest(BaseModel):
    fx: float
    fy: float
    cx: float
    cy: float
    baseline: float
    width: int
    height: int
    min_depth: float = 0.2
    max_depth: float = 10.0
    voxel_size: float = 0.05
    max_integ_dist: float = 10.0
    trunc_dist_vox: float = 3.0
    max_weight: float = 3.0
    weighting_mode: str = "constant"
    invalid_depth_decay: float = 0.9
    mesh_min_weight: float = 0.1
    no_mesh_weld: bool = False
    decay_factor: float = 0.95
    decay_threshold: float = 0.001


# ---------------------------------------------------------------------------
# Depth packing
# ---------------------------------------------------------------------------

def pack_depths(d_live: np.ndarray, d_map: np.ndarray) -> bytes:
    """Compress two depth maps into a single .npz payload (float16)."""
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        d_live=d_live.astype(np.float16),
        d_map=d_map.astype(np.float16),
    )
    return buf.getvalue()


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

_ffs: FFSDepthEstimator | None = None
_device: torch.device = torch.device("cpu")
_server_args = None  # Set in __main__ before uvicorn.run


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _ffs, _device
    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.autograd.set_grad_enabled(False)
    logger.info("Loading FFS model from %s on %s",
                _server_args.model_path, _device)
    _ffs = FFSDepthEstimator(
        _server_args.model_path, _device,
        _server_args.valid_iters, _server_args.max_disp,
    )
    logger.info("FFS model loaded -- server ready")
    yield
    sessions.clear()


app = FastAPI(title="Depth Estimation Server", lifespan=lifespan)


@app.get("/health")
async def health():
    vram_used = vram_total = 0.0
    try:
        free, total = torch.cuda.mem_get_info()
        vram_used = (total - free) / (1024 * 1024)
        vram_total = total / (1024 * 1024)
    except Exception:
        pass
    return {
        "status": "ok",
        "device": str(_device),
        "sessions": len(sessions),
        "vram_used_mb": round(vram_used, 1),
        "vram_total_mb": round(vram_total, 1),
    }


@app.post("/session")
async def create_session(req: CreateSessionRequest):
    sid = uuid.uuid4().hex[:8]
    cam = CameraParams(
        fx=req.fx, fy=req.fy, cx=req.cx, cy=req.cy,
        baseline=req.baseline,
    )
    tsdf = TSDFMap(
        voxel_size=req.voxel_size,
        max_integ_dist=req.max_integ_dist,
        trunc_dist_vox=req.trunc_dist_vox,
        max_weight=req.max_weight,
        weighting_mode=req.weighting_mode,
        invalid_depth_decay=req.invalid_depth_decay,
        mesh_min_weight=req.mesh_min_weight,
        no_mesh_weld=req.no_mesh_weld,
        decay_factor=req.decay_factor,
        decay_threshold=req.decay_threshold,
    )
    sessions[sid] = Session(
        id=sid, cam=cam, tsdf=tsdf,
        width=req.width, height=req.height,
        min_depth=req.min_depth, max_depth=req.max_depth,
    )
    logger.info("Session %s: %dx%d voxel=%.3fm", sid, req.width, req.height,
                req.voxel_size)
    return {"session_id": sid}


@app.post("/session/{sid}/frame")
async def process_frame(
    sid: str,
    left_image: UploadFile = File(...),
    right_image: UploadFile = File(...),
    pose: str = Form(...),
    render_max_steps: int = Form(100),
):
    """Process one stereo frame: FFS depth + TSDF integrate + render.

    Returns binary .npz with float16 arrays ``d_live`` and ``d_map``.
    """
    s = sessions.get(sid)
    if s is None:
        raise HTTPException(404, f"Session {sid} not found")

    # Decode JPEG images -> RGB numpy
    left_bytes = await left_image.read()
    right_bytes = await right_image.read()

    left_rgb = cv2.cvtColor(
        cv2.imdecode(np.frombuffer(left_bytes, np.uint8), cv2.IMREAD_COLOR),
        cv2.COLOR_BGR2RGB,
    )
    right_rgb = cv2.cvtColor(
        cv2.imdecode(np.frombuffer(right_bytes, np.uint8), cv2.IMREAD_COLOR),
        cv2.COLOR_BGR2RGB,
    )

    # Parse camera-to-world pose (4x4 row-major)
    t_w_c = torch.tensor(json.loads(pose), dtype=torch.float32).reshape(4, 4)

    H, W = left_rgb.shape[:2]

    # 1. FFS stereo -> D_live
    D_live = _ffs.estimate(
        left_rgb, right_rgb, s.cam, s.min_depth, s.max_depth,
    )

    # 2. TSDF integrate (depth + colour)
    color_gpu = torch.as_tensor(left_rgb, device=_device)
    s.tsdf.integrate(D_live, color_gpu, t_w_c, s.cam)

    # 3. Sphere-trace TSDF -> D_map (use actual image dims, not session dims)
    D_map = s.tsdf.render_depth(t_w_c, s.cam, H, W, render_max_steps)

    s.frame_count += 1

    return Response(
        content=pack_depths(D_live.cpu().numpy(), D_map.cpu().numpy()),
        media_type="application/x-numpy-npz",
    )


@app.post("/session/{sid}/decay")
async def decay_session(sid: str):
    s = sessions.get(sid)
    if s is None:
        raise HTTPException(404, f"Session {sid} not found")
    s.tsdf.decay()
    return {"ok": True}


@app.post("/session/{sid}/clear")
async def clear_session(sid: str):
    s = sessions.get(sid)
    if s is None:
        raise HTTPException(404, f"Session {sid} not found")
    s.tsdf.clear()
    return {"ok": True}


@app.get("/session/{sid}/info")
async def session_info(sid: str):
    s = sessions.get(sid)
    if s is None:
        raise HTTPException(404, f"Session {sid} not found")
    vram_used = vram_total = 0.0
    try:
        free, total = torch.cuda.mem_get_info()
        vram_used = (total - free) / (1024 * 1024)
        vram_total = total / (1024 * 1024)
    except Exception:
        pass
    return {
        "session_id": sid,
        "frame_count": s.frame_count,
        "tsdf_blocks": s.tsdf.num_blocks(),
        "vram_used_mb": round(vram_used, 1),
        "vram_total_mb": round(vram_total, 1),
    }


@app.delete("/session/{sid}")
async def delete_session(sid: str):
    s = sessions.pop(sid, None)
    if s is None:
        raise HTTPException(404, f"Session {sid} not found")
    s.tsdf.clear()
    return {"ok": True}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser(
        description="FFS + nvblox depth estimation server",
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
    return ap.parse_args()


if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    _server_args = parse_args()
    uvicorn.run(app, host=_server_args.host, port=_server_args.port)
