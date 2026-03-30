# Depth Estimation WebSocket Server (FFS + nvblox TSDF)

Offloads stereo depth estimation (Fast-FoundationStereo) and TSDF 3D map fusion (nvblox) to a remote GPU server over WebSocket. Designed as a drop-in replacement for OpenNeuro's `StereoDepthEstimator`.

## Requirements

- Ubuntu 24.04
- NVIDIA GPU (compute capability >= 7.5)
- CUDA 13.x drivers (`nvidia-smi` should work)
- Python 3.12
- [uv](https://docs.astral.sh/uv/) package manager

## Setup

```bash
# Install system dependencies
sudo apt-get install -y python3-pip libglib2.0-0 libgl1

# Install uv if you don't have it
curl -LsSf https://astral.sh/uv/install.sh | sh

# Sync all Python dependencies (one command)
UV_SKIP_WHEEL_FILENAME_CHECK=1 uv sync
```

The `UV_SKIP_WHEEL_FILENAME_CHECK=1` env var is needed because the official nvblox_torch wheel from NVIDIA has a version mismatch in its filename (their packaging bug, not ours).

## Running the Server

```bash
UV_SKIP_WHEEL_FILENAME_CHECK=1 uv run python nvblox/depth_estimation_ws_server.py
```

That's it. The server starts on `0.0.0.0:8000` by default.

### Options

```
--host            Bind address (default: 0.0.0.0)
--port            Port (default: 8000)
--model_path      FFS model checkpoint (default: ffs/weights/23-36-37/model_best_bp2_serialize.pth)
--valid_iters     FFS refinement iterations (default: 4)
--max_disp        FFS max disparity (default: 96)
--vram_warning_mb Warn client when VRAM exceeds this (default: 7000)
```

### Example with custom port

```bash
UV_SKIP_WHEEL_FILENAME_CHECK=1 uv run python nvblox/depth_estimation_ws_server.py --port 8765
```

## Health Check

```bash
curl http://localhost:8000/health
```

## Running the Original Demo (local, all-in-one)

```bash
DISPLAY=:0 WAYLAND_DISPLAY= UV_SKIP_WHEEL_FILENAME_CHECK=1 \
    uv run nvblox/object_estimation_demo.py \
    --scale 0.5 --voxel_size 0.05 --phrases hand chair table \
    --yoloe_model small --conf 0.15
```

## Architecture

```
Client (OpenNeuro)                    Server (vast.ai / cloud GPU)
┌──────────────────────┐              ┌──────────────────────────┐
│ RemoteStereoDepth-   │   WebSocket  │ depth_estimation_ws_     │
│ Estimator            │◄────────────►│ server.py                │
│                      │              │                          │
│ sends:               │              │ runs:                    │
│  - stereo JPEGs      │              │  - FFS depth estimation  │
│  - camera pose       │              │  - nvblox TSDF fusion    │
│                      │              │  - sphere-trace render   │
│ receives:            │              │                          │
│  - TSDF depth map    │              │ returns:                 │
│  - resized stereo    │              │  - fused depth (float16) │
└──────────────────────┘              │  - stereo JPEGs          │
                                      └──────────────────────────┘
```

## Protocol

Binary WebSocket protocol defined in `nvblox/depth_ws_protocol.py`. Messages:

| Direction | Message | Purpose |
|-----------|---------|---------|
| client→server | INIT | Session config (camera params, TSDF params) |
| server→client | INIT_ACK | Confirm session created |
| client→server | FRAME | Stereo JPEG pair + 4x4 pose |
| server→client | FRAME_RESULT | Depth maps (float16) + stereo JPEGs |
| client→server | DECAY | Trigger TSDF weight decay |
| client→server | CLEAR | Clear the TSDF map |
| client→server | CLOSE | End session |

## File Structure

```
nvblox/
  depth_ws_protocol.py          # Shared binary protocol (pack/unpack)
  depth_estimation_ws_server.py # FastAPI WebSocket server
  object_estimation_demo.py     # Original all-in-one demo
  nvblox_demo.py                # TSDF demo helpers
yoloe/
  yoloe_demo.py                 # YOLOE segmentation wrapper
utils.py                        # Shared utilities
pyproject.toml                  # Dependencies
```
