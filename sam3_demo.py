#!/usr/bin/env python3
"""
Live SAM3 Video (PCS) demo:
1) Capture frames from webcam OR a URL (e.g., tcp://127.0.0.1:8090)
2) Run SAM3 Video streaming inference with text prompts
3) Overlay instance masks + boxes + labels in real time

Refs (HF docs): Sam3VideoModel/Sam3VideoProcessor streaming mode:
- init_video_session(...)
- add_text_prompt(...)
- per-frame: model(inference_session=..., frame=inputs.pixel_values[0], reverse=False)
- postprocess_outputs(..., original_sizes=inputs.original_sizes)

Setup:
uv init --python 3.12
uv add "transformers[torch]" opencv-python pillow numpy av
uvx hf auth login
uv sync
uv run python sam3_demo.py --source 0 --resolution 336   # Webcam (fastest, ~9x vs default)
uv run python sam3_demo.py --source 0 --resolution 336 --no_overlay --no_display
uv run python sam3_demo.py --source 0 --resolution 336
uv run python sam3_demo.py --source 0 --resolution 560   # Webcam (balanced)
uv run python sam3_demo.py --source tcp://127.0.0.1:8090 --use_pyav --resolution 336  # ffmpeg TCP
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import cv2
import torch
from cv2_enumerate_cameras import enumerate_cameras
from PIL import Image
from transformers import Sam3VideoConfig, Sam3VideoModel, Sam3VideoProcessor


def get_device(device_str: str) -> torch.device:
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_str)


def get_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "mps":
        return torch.float32  # float16 causes NaN in tracker mask decoder on MPS
    return torch.float32


def choose_camera() -> tuple[int, int]:
    """List available cameras, prompt for selection, return (index, backend)."""
    cameras = enumerate_cameras()
    if not cameras:
        raise RuntimeError("No cameras found.")
    print("\nAvailable cameras:\n")
    for i, cam in enumerate(cameras):
        print(f"  [{i}] {cam.name}")
    print()
    while True:
        try:
            choice = int(input(f"Select camera [0-{len(cameras) - 1}]: "))
            if 0 <= choice < len(cameras):
                cam = cameras[choice]
                print(f"  -> {cam.name}\n")
                return cam.index, cam.backend
        except (ValueError, EOFError):
            pass
        print(f"  Enter a number between 0 and {len(cameras) - 1}.")


def open_cv_source(source: str, backend: int | None = None):
    if source.isdigit():
        idx = int(source)
        cap = cv2.VideoCapture(idx, backend) if backend is not None else cv2.VideoCapture(idx)
    else:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 24)
    return cap


def frames_from_cv2(cap):
    while True:
        ok, frame = cap.read()
        if not ok:
            yield None
            continue
        yield frame


def frames_from_pyav(url: str, format_hint: str = "mpegts"):
    import av  # pip install av
    container = av.open(url, format=format_hint)
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    for packet in container.demux(stream):
        for frame in packet.decode():
            yield frame.to_ndarray(format="bgr24")


def center_crop_and_resize(frame_bgr, target_res: int):
    """Center-crop to the largest square, then resize to target_res x target_res."""
    h, w = frame_bgr.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    cropped = frame_bgr[y0 : y0 + side, x0 : x0 + side]
    if side == target_res:
        return cropped
    return cv2.resize(cropped, (target_res, target_res), interpolation=cv2.INTER_AREA)


def make_prompt_colors(prompts):
    # BGR palette
    palette = [
        (0, 255, 0),    # green
        (255, 0, 0),    # blue
        (0, 0, 255),    # red
        (255, 255, 0),  # cyan
        (255, 0, 255),  # magenta
        (0, 255, 255),  # yellow
    ]
    return {p: palette[i % len(palette)] for i, p in enumerate(prompts)}


def overlay_instances(
    frame_bgr,
    processed: dict,
    prompt_colors: dict,
    alpha: float = 0.45,
    score_thresh: float = 0.4,
    max_per_prompt: int = 6,
):
    """
    processed (per HF docs):
      object_ids: (N,)
      scores: (N,)
      boxes: (N,4) XYXY
      masks: (N,H,W) binary at original frame resolution
      prompt_to_obj_ids: dict[str, list[int]]
    """
    out = frame_bgr.copy()
    h, w = out.shape[:2]

    obj_ids = processed["object_ids"]
    scores = processed["scores"]
    boxes = processed["boxes"]
    masks = processed["masks"]
    prompt_to_obj_ids = processed.get("prompt_to_obj_ids", {}) or {}

    # Torch -> numpy
    if torch.is_tensor(obj_ids):
        obj_ids = obj_ids.detach().cpu().numpy()
    if torch.is_tensor(scores):
        scores = scores.detach().cpu().numpy()
    if torch.is_tensor(boxes):
        boxes = boxes.detach().cpu().numpy()
    if torch.is_tensor(masks):
        masks = masks.detach().cpu().numpy()
    
    # Build obj_id -> prompt
    obj_id_to_prompt = {}
    for prompt, ids in prompt_to_obj_ids.items():
        if torch.is_tensor(ids):
            ids = ids.detach().cpu().tolist()
        for oid in ids:
            obj_id_to_prompt.setdefault(int(oid), str(prompt))

    # Limit per prompt by score (optional)
    keep = np.ones(len(obj_ids), dtype=bool)
    if max_per_prompt is not None and prompt_to_obj_ids:
        prompt_to_indices = {}
        for i, oid in enumerate(obj_ids):
            p = obj_id_to_prompt.get(int(oid))
            if p is None:
                continue
            prompt_to_indices.setdefault(p, []).append(i)

        for p, idxs in prompt_to_indices.items():
            idxs_sorted = sorted(idxs, key=lambda i: float(scores[i]), reverse=True)
            for i in idxs_sorted[max_per_prompt:]:
                keep[i] = False

    for i in range(len(obj_ids)):
        if not keep[i]:
            continue
        if float(scores[i]) < score_thresh:
            continue

        mask = masks[i].astype(bool)
        if mask.shape != (h, w):
            mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)

        oid = int(obj_ids[i])
        prompt = obj_id_to_prompt.get(oid, "object")
        color = prompt_colors.get(prompt, (200, 200, 200))

        # Alpha blend
        out[mask] = (out[mask] * (1.0 - alpha) + np.array(color, dtype=np.float32) * alpha).astype(np.uint8)

        # Box + label
        x1, y1, x2, y2 = boxes[i].astype(int).tolist()
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

        label = f"{prompt}:{scores[i]:.2f} id={oid}"
        cv2.putText(
            out, label, (x1, max(0, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA
        )

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=None, help="Webcam index (e.g. 0) OR URL (e.g. tcp://127.0.0.1:8090). If omitted, lists available cameras and prompts for selection.")
    ap.add_argument("--use_pyav", action="store_true", help="Use PyAV for URL sources (recommended for tcp mpegts).")
    ap.add_argument("--pyav_format", default="mpegts", help="PyAV format hint for URL sources (default: mpegts).")
    ap.add_argument("--resolution", type=int, default=336, help="Model input resolution (must be divisible by 14). 336=fastest, 560=balanced, 1008=default.")
    ap.add_argument("--det_thresh", type=float, default=0.5, help="Min detection confidence to keep (score_threshold_detection).")
    ap.add_argument("--new_det_thresh", type=float, default=0.85, help="Min confidence to add a detection as a new tracked object.")
    ap.add_argument("--device", default="auto", help="auto|cuda|cpu|mps")
    ap.add_argument("--prompts", nargs="+", default=["hand", "head", "eye"])
    ap.add_argument("--alpha", type=float, default=0.45)
    ap.add_argument("--score_thresh", type=float, default=0.4)
    ap.add_argument("--max_per_prompt", type=int, default=6)
    ap.add_argument("--no_overlay", action="store_true", help="Skip overlay rendering (masks/boxes/labels).")
    ap.add_argument("--no_display", action="store_true", help="Disable cv2.imshow (headless).")
    ap.add_argument("--out", default="", help="Optional output video file path (e.g., out.mp4).")
    args = ap.parse_args()

    device = get_device(args.device)
    dtype = get_dtype(device)
    target_res = args.resolution
    assert target_res % 14 == 0, f"--resolution must be divisible by 14 (patch_size), got {target_res}"
    print(f"[info] device={device} dtype={dtype} resolution={target_res} prompts={args.prompts}")

    # Select camera / open input source BEFORE loading the model
    cam_backend = None
    if args.source is None:
        cam_index, cam_backend = choose_camera()
        args.source = str(cam_index)

    cap = None
    if args.use_pyav and not args.source.isdigit():
        frame_iter = frames_from_pyav(args.source, format_hint=args.pyav_format)
    else:
        cap = open_cv_source(args.source, backend=cam_backend)
        if cap is None:
            raise RuntimeError(
                f"Could not open '{args.source}' via OpenCV. "
                f"Try --use_pyav and `pip install av` (especially for tcp:// streams)."
            )
        frame_iter = frames_from_cv2(cap)

    # Load SAM3 Video with overridden image_size for speed
    config = Sam3VideoConfig.from_pretrained("facebook/sam3")
    config.image_size = target_res  # propagates to detector + tracker configs
    config.score_threshold_detection = args.det_thresh
    config.new_det_thresh = args.new_det_thresh
    config.det_nms_thresh = 0.10
    config.max_num_objects = 64
    model = Sam3VideoModel.from_pretrained("facebook/sam3", config=config).to(device, dtype=dtype)
    model.eval()
    processor = Sam3VideoProcessor.from_pretrained("facebook/sam3", target_size=target_res)
    processor.image_processor.size = {"height": target_res, "width": target_res}

    # Streaming session + prompts
    inference_session = processor.init_video_session(
        inference_device=device,
        inference_state_device=device,
        processing_device="cpu",
        video_storage_device="cpu",
        dtype=dtype,
    )
    inference_session = processor.add_text_prompt(inference_session=inference_session, text=args.prompts)

    prompt_colors = make_prompt_colors(args.prompts)

    writer = None
    fps_ema = None

    try:
        for frame_bgr in frame_iter:
            if frame_bgr is None:
                continue

            # Keep original frame for display, center-crop+resize for model
            display_bgr = frame_bgr
            frame_bgr = center_crop_and_resize(frame_bgr, target_res)

            # Convert to PIL RGB for processor
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

            t0 = time.time()

            inputs = processor(images=frame_rgb, device=device, return_tensors="pt")
            # print(f"[debug] pixel_values shape={inputs.pixel_values.shape} dtype={inputs.pixel_values.dtype} original_sizes={inputs.original_sizes}")

            with torch.inference_mode():
                model_outputs = model(
                    inference_session=inference_session,
                    frame=inputs.pixel_values[0],  # streaming mode
                    reverse=False,
                )

            raw_masks = model_outputs["obj_id_to_mask"]
            raw_scores = model_outputs["obj_id_to_score"]

            # Purge objects with NaN or all-negative masks (dead tracklets).
            # In streaming mode the upstream hotstart cleanup is disabled,
            # so these would accumulate forever and cause new duplicates.
            dead_ids = [
                oid for oid, m in raw_masks.items()
                if m.isnan().any() or (m <= 0).all()
            ]
            for oid in dead_ids:
                inference_session.remove_object(oid, strict=False)
                raw_masks.pop(oid, None)
                raw_scores.pop(oid, None)
                # print(f"popped {oid}")

            processed = processor.postprocess_outputs(
                inference_session,
                model_outputs,
                original_sizes=inputs.original_sizes,  # required for streaming inference
            )
            # print(f"[debug] postprocess: {len(processed['object_ids'])} objects | scores={processed['scores']}")

            # FPS calculation
            dt = time.time() - t0
            inst_fps = (1.0 / dt) if dt > 0 else 0.0
            fps_ema = inst_fps if fps_ema is None else (0.9 * fps_ema + 0.1 * inst_fps)
            print(f"\rFPS: {fps_ema:.1f}", end="", flush=True)

            if args.no_overlay:
                vis = display_bgr
            else:
                # Overlay on the cropped model-input frame
                vis_crop = overlay_instances(
                    frame_bgr,
                    processed,
                    prompt_colors=prompt_colors,
                    alpha=args.alpha,
                    score_thresh=args.score_thresh,
                    max_per_prompt=args.max_per_prompt,
                )

                # Place cropped overlay back into the original frame
                dh, dw = display_bgr.shape[:2]
                side = min(dh, dw)
                y0 = (dh - side) // 2
                x0 = (dw - side) // 2
                vis = display_bgr.copy()
                vis[y0 : y0 + side, x0 : x0 + side] = cv2.resize(
                    vis_crop, (side, side), interpolation=cv2.INTER_LINEAR
                )

                cv2.putText(
                    vis, f"FPS: {fps_ema:.1f}", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA
                )

            # Optional file output
            if args.out:
                if writer is None:
                    h, w = vis.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(args.out, fourcc, 24.0, (w, h))
                writer.write(vis)

            # Display
            if not args.no_display:
                cv2.imshow("SAM3 PCS (hand/head/eye)", vis)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break

    finally:
        print()  # newline after \r FPS output
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
