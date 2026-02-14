#!/usr/bin/env python3
"""
Live SAM3 Video (PCS) demo:
1) Capture frames from webcam
2) Run SAM3 Video streaming inference with text prompts
3) Overlay instance masks + boxes + labels in real time

Refs (HF docs): Sam3VideoModel/Sam3VideoProcessor streaming mode:
- init_video_session(...)
- add_text_prompt(...)
- per-frame: model(inference_session=..., frame=inputs.pixel_values[0], reverse=False)
- postprocess_outputs(..., original_sizes=inputs.original_sizes)

Setup:
uv init --python 3.12
uv add "transformers[torch]" opencv-python pillow numpy
uvx hf auth login
uv sync
cd demo
uv run python sam3_live_pcs.py --source 0 --height 336
"""

import argparse
import time
import numpy as np
import cv2
import torch
from PIL import Image
from transformers import Sam3VideoModel, Sam3VideoProcessor, Sam3VideoConfig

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
        return torch.float16
    return torch.float32

def center_crop_and_resize(frame_bgr, size: int):
    """Center-crop to square, then resize to size×size."""
    h, w = frame_bgr.shape[:2]
    side = min(h, w)
    x0 = (w - side) // 2
    y0 = (h - side) // 2
    cropped = frame_bgr[y0:y0 + side, x0:x0 + side]
    if side != size:
        cropped = cv2.resize(cropped, (size, size), interpolation=cv2.INTER_AREA)
    return cropped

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

    print(obj_ids, scores)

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
    ap.add_argument("--source", default="0", help="Webcam index (e.g. 0, 1).")
    ap.add_argument("--height", type=int, default=336, help="Target height (rounded down to multiple of 336 for ViT window alignment).")
    ap.add_argument("--device", default="auto", help="auto|cuda|cpu|mps")
    ap.add_argument("--prompts", nargs="+", default=["hand", "head", "eye", "human"])
    ap.add_argument("--alpha", type=float, default=0.45)
    ap.add_argument("--score_thresh", type=float, default=0.4)
    ap.add_argument("--max_per_prompt", type=int, default=6)
    ap.add_argument("--cam_res", nargs=2, type=int, default=[1280, 720], metavar=("W", "H"), help="Webcam resolution (default: 1280 720).")
    ap.add_argument("--no_display", action="store_true", help="Disable cv2.imshow (headless).")
    ap.add_argument("--out", default="", help="Optional output video file path (e.g., out.mp4).")
    args = ap.parse_args()

    device = get_device(args.device)
    dtype = get_dtype(device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    print(f"[info] device={device} dtype={dtype} prompts={args.prompts}")
    print(f"[info] requested height={args.height}")

    # Load SAM3 Video
    # SAM3 ViT uses windowed attention (window=24, patch=14).  Image size must
    # be a multiple of patch_size=14.  Sizes where (patches % 24) is very small
    # (e.g. 350 → 25 patches, remainder 1) cause severe zero-padding inside
    # window_partition that destroys attention features.  Safe choices:
    #   336 (24×24, 0 padding), 560 (40×40, moderate), 672 (48×48, 0 padding)
    PATCH = 14
    WINDOW = 24
    TARGET = max(WINDOW * PATCH, (args.height // PATCH) * PATCH)
    patches = TARGET // PATCH
    remainder = patches % WINDOW
    if 0 < remainder <= 8:
        # Severe padding territory — snap down to nearest clean window boundary
        TARGET = (patches - remainder) * PATCH
    print(f"[info] image_size TARGET={TARGET} ({TARGET // PATCH}×{TARGET // PATCH} patches)")

    config = Sam3VideoConfig.from_pretrained("facebook/sam3")
    config.image_size = TARGET  # <-- biggest speed lever

    config.score_threshold_detection = 0.15   # default 0.5 :contentReference[oaicite:3]{index=3}
    config.new_det_thresh = 0.35             # default 0.7 :contentReference[oaicite:4]{index=4}
    config.max_num_objects = 64              # keep it sane for live

    model = Sam3VideoModel.from_pretrained(
        "facebook/sam3",
        config=config,
        # attn_implementation="sdpa",
    ).to(device, dtype=dtype)

    model.eval()
    processor = Sam3VideoProcessor.from_pretrained(
        "facebook/sam3",
        size={"height": TARGET, "width": TARGET},
    )

    # Streaming session + prompts
    inference_session = processor.init_video_session(
        inference_device=device,
        processing_device=device,           # was "cpu"
        inference_state_device=device,       # optional but often helps avoid transfers
        video_storage_device="cpu",          # keep on CPU to save VRAM; try device if you have VRAM
        dtype=dtype,
    )
    inference_session = processor.add_text_prompt(inference_session=inference_session, text=args.prompts)

    prompt_colors = make_prompt_colors(args.prompts)

    # Input source
    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.cam_res[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.cam_res[1])
    cap.set(cv2.CAP_PROP_FPS, 24)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open '{args.source}' via OpenCV.")

    writer = None
    fps_ema = None

    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                continue

            frame_bgr = center_crop_and_resize(frame_bgr, TARGET)

            # Convert to PIL RGB for processor
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frame_pil = Image.fromarray(frame_rgb)

            t0 = time.time()

            inputs = processor(images=frame_pil, device=device, return_tensors="pt")

            with torch.inference_mode():
                model_outputs = model(
                    inference_session=inference_session,
                    frame=inputs.pixel_values[0],  # streaming mode
                    reverse=False,
                )

            processed = processor.postprocess_outputs(
                inference_session,
                model_outputs,
                original_sizes=inputs.original_sizes,  # required for streaming inference
            )

            vis = overlay_instances(
                frame_bgr,
                processed,
                prompt_colors=prompt_colors,
                alpha=args.alpha,
                score_thresh=args.score_thresh,
                max_per_prompt=args.max_per_prompt,
            )

            # FPS display
            dt = time.time() - t0
            inst_fps = (1.0 / dt) if dt > 0 else 0.0
            fps_ema = inst_fps if fps_ema is None else (0.9 * fps_ema + 0.1 * inst_fps)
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
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
