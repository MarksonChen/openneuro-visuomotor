#!/usr/bin/env python3
"""
Live SAM3 Video (PCS) demo — text-prompted instance segmentation on webcam.

- Capture frames from webcam or URL (e.g., tcp://127.0.0.1:8090)
- SAM3 Video streaming inference with text prompts (hand, head, eye, …)
- Overlay instance masks + bounding boxes + labels in real time
- Periodic session restart to keep memory bounded on long runs

Notes:
- Resolution must be divisible by 14. Lower = faster, higher = better quality.
- Session TTL controls how often the tracker resets (default: every frame).

Run:
uv run sam3_demo.py --source 0 --resolution 336
# balanced quality
uv run sam3_demo.py --source 0 --resolution 560
# headless / benchmark (no GUI, no overlay)
uv run sam3_demo.py --source 0 --resolution 336 --no_overlay --no_display
# save output
uv run sam3_demo.py --source 0 --out out.mp4
"""

from __future__ import annotations

import argparse

import numpy as np
import cv2

from sam3_stream import SAM3Result, SAM3Stream
from utils import (
    auto_device,
    FPSTracker,
    VideoSource,
    center_crop_and_resize,
    choose_camera,
    make_prompt_colors,
)


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def overlay_instances(
    frame_bgr,
    result: SAM3Result,
    prompt_colors: dict,
    alpha: float = 0.45,
    score_thresh: float = 0.4,
    max_per_prompt: int = 6,
):
    """Draw instance masks, bounding boxes, and labels onto *frame_bgr* in-place."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]

    obj_ids = result.object_ids
    scores = result.scores
    boxes = result.boxes
    masks = result.masks
    labels = result.labels

    # Limit per prompt by score
    keep = np.ones(len(obj_ids), dtype=bool)
    if max_per_prompt is not None:
        prompt_to_indices: dict[str, list[int]] = {}
        for i, label in enumerate(labels):
            prompt_to_indices.setdefault(label, []).append(i)
        for _p, idxs in prompt_to_indices.items():
            idxs_sorted = sorted(idxs, key=lambda i: float(scores[i]), reverse=True)
            for i in idxs_sorted[max_per_prompt:]:
                keep[i] = False

    for i in range(len(obj_ids)):
        if not keep[i] or float(scores[i]) < score_thresh:
            continue

        mask = masks[i].astype(bool)
        if mask.shape != (h, w):
            mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)

        label = labels[i]
        color = prompt_colors.get(label, (200, 200, 200))

        out[mask] = (out[mask] * (1.0 - alpha) + np.array(color, dtype=np.float32) * alpha).astype(np.uint8)

        x1, y1, x2, y2 = boxes[i].astype(int).tolist()
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

        text = f"{label}:{scores[i]:.2f} id={int(obj_ids[i])}"
        cv2.putText(out, text, (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)

    return out



# ---------------------------------------------------------------------------
# CLI + main loop
# ---------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=None, help="Webcam index (e.g. 0) OR URL (e.g. tcp://127.0.0.1:8090). If omitted, lists available cameras and prompts for selection.")
    ap.add_argument("--resolution", type=int, default=336, help="Model input resolution (must be divisible by 14). 336=fastest, 560=balanced, 1008=default.")
    ap.add_argument("--det_thresh", type=float, default=0.5, help="Min detection confidence to keep (score_threshold_detection).")
    ap.add_argument("--new_det_thresh", type=float, default=0.85, help="Min confidence to add a detection as a new tracked object.")
    ap.add_argument("--device", default="auto", help="auto|cuda|cpu|mps")
    ap.add_argument("--prompts", nargs="+", default=["hand", "head", "eye"])
    ap.add_argument("--session_ttl", type=int, default=1, help="Restart session every N frames to prevent memory growth.")
    ap.add_argument("--alpha", type=float, default=0.45)
    ap.add_argument("--score_thresh", type=float, default=0.4)
    ap.add_argument("--max_per_prompt", type=int, default=6)
    ap.add_argument("--no_overlay", action="store_true", help="Skip overlay rendering (masks/boxes/labels).")
    ap.add_argument("--no_display", action="store_true", help="Disable cv2.imshow (headless).")
    ap.add_argument("--out", default="", help="Optional output video file path (e.g., out.mp4).")
    return ap.parse_args()


def run_demo(args):
    cam_backend = None
    if args.source is None:
        cam_index, cam_backend = choose_camera()
        args.source = str(cam_index)

    device = auto_device(args.device)
    print(f"[info] device={device} resolution={args.resolution} prompts={args.prompts}")

    pipeline = SAM3Stream(
        prompts=args.prompts,
        resolution=args.resolution,
        det_thresh=args.det_thresh,
        new_det_thresh=args.new_det_thresh,
        session_ttl=args.session_ttl,
        device=device,
    )

    prompt_colors = make_prompt_colors(args.prompts)
    fps = FPSTracker()
    writer = None

    try:
        with VideoSource(args.source, backend=cam_backend) as video:
            for frame_bgr in video:
                frame_crop = center_crop_and_resize(frame_bgr, args.resolution)
                frame_rgb = cv2.cvtColor(frame_crop, cv2.COLOR_BGR2RGB)

                fps.tick()
                result = pipeline.step(frame_rgb)
                fps.tock()

                ms = pipeline.memory_stats()
                dev_mb = ms["device_mem_bytes"]
                dev_str = f"{dev_mb / (1024 * 1024):.0f}M" if dev_mb is not None else "n/a"
                print(
                    f"\rFPS: {fps}"
                    f" | dev: {dev_str}"
                    f" | session: {ms['session_age']}/{pipeline.session_ttl}"
                    f" | objs: {ms['active_objects']}"
                    f" | mem_bank: {ms['mem_bank_frames']}"
                    f" | trk_scores: {ms['tracker_score_entries']}"
                    f" | frames: {ms['processed_frame_keys']}"
                    f"   ",
                    end="", flush=True,
                )

                if args.no_overlay:
                    vis = frame_crop
                else:
                    vis = overlay_instances(frame_crop, result, prompt_colors, alpha=args.alpha, score_thresh=args.score_thresh, max_per_prompt=args.max_per_prompt)
                    cv2.putText(vis, f"FPS: {fps.fps:.1f}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

                if args.out:
                    if writer is None:
                        h, w = vis.shape[:2]
                        writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (w, h))
                    writer.write(vis)

                if not args.no_display:
                    cv2.imshow("SAM3 PCS (hand/head/eye)", vis)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break
    finally:
        print()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


def main():
    run_demo(parse_args())


if __name__ == "__main__":
    main()
