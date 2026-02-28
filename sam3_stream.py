"""
SAM3 streaming pipeline for infinite-duration video inference.

Wraps the HuggingFace SAM3 Video model with automatic session lifecycle
management to prevent unbounded memory growth.  Designed for 24/7 operation.

All six classes of memory leaks in the upstream ``Sam3VideoInferenceSession``
are bounded by periodic session restarts (``session_ttl``) and per-frame
frame-tensor pruning:

  1. ``output_dict_per_obj``                  – tracker memory bank (tensors)
  2. ``obj_id_to_tracker_score_frame_wise``   – scores dict, deepcopied/frame
  3. ``suppressed_obj_ids``                   – per-frame set, deepcopied/frame
  4. ``processed_frames`` dict keys           – raw pixel tensors
  5. ``removed_obj_ids`` / ``hotstart_removed_obj_ids`` – grow-only sets
  6. residual metadata from removed objects   – never cleaned by remove_object()

Usage::

    from sam3_stream import SAM3Stream

    pipeline = SAM3Stream(prompts=["hand", "head"], resolution=336)
    for frame_bgr in video_source:
        result = pipeline.step(frame_bgr)
        for i in range(len(result.object_ids)):
            print(result.labels[i], result.scores[i], result.boxes[i])
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from transformers import Sam3VideoConfig, Sam3VideoModel, Sam3VideoProcessor

MODEL_ID = "facebook/sam3"


# ---------------------------------------------------------------------------
# Device / dtype helpers
# ---------------------------------------------------------------------------

def _auto_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _auto_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    # float16 causes NaN on MPS; float32 is the only safe choice for MPS/CPU.
    return torch.float32


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class SAM3Result:
    """Structured, numpy-only output from :meth:`SAM3Stream.step`."""

    object_ids: np.ndarray
    """(N,) int64 – session-local object identifiers."""

    scores: np.ndarray
    """(N,) float32 – detection confidence per object."""

    boxes: np.ndarray
    """(N, 4) float32 – bounding boxes in XYXY pixel coordinates."""

    masks: np.ndarray
    """(N, H, W) bool – binary segmentation masks at input resolution."""

    labels: list[str]
    """(N,) – the prompt text that detected each object."""

    frame_index: int
    """Global monotonic frame counter (never resets)."""

    session_age: int
    """Frames processed in the current session (resets on restart)."""

    restarted: bool
    """True on the first frame after a session restart.

    When True, ``object_ids`` are not comparable to the previous frame's IDs.
    """


# ---------------------------------------------------------------------------
# Streaming pipeline
# ---------------------------------------------------------------------------

class SAM3Stream:
    """SAM3 video streaming pipeline with automatic session lifecycle.

    The model and processor are loaded once and survive restarts.  Only the
    lightweight ``Sam3VideoInferenceSession`` is recycled every *session_ttl*
    frames, which releases all accumulated tracking state.

    Parameters
    ----------
    prompts:
        Text prompts for open-vocabulary detection (e.g. ``["hand", "head"]``).
    model_id:
        HuggingFace model identifier.
    resolution:
        Square input size (must be divisible by 14).
        336 = fastest, 560 = balanced, 1008 = default.
    det_thresh:
        Minimum detection confidence to keep.
    new_det_thresh:
        Minimum confidence to promote a detection into a new tracked object.
    max_objects:
        Maximum number of simultaneously tracked objects.
    session_ttl:
        Restart the session after this many frames.  At 10 FPS the default
        of 3 000 restarts roughly every 5 minutes.
    device:
        ``"auto"`` | ``"cuda"`` | ``"mps"`` | ``"cpu"``.
    dtype:
        Override torch dtype.  ``None`` selects automatically per device.
    """

    def __init__(
        self,
        prompts: list[str],
        *,
        model_id: str = MODEL_ID,
        resolution: int = 336,
        det_thresh: float = 0.5,
        new_det_thresh: float = 0.85,
        max_objects: int = 16,
        session_ttl: int = 3000,
        device: str | torch.device = "auto",
        dtype: torch.dtype | None = None,
    ):
        if resolution % 14 != 0:
            raise ValueError(f"resolution must be divisible by 14 (ViT patch size), got {resolution}")

        self._device = _auto_device() if str(device) == "auto" else torch.device(device)
        self._dtype = dtype or _auto_dtype(self._device)
        self._resolution = resolution
        self._session_ttl = session_ttl
        self._prompts = list(prompts)

        # ---- model + processor (loaded once, survive restarts) ----
        config = Sam3VideoConfig.from_pretrained(model_id)
        config.image_size = resolution
        config.score_threshold_detection = det_thresh
        config.new_det_thresh = new_det_thresh
        config.max_num_objects = max_objects

        self._model = Sam3VideoModel.from_pretrained(
            model_id, config=config,
        ).to(self._device, self._dtype)
        self._model.eval()

        self._processor = Sam3VideoProcessor.from_pretrained(
            model_id, target_size=resolution,
        )
        self._processor.image_processor.size = {
            "height": resolution, "width": resolution,
        }

        # ---- session state ----
        self._session = None
        self._session_frame_count = 0
        self._global_frame_count = 0
        self._init_session()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def prompts(self) -> list[str]:
        return list(self._prompts)

    @prompts.setter
    def prompts(self, value: list[str]):
        """Replace prompts and restart the session immediately."""
        self._prompts = list(value)
        self._init_session()

    @property
    def frame_count(self) -> int:
        """Total frames processed since construction."""
        return self._global_frame_count

    @property
    def session_age(self) -> int:
        """Frames processed in the current session."""
        return self._session_frame_count

    @property
    def session_ttl(self) -> int:
        return self._session_ttl

    @session_ttl.setter
    def session_ttl(self, value: int):
        self._session_ttl = value

    def memory_stats(self) -> dict[str, int | float]:
        """Return a snapshot of session-internal data structure sizes.

        Useful for verifying that session restarts and frame pruning are
        keeping memory bounded.  All counts are integers; sizes are in bytes
        (estimated).
        """
        s = self._session
        n_objects = len(s.obj_ids)

        # Count conditioning + non-conditioning frame entries across all objects
        mem_bank_frames = 0
        for obj_idx in s.output_dict_per_obj:
            mem_bank_frames += len(s.output_dict_per_obj[obj_idx].get("cond_frame_outputs", {}))
            mem_bank_frames += len(s.output_dict_per_obj[obj_idx].get("non_cond_frame_outputs", {}))

        # Count total entries in the per-frame tracker score dict
        tracker_score_entries = sum(
            len(v) for v in s.obj_id_to_tracker_score_frame_wise.values()
        )

        # processed_frames: count non-None entries (actual tensors still in memory)
        pf = s.processed_frames or {}
        live_frames = sum(1 for v in pf.values() if v is not None)

        # Torch device memory (the metric that actually drops on restart)
        device_mem_bytes: int | None = None
        if self._device.type == "cuda":
            device_mem_bytes = torch.cuda.memory_allocated(self._device)
        elif self._device.type == "mps" and hasattr(torch.mps, "current_allocated_memory"):
            device_mem_bytes = torch.mps.current_allocated_memory()

        return {
            "active_objects": n_objects,
            "mem_bank_frames": mem_bank_frames,
            "tracker_score_entries": tracker_score_entries,
            "suppressed_frames": len(s.suppressed_obj_ids),
            "removed_obj_ids": len(s.removed_obj_ids),
            "processed_frame_keys": len(pf),
            "live_frame_tensors": live_frames,
            "session_age": self._session_frame_count,
            "device_mem_bytes": device_mem_bytes,
        }

    @torch.inference_mode()
    def step(self, frame_rgb: np.ndarray) -> SAM3Result:
        """Process one RGB frame and return structured results.

        Handles session lifecycle, frame pruning, and dead tracklet cleanup
        internally.  Safe to call indefinitely.

        Parameters
        ----------
        frame_rgb:
            (H, W, 3) uint8 RGB image.
        """
        restarted = (
            self._session_frame_count == 0 and self._global_frame_count > 0
        )

        inputs = self._processor(
            images=frame_rgb, device=self._device, return_tensors="pt",
        )

        outputs = self._model(
            inference_session=self._session,
            frame=inputs.pixel_values[0],
            reverse=False,
        )

        self._purge_dead_tracklets(outputs)
        self._prune_old_frames()

        processed = self._processor.postprocess_outputs(
            self._session, outputs, original_sizes=inputs.original_sizes,
        )

        result = self._build_result(processed, restarted)

        self._session_frame_count += 1
        self._global_frame_count += 1

        if self._session_frame_count >= self._session_ttl:
            self._init_session()

        return result

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _init_session(self):
        """Discard the current session and create a fresh one."""
        self._session = self._processor.init_video_session(
            inference_device=self._device,
            inference_state_device=self._device,
            processing_device="cpu",
            video_storage_device="cpu",
            dtype=self._dtype,
        )
        if self._prompts:
            self._processor.add_text_prompt(
                inference_session=self._session, text=self._prompts,
            )
        self._session_frame_count = 0

    def _prune_old_frames(self):
        """Null out consumed raw-frame tensors, keeping keys for correct indexing.

        ``add_new_frame()`` uses ``len(processed_frames)`` as the auto-increment
        counter, so keys must be preserved even after the tensor is released.
        """
        pf = self._session.processed_frames
        if pf is not None and len(pf) > 1:
            latest = max(pf.keys())
            for k in list(pf.keys()):
                if k < latest:
                    pf[k] = None

    def _purge_dead_tracklets(self, outputs: dict):
        """Remove objects whose masks are NaN or all-negative.

        In streaming mode the upstream hotstart cleanup is disabled, so dead
        tracklets would accumulate and spawn duplicates.
        """
        masks = outputs["obj_id_to_mask"]
        scores = outputs["obj_id_to_score"]
        dead = [
            oid for oid, m in masks.items()
            if m.isnan().any() or (m <= 0).all()
        ]
        for oid in dead:
            self._session.remove_object(oid, strict=False)
            masks.pop(oid, None)
            scores.pop(oid, None)

    def _build_result(self, processed: dict, restarted: bool) -> SAM3Result:
        """Convert the raw postprocessed dict into a numpy SAM3Result."""

        def _to_np(t):
            return t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)

        obj_ids_np = _to_np(processed["object_ids"])
        scores_np = _to_np(processed["scores"])
        boxes_np = _to_np(processed["boxes"])
        masks_np = _to_np(processed["masks"])

        # Map each object ID back to its prompt text.
        prompt_map: dict[int, str] = {}
        for prompt, ids in (processed.get("prompt_to_obj_ids") or {}).items():
            if torch.is_tensor(ids):
                ids = ids.detach().cpu().tolist()
            for oid in ids:
                prompt_map[int(oid)] = str(prompt)
        labels = [prompt_map.get(int(oid), "object") for oid in obj_ids_np]

        return SAM3Result(
            object_ids=obj_ids_np,
            scores=scores_np,
            boxes=boxes_np,
            masks=masks_np,
            labels=labels,
            frame_index=self._global_frame_count,
            session_age=self._session_frame_count,
            restarted=restarted,
        )
