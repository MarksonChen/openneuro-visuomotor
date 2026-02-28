"""Minimal SAM3 object detection wrapper.

Usage::

    from object_detection import ObjectDetector

    detector = ObjectDetector(["hand", "head"], resolution=336)

    for frame_rgb in video_source:
        dets = detector(frame_rgb)
        # dets.boxes  — (2, M, 4) float32   (2 prompts, M = max_tracking_per_object)
        # dets.scores — (2, M) float32       (0 = empty slot)

        mask = dets.scores[0] > 0.5
        hand_boxes = dets.boxes[0][mask]

        # update prompts at any time (restarts tracking session)
        detector.prompts = ["hand", "head", "cup"]
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from transformers import Sam3VideoConfig, Sam3VideoModel, Sam3VideoProcessor

from utils import auto_device as _auto_device, auto_dtype as _auto_dtype, center_crop_and_resize

MODEL_ID = "facebook/sam3"


@dataclass(frozen=True, slots=True)
class Detections:
    """Detected objects in a single frame, organized by prompt.

    Unused slots are zero-filled (score = 0, box = [0,0,0,0]).
    """

    boxes: np.ndarray
    """(N, M, 4) float32 — XYXY bounding boxes.  N = prompts, M = max per prompt."""

    scores: np.ndarray
    """(N, M) float32 — detection confidence.  0 means empty slot."""


class ObjectDetector:
    """Text-prompted object detector backed by SAM3.

    The model is loaded once.  A lightweight tracking session is recycled
    every *session_ttl* frames to bound memory.

    Parameters
    ----------
    prompts:
        Text prompts for open-vocabulary detection (e.g. ``["hand", "head"]``).
    resolution:
        Square input size (must be divisible by 14).
        336 = fastest, 560 = balanced, 1008 = best quality.
    det_thresh:
        Minimum detection confidence to keep.
    new_det_thresh:
        Minimum confidence to promote a detection into a tracked object.
    max_tracking_per_object:
        Maximum tracked instances per prompt.
    session_ttl:
        Restart the tracking session after this many frames.
    device:
        ``"auto"`` | ``"cuda"`` | ``"mps"`` | ``"cpu"``.
    dtype:
        Override torch dtype.  ``None`` selects automatically per device.
    """

    def __init__(
        self,
        prompts: list[str],
        *,
        resolution: int = 336,
        det_thresh: float = 0.5,
        new_det_thresh: float = 0.85,
        max_tracking_per_object: int = 4,
        session_ttl: int = 400,
        device: str | torch.device = "auto",
        dtype: torch.dtype | None = None,
    ):
        if resolution % 14 != 0:
            raise ValueError(f"resolution must be divisible by 14, got {resolution}")

        self._device = _auto_device() if str(device) == "auto" else torch.device(device)
        self._dtype = dtype or _auto_dtype(self._device)
        self._resolution = resolution
        self._session_ttl = session_ttl
        self._prompts = list(prompts)
        self._max_per = max_tracking_per_object

        config = Sam3VideoConfig.from_pretrained(MODEL_ID)
        config.image_size = resolution
        config.score_threshold_detection = det_thresh
        config.new_det_thresh = new_det_thresh
        config.max_num_objects = len(prompts) * max_tracking_per_object

        self._model = Sam3VideoModel.from_pretrained(
            MODEL_ID, config=config,
        ).to(self._device, self._dtype)
        self._model.eval()

        self._processor = Sam3VideoProcessor.from_pretrained(
            MODEL_ID, target_size=resolution,
        )
        self._processor.image_processor.size = {
            "height": resolution, "width": resolution,
        }

        self._session = None
        self._session_age = 0
        self._init_session()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def prompts(self) -> list[str]:
        return list(self._prompts)

    @prompts.setter
    def prompts(self, value: list[str]):
        """Replace prompts and restart the tracking session."""
        self._prompts = list(value)
        self._init_session()

    @torch.inference_mode()
    def __call__(self, frame_rgb: np.ndarray) -> tuple[Detections, np.ndarray]:
        """Detect objects in one RGB frame.

        Parameters
        ----------
        frame_rgb:
            (H, W, 3) uint8 RGB image (any size).

        Returns
        -------
        tuple[Detections, np.ndarray]
            Detections with ``.boxes`` shaped (N, M, 4) and ``.scores``
            shaped (N, M), plus the center-cropped/resized RGB frame.
        """
        frame_rgb = center_crop_and_resize(frame_rgb, self._resolution)
        inputs = self._processor(images=frame_rgb, return_tensors="pt")
        frame = inputs.pixel_values[0].to(self._device, self._dtype)
        inputs = self._processor(
            images=frame_rgb, device=self._device, return_tensors="pt",
        )
        outputs = self._model(
            inference_session=self._session,
            frame=frame,
            reverse=False,
        )

        self._purge_dead_tracklets(outputs)
        self._prune_old_frames()

        processed = self._processor.postprocess_outputs(
            self._session, outputs, original_sizes=inputs.original_sizes,
        )

        result = self._gather_by_prompt(processed)

        self._session_age += 1
        if self._session_age >= self._session_ttl:
            self._init_session()

        return result, frame_rgb

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _gather_by_prompt(self, processed: dict) -> Detections:
        """Reshape flat detections into (N, M) arrays keyed by prompt."""

        def _np(t):
            return t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)

        obj_ids = _np(processed["object_ids"])
        all_scores = _np(processed["scores"])
        all_boxes = _np(processed["boxes"])

        # Map object IDs to prompt indices
        prompt_to_idx = {p: i for i, p in enumerate(self._prompts)}
        oid_to_prompt_idx: dict[int, int] = {}
        for prompt, ids in (processed.get("prompt_to_obj_ids") or {}).items():
            if torch.is_tensor(ids):
                ids = ids.detach().cpu().tolist()
            idx = prompt_to_idx.get(str(prompt))
            if idx is not None:
                for oid in ids:
                    oid_to_prompt_idx[int(oid)] = idx

        N = len(self._prompts)
        M = self._max_per
        boxes = np.zeros((N, M, 4), dtype=np.float32)
        scores = np.zeros((N, M), dtype=np.float32)
        slot = [0] * N  # next free slot per prompt

        # Sort by score descending so top detections fill first
        order = np.argsort(-all_scores)
        for i in order:
            pi = oid_to_prompt_idx.get(int(obj_ids[i]))
            if pi is None or slot[pi] >= M:
                continue
            s = slot[pi]
            boxes[pi, s] = all_boxes[i]
            scores[pi, s] = all_scores[i]
            slot[pi] += 1

        return Detections(boxes=boxes, scores=scores)

    def _init_session(self):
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
        self._session_age = 0

    def _prune_old_frames(self):
        """Null out consumed frame tensors to bound memory."""
        pf = self._session.processed_frames
        if pf is not None and len(pf) > 1:
            latest = max(pf.keys())
            for k in list(pf.keys()):
                if k < latest:
                    pf[k] = None

    def _purge_dead_tracklets(self, outputs: dict):
        """Remove objects whose masks are NaN or all-negative."""
        masks = outputs["obj_id_to_mask"]
        scores = outputs["obj_id_to_score"]
        for oid in [
            oid for oid, m in masks.items()
            if m.isnan().any() or (m <= 0).all()
        ]:
            self._session.remove_object(oid, strict=False)
            masks.pop(oid, None)
            scores.pop(oid, None)
