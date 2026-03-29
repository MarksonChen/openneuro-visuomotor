# YOLOE-26 Implementation Guide for Open-Vocabulary Instance Segmentation on Video

This document explains how to implement YOLOE-26 for the following task:

- **Input**: an image frame or video stream, plus a user-supplied list of object phrases.
- **Output**: for each phrase, zero or more detections with:
  - mask
  - bounding box
  - confidence score
  - optional track ID

The implementation target is the **Ultralytics** YOLOE-26 stack, using the **segmentation** checkpoints (`yoloe-26*-seg.pt`) and **text prompts** via `set_classes()`.

The goal of this document is to let an offline coding pass implement a working first version without needing to rediscover the API surface.

---

## 1. What to implement

Build a small module with these responsibilities:

1. Load a YOLOE-26 segmentation checkpoint once.
2. Convert the incoming comma-separated phrase string into a clean list of phrases.
3. Push those phrases into the model with `set_classes(...)`.
4. Run inference on:
   - a single frame, or
   - a video stream / frame loop.
5. Read Ultralytics `Results` objects.
6. Convert the flat YOLO output into a **per-phrase grouped structure**.
7. Optionally run tracking so detections receive persistent IDs across frames.

Do **not** assume the native YOLOE output is already grouped by phrase. It is not. It is a flat detection list with class IDs; regrouping is the adapter layer you need to write.

---

## 2. The main official sources to use

Use these official sources first. They are the primary references for code and behavior.

### Documentation
1. **YOLOE docs**  
   Main model doc for text prompts, visual prompts, export, fine-tuning, and YOLOE-26 checkpoints.  
   URL: `https://docs.ultralytics.com/models/yoloe/`

2. **YOLO26 docs**  
   Main model family doc. Use it for YOLOE-26 model naming and benchmark tables.  
   URL: `https://docs.ultralytics.com/models/yolo26/`

3. **Predict mode docs**  
   Source for `predict(...)`, `stream=True`, supported stream sources, and inference arguments.  
   URL: `https://docs.ultralytics.com/modes/predict/`

4. **Track mode docs**  
   Source for `track(...)`, `persist=True`, supported trackers, and track IDs.  
   URL: `https://docs.ultralytics.com/modes/track/`

5. **Config docs**  
   Source for `imgsz`, `rect`, `half`, `max_det`, `vid_stride`, `stream_buffer`, `retina_masks`, `agnostic_nms`, etc.  
   URL: `https://docs.ultralytics.com/usage/cfg/`

6. **Results reference**  
   Source for the exact structure of `Results`, `Boxes`, and `Masks`.  
   URL: `https://docs.ultralytics.com/reference/engine/results/`

### Source files in the Ultralytics repo
1. `ultralytics/models/yolo/model.py`  
   Why this matters:
   - defines `YOLO` and `YOLOE`
   - shows that `YOLOE` exposes `set_classes`, `get_text_pe`, `get_visual_pe`, `set_vocab`, `predict`, `val`

2. `ultralytics/models/yolo/yoloe/predict.py`  
   Why this matters:
   - contains the YOLOE visual-prompt predictor classes
   - useful if later extending to visual prompts or custom predictor behavior

3. `ultralytics/engine/results.py`  
   Why this matters:
   - exact postprocessing schema
   - authoritative reference for `boxes.xyxy`, `boxes.conf`, `boxes.cls`, `boxes.id`, `masks.data`, `masks.xy`, `masks.xyn`

4. `ultralytics/cfg/default.yaml`  
   Why this matters:
   - default values used by the runtime
   - useful when debugging unexpected defaults

Repo root:
`https://github.com/ultralytics/ultralytics`

---

## 3. Recommended model choice

For this task, use a **segmentation** checkpoint, not a detect-only checkpoint.

Recommended starting checkpoints:

- `yoloe-26s-seg.pt` — good speed-oriented starting point
- `yoloe-26m-seg.pt` — balanced
- `yoloe-26l-seg.pt` — stronger zero-shot accuracy, higher cost

Do **not** start with `-pf` prompt-free checkpoints if the application depends on user-supplied phrases. Prompt-free mode is useful when you want the built-in vocabulary, not when you want runtime phrases.

---

## 4. Runtime API surface you actually need

### Basic import
```python
from ultralytics import YOLOE
```

You may also see examples using:
```python
from ultralytics import YOLO
```
with a `yoloe-26*.pt` model path. For implementation clarity, prefer `YOLOE(...)`.

### Load the model
```python
model = YOLOE("yoloe-26s-seg.pt")
```

### Set the text prompt classes
```python
phrases = ["pink door", "froggy character"]
model.set_classes(phrases)
```

Important behaviors:

- `set_classes(...)` accepts a **list of strings**, not a comma-separated CSV string.
- Call it **once after model load**, then call it again only when the phrase list changes.
- The order of phrases matters, because `boxes.cls` indexes into this phrase list.

### Run prediction
```python
results = model.predict(frame, imgsz=640, conf=0.25)
```

### Run tracking
```python
results = model.track(frame, persist=True)
```

Tracking is optional. Use it only if you need persistent IDs across frames.

---

## 5. Canonical implementation design

Implement a small wrapper class. Example structure:

```python
class YoloeOpenVocabSegmenter:
    def __init__(self, checkpoint, device=None, imgsz=640, conf=0.25, iou=0.7,
                 half=False, retina_masks=False, agnostic_nms=False,
                 max_det=300, use_tracking=False, tracker="botsort.yaml"):
        ...

    def set_phrases(self, phrases: list[str]) -> None:
        ...

    def infer_frame(self, frame) -> dict:
        ...

    def infer_stream(self, source):
        ...
```

### Internal state
Keep these as object state:

- `self.model`
- `self.phrases` (ordered list)
- `self.phrase_to_index`
- `self.index_to_phrase`
- runtime config (`imgsz`, `conf`, etc.)
- tracking flags and tracker config

### Why a wrapper class is better than raw scripts
- keeps the phrase list synchronized with the model
- hides Ultralytics-specific `Results` parsing from the rest of the codebase
- makes it easy to swap `predict()` and `track()`
- gives a single point to normalize outputs

---

## 6. Input contract

The implementation should accept phrases in either form:

### Preferred internal form
```python
["pink door", "froggy character"]
```

### Convenience external form
```python
"pink door, froggy character"
```

Convert the CSV string into a clean internal list.

### Recommended normalization
1. split on commas
2. strip whitespace
3. drop empty entries
4. de-duplicate while preserving order
5. reject phrases equal to `" "` (single background-like blank)

Example:

```python
def parse_phrase_csv(s: str) -> list[str]:
    out = []
    seen = set()
    for raw in s.split(","):
        p = raw.strip()
        if not p:
            continue
        if p not in seen:
            out.append(p)
            seen.add(p)
    return out
```

---

## 7. Output contract

Ultralytics returns a **flat** detection list. Your wrapper should return a **grouped** structure.

### Recommended output schema
Use a per-frame dictionary like this:

```python
{
    "phrases": ["pink door", "froggy character"],
    "detections_by_phrase": [
        [  # detections for "pink door"
            {
                "phrase_index": 0,
                "phrase": "pink door",
                "score": 0.91,
                "box_xyxy": [x1, y1, x2, y2],
                "box_xywh": [xc, yc, w, h],
                "mask": <np.ndarray HxW or None>,
                "mask_polygon_xy": <list[np.ndarray] or None>,
                "mask_polygon_xyn": <list[np.ndarray] or None>,
                "track_id": 17,   # optional
                "class_id": 0
            },
            ...
        ],
        [  # detections for "froggy character"
            ...
        ],
    ]
}
```

This is much better than forcing a dense `N*M` tensor because `M` varies by phrase.

### If a dense `N*M` matrix is strictly required
Return a padded matrix-like structure:

```python
{
    "phrases": [...],
    "matrix": [
        [det_00, det_01, None, None],
        [det_10, None,   None, None],
    ]
}
```

But the primary internal structure should remain ragged (`list[list[detection]]`).

---

## 8. How to read Ultralytics results

Each inference call returns a list-like container. For a single image/frame, the first result is:

```python
result = results[0]
```

### Relevant fields

#### Boxes
```python
boxes = result.boxes
```

Useful properties:
- `boxes.xyxy`
- `boxes.xywh`
- `boxes.conf`
- `boxes.cls`
- `boxes.id` (tracking only)

#### Masks
```python
masks = result.masks
```

Useful properties:
- `masks.data`
- `masks.xy`
- `masks.xyn`

### Important shapes
- `boxes` raw tensor shape is `(N, 6)` or `(N, 7)` depending on whether track IDs are included.
- Columns are:
  - `[x1, y1, x2, y2, confidence, class]` or
  - `[x1, y1, x2, y2, track_id, confidence, class]`
- `masks.data` shape is `(N, H, W)`

### Example parser
```python
def parse_result(result, phrases):
    grouped = [[] for _ in phrases]

    boxes = result.boxes
    masks = result.masks

    if boxes is None or len(boxes) == 0:
        return grouped

    xyxy = boxes.xyxy.cpu().numpy()
    xywh = boxes.xywh.cpu().numpy()
    conf = boxes.conf.cpu().numpy()
    cls = boxes.cls.cpu().numpy().astype(int)

    track_ids = None
    if getattr(boxes, "is_track", False) and boxes.id is not None:
        track_ids = boxes.id.int().cpu().numpy()

    mask_data = None
    mask_xy = None
    mask_xyn = None
    if masks is not None:
        mask_data = masks.data.cpu().numpy()
        mask_xy = masks.xy
        mask_xyn = masks.xyn

    for i in range(len(cls)):
        phrase_index = int(cls[i])
        if phrase_index < 0 or phrase_index >= len(phrases):
            continue

        det = {
            "phrase_index": phrase_index,
            "phrase": phrases[phrase_index],
            "score": float(conf[i]),
            "box_xyxy": xyxy[i].tolist(),
            "box_xywh": xywh[i].tolist(),
            "mask": None if mask_data is None else mask_data[i],
            "mask_polygon_xy": None if mask_xy is None else mask_xy[i],
            "mask_polygon_xyn": None if mask_xyn is None else mask_xyn[i],
            "track_id": None if track_ids is None else int(track_ids[i]),
            "class_id": phrase_index,
        }
        grouped[phrase_index].append(det)

    return grouped
```

---

## 9. Phrase handling rules

The class order is the output class mapping.

If you call:
```python
model.set_classes(["pink door", "froggy character"])
```

then:
- `class_id == 0` means `"pink door"`
- `class_id == 1` means `"froggy character"`

Do not reorder phrases between frames unless you also update the model and any downstream mapping.

### Recommended behavior
- store phrase lists as immutable per session / per request
- only call `set_classes()` again when the phrase set actually changes
- keep a cached tuple of phrases so unnecessary `set_classes()` calls are avoided

---

## 10. Inference modes

### Mode A: one-frame-at-a-time prediction
Use this when:
- tracking is not needed
- another system handles temporal association
- implementation simplicity is the priority

Example:
```python
results = model.predict(
    frame,
    imgsz=self.imgsz,
    conf=self.conf,
    iou=self.iou,
    rect=True,
    half=self.half,
    retina_masks=self.retina_masks,
    agnostic_nms=self.agnostic_nms,
    max_det=self.max_det,
    verbose=False,
)
```

### Mode B: explicit frame loop with tracking
Use this when:
- persistent IDs matter
- you want to process a video or stream frame by frame
- you need explicit control over buffering and dropped frames

Example:
```python
results = model.track(
    frame,
    persist=True,
    imgsz=self.imgsz,
    conf=self.conf,
    iou=self.iou,
    rect=True,
    half=self.half,
    retina_masks=self.retina_masks,
    agnostic_nms=self.agnostic_nms,
    max_det=self.max_det,
    tracker=self.tracker,
    verbose=False,
)
```

### Mode C: stream generator
Use this when:
- you want Ultralytics to own the source loop
- input is a video file, camera, or stream URL

Example:
```python
for result in model.predict(
    source,
    stream=True,
    imgsz=self.imgsz,
    conf=self.conf,
    iou=self.iou,
    rect=True,
    half=self.half,
    retina_masks=self.retina_masks,
    agnostic_nms=self.agnostic_nms,
    max_det=self.max_det,
    vid_stride=1,
    stream_buffer=False,
    verbose=False,
):
    ...
```

### Recommendation
Implement **Mode A** first.
Then add **Mode B**.
Use **Mode C** only if you want the Ultralytics generator-based stream loop.

Mode B is usually the easiest streaming architecture to control and debug.

---

## 11. Recommended defaults

These are good initial defaults:

```python
imgsz = 640
conf = 0.25
iou = 0.7
rect = True
half = True           # only if CUDA supports it
max_det = 300
retina_masks = False
agnostic_nms = False  # see discussion below
vid_stride = 1
stream_buffer = False
tracker = "botsort.yaml"
```

### Why these defaults

#### `imgsz=640`
This is the documented default and the reference size used in official tables.

#### `rect=True`
Keeps aspect ratio with minimal padding and is the inference default.

#### `half=True`
Use on supported GPUs to reduce memory and often improve speed.

#### `stream_buffer=False`
This is better for real-time systems. Old frames are dropped instead of creating latency.

#### `retina_masks=False`
Use low-memory / inference-resolution masks at first. Turn on `retina_masks=True` only if downstream code needs masks aligned to the original image resolution.

#### `agnostic_nms=False`
This is a deliberate recommendation for phrase-conditioned outputs. The docs note that YOLOE automatically uses `agnostic_nms=True` during prediction to merge overlapping boxes across classes. That is sensible for large open-vocabulary use, but if you supply multiple custom phrases that may overlap semantically (for example `"door"` and `"pink door"`), cross-class merging can hide candidates. For a phrase-grouped downstream system, it is often safer to explicitly set:
```python
agnostic_nms=False
```
and let downstream logic handle duplicate or overlapping detections.

---

## 12. Important runtime caveats

### Caveat 1: YOLOE outputs default LVIS names if you do not set classes
Always call:
```python
model.set_classes(phrases)
```
for custom phrase-conditioned inference.

### Caveat 2: output is flat, not pre-grouped
You must regroup by `boxes.cls`.

### Caveat 3: track IDs exist only when tracking is enabled
Do not assume `boxes.id` is present after plain `predict()`.

### Caveat 4: mask size depends on `retina_masks`
- `False`: masks match inference size
- `True`: masks match original image size

### Caveat 5: image-specific prompts and batching
The docs note that batch inference is supported, but for image-specific prompts images should be run individually. This matters mainly for visual prompts, not text prompts.

### Caveat 6: phrase order is part of the ABI
Changing phrase order changes class IDs.

---

## 13. Minimal working implementation plan

### Step 1 — install
```bash
pip install -U ultralytics
```

### Step 2 — create wrapper
Implement:
- constructor
- `set_phrases`
- `infer_frame`
- `infer_stream`

### Step 3 — frame path
In `infer_frame`:
1. validate/update phrases
2. run `predict()` or `track()`
3. parse `results[0]`
4. regroup by phrase
5. return grouped structure

### Step 4 — stream path
Implement with OpenCV first:

```python
import cv2

cap = cv2.VideoCapture(source)
while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break
    output = segmenter.infer_frame(frame)
    yield output
```

When tracking is enabled, `infer_frame()` should internally call:
```python
model.track(frame, persist=True, ...)
```

### Step 5 — tests
Write tests that validate:
- phrase parsing
- phrase de-duplication
- stable class-to-phrase mapping
- empty result handling
- track ID optionality
- grouped output shape

---

## 14. Reference implementation skeleton

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np
from ultralytics import YOLOE


def parse_phrase_csv(s: str) -> list[str]:
    out = []
    seen = set()
    for raw in s.split(","):
        p = raw.strip()
        if not p:
            continue
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


@dataclass
class Detection:
    phrase_index: int
    phrase: str
    score: float
    box_xyxy: list[float]
    box_xywh: list[float]
    mask: np.ndarray | None
    mask_polygon_xy: Any
    mask_polygon_xyn: Any
    class_id: int
    track_id: int | None


class YoloeOpenVocabSegmenter:
    def __init__(
        self,
        checkpoint: str = "yoloe-26s-seg.pt",
        imgsz: int | tuple[int, int] = 640,
        conf: float = 0.25,
        iou: float = 0.7,
        device: str | None = None,
        half: bool = False,
        max_det: int = 300,
        retina_masks: bool = False,
        agnostic_nms: bool = False,
        use_tracking: bool = False,
        tracker: str = "botsort.yaml",
    ) -> None:
        self.model = YOLOE(checkpoint)
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.device = device
        self.half = half
        self.max_det = max_det
        self.retina_masks = retina_masks
        self.agnostic_nms = agnostic_nms
        self.use_tracking = use_tracking
        self.tracker = tracker

        self.phrases: list[str] = []
        self._phrase_tuple: tuple[str, ...] = ()

    def set_phrases(self, phrases: list[str]) -> None:
        phrases = [p.strip() for p in phrases if p and p.strip()]
        dedup = []
        seen = set()
        for p in phrases:
            if p not in seen:
                dedup.append(p)
                seen.add(p)

        phrase_tuple = tuple(dedup)
        if phrase_tuple == self._phrase_tuple:
            return

        self.model.set_classes(dedup)
        self.phrases = dedup
        self._phrase_tuple = phrase_tuple

    def _run(self, frame):
        kwargs = dict(
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            rect=True,
            half=self.half,
            max_det=self.max_det,
            retina_masks=self.retina_masks,
            agnostic_nms=self.agnostic_nms,
            verbose=False,
        )
        if self.device is not None:
            kwargs["device"] = self.device

        if self.use_tracking:
            return self.model.track(frame, persist=True, tracker=self.tracker, **kwargs)
        return self.model.predict(frame, **kwargs)

    def infer_frame(self, frame, phrases: list[str] | None = None) -> dict[str, Any]:
        if phrases is not None:
            self.set_phrases(phrases)

        if not self.phrases:
            raise ValueError("No phrases configured")

        results = self._run(frame)
        result = results[0]

        grouped: list[list[Detection]] = [[] for _ in self.phrases]

        boxes = result.boxes
        masks = result.masks

        if boxes is None or len(boxes) == 0:
            return {
                "phrases": self.phrases,
                "detections_by_phrase": grouped,
            }

        xyxy = boxes.xyxy.cpu().numpy()
        xywh = boxes.xywh.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)

        track_ids = None
        if getattr(boxes, "is_track", False) and boxes.id is not None:
            track_ids = boxes.id.int().cpu().numpy()

        mask_data = masks.data.cpu().numpy() if masks is not None else None
        mask_xy = masks.xy if masks is not None else None
        mask_xyn = masks.xyn if masks is not None else None

        for i in range(len(cls)):
            c = int(cls[i])
            if c < 0 or c >= len(self.phrases):
                continue

            grouped[c].append(
                Detection(
                    phrase_index=c,
                    phrase=self.phrases[c],
                    score=float(conf[i]),
                    box_xyxy=xyxy[i].tolist(),
                    box_xywh=xywh[i].tolist(),
                    mask=None if mask_data is None else mask_data[i],
                    mask_polygon_xy=None if mask_xy is None else mask_xy[i],
                    mask_polygon_xyn=None if mask_xyn is None else mask_xyn[i],
                    class_id=c,
                    track_id=None if track_ids is None else int(track_ids[i]),
                )
            )

        return {
            "phrases": self.phrases,
            "detections_by_phrase": grouped,
        }

    def infer_stream(self, source, phrases: list[str] | None = None) -> Iterator[dict[str, Any]]:
        import cv2

        if phrases is not None:
            self.set_phrases(phrases)

        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open source: {source}")

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield self.infer_frame(frame)
        finally:
            cap.release()
```

---

## 15. How to adapt the output to downstream code

The wrapper should be the only place that knows about Ultralytics internals.

Downstream code should consume a model-agnostic schema such as:

```python
{
    "phrases": [...],
    "detections_by_phrase": [...]
}
```

This makes it easy to:
- swap YOLOE for another detector later
- preserve a stable contract
- attach extra metadata later (depth, 3D points, timestamps, frame IDs)

Recommended extensions:
- add `timestamp`
- add `frame_index`
- add `model_name`
- add `orig_shape`
- add `preprocess_shape`
- add `latency_ms`

---

## 16. Streaming implementation advice

### Preferred first version
Use an explicit frame loop with OpenCV and call:
```python
model.track(frame, persist=True)
```
or:
```python
model.predict(frame)
```

Reasons:
- easiest to debug
- easiest to integrate with other per-frame systems
- easiest place to add metrics and backpressure handling

### Low-latency stream settings
For real-time behavior:
- `stream_buffer=False`
- `vid_stride=1`
- `half=True` on supported GPUs
- `rect=True`

### When to drop frames
If the stream FPS exceeds inference FPS and low latency matters more than processing every frame, prefer dropping frames rather than buffering indefinitely.

---

## 17. Export path (optional)

If the phrase list is stable for a deployment configuration, you can set classes first, then export.

Example:
```python
from ultralytics import YOLOE

model = YOLOE("yoloe-26l-seg.pt")
model.set_classes(["person", "bus"])
export_model = model.export(format="onnx")
model = YOLOE(export_model)
```

Use export only after the basic Python path works.

Recommended order:
1. get Python implementation working
2. verify outputs and grouping
3. freeze phrase list if needed
4. export to ONNX / TensorRT

---

## 18. Fine-tuning path (optional)

Only do this if zero-shot behavior is not strong enough.

Key points:
- official YOLOE fine-tuning for segmentation uses `YOLOEPESegTrainer`
- detection fine-tuning uses `YOLOEPETrainer`
- official YOLOE training expects **segment annotations** for train data

Example segmentation fine-tune pattern:
```python
from ultralytics import YOLOE
from ultralytics.models.yolo.yoloe import YOLOEPESegTrainer

model = YOLOE("yoloe-26s-seg.pt")
results = model.train(
    data="your-seg-dataset.yaml",
    epochs=80,
    patience=10,
    trainer=YOLOEPESegTrainer,
)
```

For a first implementation pass, fine-tuning is not required.

---

## 19. Common failure modes

### Failure mode: empty detections for all phrases
Check:
- phrase spelling
- confidence threshold too high
- image size too small
- wrong checkpoint (detect instead of seg, or prompt-free instead of prompted)

### Failure mode: correct detections but wrong phrase group
Cause:
- phrase order changed without updating grouping logic

### Failure mode: no track IDs
Cause:
- used `predict()` instead of `track()`
- `boxes.id` only exists when tracking is active

### Failure mode: masks wrong shape for downstream code
Cause:
- `retina_masks=False`
- downstream assumes original-image-size masks

### Failure mode: overlapping phrases suppress each other
Cause:
- YOLOE prediction path using class-agnostic NMS
Fix:
- pass `agnostic_nms=False`

---

## 20. Implementation checklist

Use this checklist during coding:

- [ ] load `yoloe-26*-seg.pt`
- [ ] parse phrase CSV into list
- [ ] call `model.set_classes(phrases)` once per phrase change
- [ ] implement `infer_frame`
- [ ] implement `infer_stream`
- [ ] parse `boxes.xyxy`, `boxes.xywh`, `boxes.conf`, `boxes.cls`
- [ ] parse `boxes.id` when tracking is active
- [ ] parse `masks.data`, `masks.xy`, `masks.xyn`
- [ ] regroup detections by phrase/class ID
- [ ] expose a stable output schema
- [ ] add tests for empty results / phrase remapping / tracking optionality
- [ ] add config knobs for `imgsz`, `conf`, `iou`, `retina_masks`, `agnostic_nms`
- [ ] document the model/phrase order ABI

---

## 21. Most relevant code-reading order in the repo

If the coding pass needs to inspect source code, read in this order:

1. `ultralytics/models/yolo/model.py`
   - confirm `YOLOE` methods and task map
   - inspect `set_classes`, `get_text_pe`, `predict`

2. `ultralytics/engine/results.py`
   - confirm exact output schema and tensor properties

3. `ultralytics/models/yolo/yoloe/predict.py`
   - inspect visual prompt predictor behavior
   - useful if adding visual prompting later

4. `ultralytics/cfg/default.yaml`
   - confirm default runtime arguments

---

## 22. Final recommendation

For the first implementation pass:

- Use `YOLOE("yoloe-26s-seg.pt")`
- Use **text prompts only**
- Use **frame-level inference first**
- Add **tracking second**
- Return a **ragged per-phrase grouped structure**
- Keep all Ultralytics-specific logic inside one wrapper module

That is the simplest and most robust path to a working implementation.

---

## 23. Quick-reference snippets

### Parse CSV and run one frame
```python
phrases = parse_phrase_csv("pink door, froggy character")
segmenter.set_phrases(phrases)
out = segmenter.infer_frame(frame)
```

### Single-shot predict
```python
from ultralytics import YOLOE

model = YOLOE("yoloe-26s-seg.pt")
model.set_classes(["pink door", "froggy character"])
results = model.predict(frame, imgsz=640, conf=0.25, agnostic_nms=False)
result = results[0]
```

### Frame loop with tracking
```python
import cv2
from ultralytics import YOLOE

model = YOLOE("yoloe-26s-seg.pt")
model.set_classes(["pink door", "froggy character"])

cap = cv2.VideoCapture(source)
while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break
    results = model.track(frame, persist=True, tracker="botsort.yaml", agnostic_nms=False)
    result = results[0]
    # parse result here
cap.release()
```

### Stream generator
```python
from ultralytics import YOLOE

model = YOLOE("yoloe-26s-seg.pt")
model.set_classes(["pink door", "froggy character"])

for result in model.predict(
    source,
    stream=True,
    imgsz=640,
    conf=0.25,
    vid_stride=1,
    stream_buffer=False,
    agnostic_nms=False,
):
    # parse each result here
    ...
```

---

## 24. References

Official docs and code:

- `https://docs.ultralytics.com/models/yoloe/`
- `https://docs.ultralytics.com/models/yolo26/`
- `https://docs.ultralytics.com/modes/predict/`
- `https://docs.ultralytics.com/modes/track/`
- `https://docs.ultralytics.com/usage/cfg/`
- `https://docs.ultralytics.com/reference/engine/results/`
- `https://github.com/ultralytics/ultralytics`
- `https://github.com/ultralytics/ultralytics/blob/main/ultralytics/models/yolo/model.py`
- `https://github.com/ultralytics/ultralytics/blob/main/ultralytics/models/yolo/yoloe/predict.py`
- `https://github.com/ultralytics/ultralytics/blob/main/ultralytics/engine/results.py`
