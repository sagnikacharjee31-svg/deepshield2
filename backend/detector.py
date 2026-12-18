"""DeepShield detector: an ENSEMBLE of pretrained classifiers, so one over-confident model cannot decide alone.

Why: a single AI-image classifier is often badly wrong on phone photos that were recompressed / stripped of
metadata (WhatsApp, Instagram...), calling real selfies "100% fake". Here:
  * several different models each score the image ("general" models score the whole picture,
    "face" models score each detected face crop, which is what deepfake detectors are trained on),
  * by default the whole-image models are averaged (disagreement -> near the middle -> INCONCLUSIVE),
  * run `python -m tools.evaluate <folder> --fit` on your labelled real/fake images to LEARN how much to trust
    each model; that writes backend/calibration.json, which is then used automatically.

Public API used by backend/main.py:
    MODEL_ID, loaded()
    analyze_image(PIL.Image RGB) -> dict
    analyze_video(path, frames)  -> dict

Choose models with the DEEPSHIELD_MODELS env var: comma separated "huggingface_id:kind" (kind = general | face), e.g.
    DEEPSHIELD_MODELS="Organika/sdxl-detector:general,dima806/deepfake_vs_real_image_detection:face"
"""
import base64, io, json, math, os
import cv2
import numpy as np
from PIL import Image

DEFAULT_MODELS = ",".join([
    "Organika/sdxl-detector:general",
    "umm-maybe/AI-image-detector:general",
    "dima806/deepfake_vs_real_image_detection:face",
    "prithivMLmods/Deep-Fake-Detector-v2-Model:face",
])
SPECS = []
for _item in os.getenv("DEEPSHIELD_MODELS", DEFAULT_MODELS).split(","):
    _id, _, _kind = _item.strip().partition(":")
    if _id:
        SPECS.append((_id, _kind or "general"))
MODEL_ID = "Ensemble: " + " + ".join(i.split("/")[-1] for i, _ in SPECS)

GRID = 6             # occlusion heat-map grid (GRID x GRID patches)
FAKE_WORDS = ("fake", "artificial", "generated", "synthetic", "deepfake")

_loaded = {}         # model id -> (processor, model, fake_idx) or None if it failed to load
_errors = {}         # model id -> reason it was skipped
_face_cascade = None
_calib = None
_labels = {}          # model id -> label map actually used (shown on /api/health so it can be checked)
CALIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration.json")


# ---------------------------------------------------------------- models
def label_info():
    return _labels


def calibration_status():
    """What the verdict thresholds and weights are based on - shown in every report."""
    c = _calibration()
    if not c:
        return {"status": "default", "detail": "Default weights and thresholds. Not validated on labelled data."}
    v = c.get("validation") or {}
    return {"status": "validated" if c.get("validated") else "trained", "validation": v,
            "detail": c.get("note", "")}


def loaded():
    return any(v is not None for v in _loaded.values())


def _get(model_id):
    """Load a model once. Returns None (and remembers why) if it cannot be loaded, so the others still work."""
    if model_id in _loaded:
        return _loaded[model_id]
    try:
        import torch  # noqa: F401
        from transformers import AutoImageProcessor, AutoModelForImageClassification
    except ImportError as e:
        raise RuntimeError(f"Missing package: {e}. Run: pip install torch transformers") from e
    try:
        proc = AutoImageProcessor.from_pretrained(model_id)
        model = AutoModelForImageClassification.from_pretrained(model_id).eval()
        labels = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
        idx = [k for k, v in labels.items() if v in ("ai", "fake") or any(w in v for w in FAKE_WORDS)]
        if not idx:
            raise ValueError(f"labels {list(labels.values())} contain nothing like 'fake/AI'")
        _loaded[model_id] = (proc, model, idx[0])
        _labels[model_id] = {"labels": {str(k): v for k, v in labels.items()}, "fake_index": idx[0], "fake_label": labels[idx[0]]}
    except Exception as e:
        _errors[model_id] = str(e)[:200]
        print(f"[DeepShield] skipping {model_id}: {e}")
        _loaded[model_id] = None
    return _loaded[model_id]


def _score(model_id, images, batch=16):
    """Raw probability (0-1) that each PIL image is fake according to ONE model."""
    import torch
    proc, model, fake_idx = _get(model_id)
    out = []
    for i in range(0, len(images), batch):
        inputs = proc(images=[im.convert("RGB") for im in images[i:i + batch]], return_tensors="pt")
        with torch.no_grad():
            probs = torch.softmax(model(**inputs).logits, dim=-1)[:, fake_idx]
        out += [float(p) for p in probs]
    return out


def _logit(p):
    p = min(max(p, 1e-3), 1 - 1e-3)
    return math.log(p / (1 - p))


def _calibration():
    """Weights learned from YOUR labelled images by `python -m tools.evaluate <folder> --fit` (optional)."""
    global _calib
    if _calib is None:
        try:
            _calib = json.load(open(CALIB_PATH))
        except (OSError, ValueError):
            _calib = {}
    return _calib


# ---------------------------------------------------------------- faces
def _faces(img, limit=4):
    """Padded crops of the largest detected faces (OpenCV Haar cascade; empty list if none found)."""
    global _face_cascade
    if _face_cascade is None:
        _face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if _face_cascade.empty():          # cascade file missing: carry on with whole-image scoring
        return []
    rgb = np.array(img.convert("RGB"))
    scale = 800 / max(rgb.shape[:2]) if max(rgb.shape[:2]) > 800 else 1.0   # detect on a smaller copy
    small = cv2.resize(rgb, None, fx=scale, fy=scale) if scale < 1 else rgb
    gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY))
    side = min(gray.shape[:2])
    found = _face_cascade.detectMultiScale(gray, 1.1, 6, minSize=(max(40, side // 12),) * 2)
    crops = []
    for x, y, w, h in sorted(found, key=lambda f: -f[2] * f[3])[:limit]:
        x, y, w, h = (int(v / scale) for v in (x, y, w, h))
        pad = int(0.3 * max(w, h))
        box = (max(0, x - pad), max(0, y - pad), min(img.width, x + w + pad), min(img.height, y + h + pad))
        crops.append(img.crop(box))
    return crops


# ---------------------------------------------------------------- ensemble
def _combine(details):
    """Merge per-model scores into one fake probability.
    * With calibration.json (fitted by tools/benchmark.py or the in-app Train button): learned weights on the
      logit of each model's score, plus optional Platt scaling fitted on a validation split.
    * Without it: the plain average of the GENERAL (whole-image) models, clipped to [0.02, 0.98].
      Face-swap models are NOT used by default because they tend to call fully AI-generated faces "real"."""
    cal = _calibration()
    if cal:
        w = cal["weights"]
        z = cal["bias"] + sum(w[d["model"]] * _logit(d["score"]) for d in details if d["model"] in w)
        if cal.get("platt"):
            z = cal["platt"]["a"] * z + cal["platt"]["b"]
        return min(max(1 / (1 + math.exp(-z)), 0.005), 0.995)
    use = [d for d in details if d["kind"] == "general"] or details
    return min(max(float(np.mean([d["score"] for d in use])), 0.02), 0.98)


def _ensemble(img, use_all=True):
    """-> (combined fake probability, per-model details). use_all=False would skip models the verdict does not need."""
    img = img.convert("RGB")
    cal = _calibration()
    faces = _faces(img) if (use_all or cal or any(k == "face" for _, k in SPECS)) else []
    details = []
    for model_id, kind in SPECS:
        if not use_all and (model_id not in cal["weights"] if cal else kind != "general"):
            continue                                     # not needed for the verdict: do not even load it
        if _get(model_id) is None:
            continue
        if kind == "face":
            views = faces or [img]                      # no face found: fall back to the whole image
        else:
            views = [img, img.transpose(Image.FLIP_LEFT_RIGHT)]
        details.append({"model": model_id, "kind": kind, "score": float(np.mean(_score(model_id, views))),
                        "faces": len(faces) if kind == "face" else None})
    if not details:
        raise OSError("No detection model could be loaded: " + "; ".join(f"{k}: {v}" for k, v in _errors.items()))
    return _combine(details), details


# ---------------------------------------------------------------- output helpers
def _data_uri(img, size=512, quality=85):
    img = img.copy()
    img.thumbnail((size, size))
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _heatmap(img):
    """Occlusion map: grey out each grid cell and see how much the fake score drops.
    Returns a data URI (red overlay on the image) or None if no area stands out."""
    mid = next((m for m, k in SPECS if k == "general" and _get(m)), None) or next(m for m, _ in SPECS if _get(m))
    base = img.convert("RGB").resize((224, 224))
    base_p = _score(mid, [base])[0]
    cell = 224 // GRID + 1
    grey = Image.new("RGB", (cell, cell), (128, 128, 128))
    variants = []
    for r in range(GRID):
        for c in range(GRID):
            v = base.copy()
            v.paste(grey, (c * 224 // GRID, r * 224 // GRID))
            variants.append(v)
    drops = np.clip(base_p - np.array(_score(mid, variants)), 0, None).reshape(GRID, GRID)
    if drops.max() < 0.02:
        return None
    mask = Image.fromarray((drops / drops.max() * 255).astype(np.uint8)).resize(img.size, Image.BICUBIC)
    m = np.array(mask, dtype=np.float32)[..., None] / 255.0
    red = np.zeros((*m.shape[:2], 3), np.float32)
    red[..., 0] = 255
    blended = np.array(img.convert("RGB"), np.float32) * (1 - 0.6 * m) + red * 0.6 * m
    return _data_uri(Image.fromarray(blended.astype(np.uint8)))


# ---------------------------------------------------------------- public API
def analyze_image(img):
    img = img.convert("RGB")
    p, details = _ensemble(img)
    return {"fake_probability": p, "models": details, "faces": max((d["faces"] or 0) for d in details),
            "preview": _data_uri(img),
            "heatmap": _heatmap(img) if p >= 0.5 else None}


def analyze_video(path, frames=16):
    """Sample `frames` frames evenly between 5% and 95% of the clip (the very first/last frames are often black
    or fades), score each with the full ensemble (face crops where a face is found), and return the per-frame
    scores. The clip-level fake_probability is the MEDIAN frame score; backend/verdict.py turns the frame scores
    into a verdict and checks for a manipulated stretch."""
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            raise ValueError("Video could not be opened")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        if total <= 0:
            raise ValueError("Video has no readable frames")
        fps = fps if fps > 0 else 25.0
        lo, hi = int(total * 0.05), max(int(total * 0.05), int(total * 0.95) - 1)
        idxs = sorted(set(np.linspace(lo, hi, num=min(frames, hi - lo + 1)).astype(int).tolist()))
        meta, failed = [], 0
        for i in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, bgr = cap.read()
            if not ok:
                failed += 1
                continue
            im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))      # OpenCV is BGR, the models expect RGB
            p, details = _ensemble(im)
            meta.append({"time": round(i / fps, 2), "preview": _data_uri(im, 200, 75), "fake_probability": p,
                         "faces": max((d["faces"] or 0) for d in details), "models": details})
    finally:
        cap.release()
    if not meta:
        raise ValueError("No frames could be read from the video")
    scores = [m["fake_probability"] for m in meta]
    return {"fake_probability": float(np.median(scores)), "frames": meta, "frames_failed": failed,
            "duration": round(total / fps, 1), "models": meta[len(meta) // 2]["models"]}
