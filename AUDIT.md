# DeepShield audit (code read-through, Dec 2026)

Verified by reading the code. Nothing here is a measured accuracy figure: no accuracy has been measured yet,
because no labelled benchmark dataset existed. Run `python -m tools.benchmark` to get real numbers.

## What the project actually contains
* Pretrained Hugging Face image classifiers loaded with `transformers` (see `backend/detector.py`).
* **No EfficientNet, no custom PyTorch architecture, no local checkpoint files** (.pt/.pth/.safetensors).
  The brief mentions these; they do not exist in this project, so nothing was changed or invented for them.

## Pipeline checks
| Area | Finding |
|---|---|
| Image decode / colour | PIL, `exif_transpose` then `convert("RGB")`. Correct. |
| Resize + normalisation | Done inside each model's own `AutoImageProcessor` (correct size/mean/std for that model). No bug found. Note it resizes the whole image to the model's square input, so fine pixel-level traces are partly lost. |
| Video colour | OpenCV frames are BGR; they are converted to RGB before scoring. Correct. |
| Eval mode | `.eval()` and `torch.no_grad()` are set. Correct. |
| Label mapping | The "fake" output is found by matching label names (`fake`, `ai`, `artificial`, `deepfake`...). Plausible, but only runtime can confirm it: the map actually used per model is now returned by `/api/health` (`label_maps`). Check it once after the first analysis. |
| Face handling | OpenCV Haar cascade (frontal faces only). Misses side/tilted/small faces; then face models fall back to the whole image. A known limitation, not fixed (a better detector needs a model download). |
| Ensemble | Earlier versions let face-swap models outvote general detectors; face-swap models often call fully AI-generated faces "real". Default now = mean of whole-image models; learned weights replace it after benchmarking. |
| Thresholds | 35% / 65% were arbitrary. Now chosen on a validation split (`tools/benchmark.py`), or default + clearly labelled "not validated". |
| Confidence text | The UI said "the model is X% confident", computed as `max(p, 1-p)`. That is not accuracy and was misleading. Replaced with Fake and Real probability, the reason for the verdict, and the calibration status. |
| Video | Was: 16 frames from 0-100%, plain mean, no per-frame faces. Now: 5-95% sampling, full ensemble per frame, clip score = median, plus fraction flagged / longest run / jitter. Verdict can be downgraded REAL -> INCONCLUSIVE when 3+ consecutive frames look fake. These rules are heuristics, not validated. |
| Frontend | Renders the backend response (no hard-coded verdicts). `static/index.html` (served at `http://127.0.0.1:8000/`) is an older UI and was not updated; use the root `index.html` via Live Server. |

## Likely cause of wrong results seen so far
Domain mismatch, not a preprocessing bug: these detectors were trained on particular generators/datasets and are
unreliable on re-compressed phone photos (WhatsApp etc.), film grain and low resolution. Fix = measure on your own
kind of images and weight/threshold accordingly.
