"""Measure DeepShield on YOUR images, and (optionally) learn how much to trust each model.

    python -m tools.evaluate my_test_set          # just report
    python -m tools.evaluate my_test_set --fit    # also write backend/calibration.json (used automatically)

my_test_set/ needs two sub-folders of images:
    real/   photos you KNOW are genuine (include phone selfies, WhatsApp copies, screenshots...)
    fake/   images you KNOW are AI-generated / deepfaked
Use at least 20-30 of each, and make them look like the images you will really check.
To go back to the default behaviour, delete backend/calibration.json.
"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from backend import detector

EXT = {".jpg", ".jpeg", ".png", ".webp"}
CAL = Path(detector.CALIB_PATH)


def load(folder, label):
    return [(p, label) for p in sorted(Path(folder).iterdir()) if p.suffix.lower() in EXT]


def fit_logistic(X, y, l2=1.0, steps=4000, lr=0.05):
    """Tiny L2-regularised logistic regression (numpy only). Returns (weights, bias)."""
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        w -= lr * (X.T @ (p - y) / len(y) + l2 * w / len(y))
        b -= lr * np.mean(p - y)
    return w, b


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def main(root, fit):
    detector.CALIB_PATH = str(Path(root) / ".none")      # score with the raw models, ignoring any old calibration
    detector._calib = {}
    items = load(Path(root) / "real", 0) + load(Path(root) / "fake", 1)
    if not items:
        sys.exit("No images found in real/ and fake/")
    names, rows, y = None, [], []
    for p, label in items:
        img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        _, det = detector._ensemble(img, use_all=True)
        d = {x["model"]: x["score"] for x in det}
        names = names or list(d)
        rows.append([d[n] for n in names]); y.append(label)
        print(f"{'FAKE' if label else 'REAL':4}  " + "  ".join(f"{n.split('/')[-1][:18]}={d[n]:5.1%}" for n in names) + f"  {p.name}")
    S, y = np.array(rows), np.array(y)
    print("\nEach model ALONE, threshold 0.5 (how often it is right on your images):")
    for i, n in enumerate(names):
        pred = S[:, i] >= 0.5
        print(f"  {n:45} real->real {np.mean(~pred[y == 0]):4.0%}   fake->fake {np.mean(pred[y == 1]):4.0%}")
    if len(set(y)) < 2 or min(np.bincount(y)) < 5:
        sys.exit("\nNeed at least 5 real and 5 fake images to learn weights.")
    X = np.log(np.clip(S, 1e-3, 1 - 1e-3) / (1 - np.clip(S, 1e-3, 1 - 1e-3)))
    w, b = fit_logistic(X, y)
    # leave-one-out check: how well does the learned combination do on images it was NOT trained on?
    loo = [sigmoid(X[i] @ ww + bb) for i in range(len(y))
           for ww, bb in [fit_logistic(np.delete(X, i, 0), np.delete(y, i))]]
    loo = np.array(loo)
    print(f"\nLearned combination, tested on unseen images (leave-one-out): "
          f"real->real {np.mean(loo[y == 0] < 0.5):.0%}   fake->fake {np.mean(loo[y == 1] >= 0.5):.0%}")
    for n, wi in zip(names, w):
        print(f"  weight {wi:+.2f}  {n}")
    if len(y) < 30:
        print("  (fewer than 30 images: treat these numbers as rough, add more for a trustworthy result)")
    if fit:
        CAL_OUT = Path(detector.__file__).with_name("calibration.json")
        CAL_OUT.write_text(json.dumps({"weights": dict(zip(names, map(float, w))), "bias": float(b)}, indent=2))
        print(f"\nSaved {CAL_OUT}. Restart the backend to use it.")
    else:
        print("\nRe-run with --fit to save these weights.")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args[0] if args else "my_test_set", "--fit" in sys.argv)
