"""Proper benchmark for DeepShield: leakage-safe split, calibration on held-out data, full metrics.

    python -m tools.benchmark dataset                       # report only
    python -m tools.benchmark dataset --save                # also write backend/calibration.json
    python -m tools.benchmark dataset --videos dataset_videos

dataset/ layout (images .jpg .jpeg .png .webp). Folder name = category; `real` is the only genuine class:
    dataset/real/            genuine photos
    dataset/ai_generated/    fully AI-generated images
    dataset/manipulated/     edited / photoshopped real photos
    dataset/deepfake/        face swaps / facial manipulation
dataset_videos/ (optional, .mp4 .mov .avi): real/ and any other folder(s) of manipulated videos.

What it does
  1. Groups exact and near-duplicate images (SHA1 + perceptual hash) and splits WHOLE GROUPS 60/20/20 into
     train/validation/test, per category, so the same picture never appears on both sides (no data leakage).
  2. Scores every image with every model (cached in .benchmark_cache.json).
  3. TRAIN: learns model weights. VALIDATION: Platt-calibrates the probability and picks the Real/Fake limits.
     TEST: used once, only to report metrics. Nothing is tuned on it.
  4. Reports accuracy, precision, recall, F1, false positive / negative rate and the confusion matrix, with
     95% intervals, and compares against single models and the default averaging.
  5. Videos (optional) are never trained on: they are scored with the final image calibration as a pure test.
Identities and photo sessions should not be shared between splits: put near-identical shots of the same
person/scene in the dataset only if you accept that, otherwise group them by session before running.
"""
import argparse, hashlib, json, random, sys, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from backend import calibrate as C, detector, verdict

IMG = {".jpg", ".jpeg", ".png", ".webp"}
VID = {".mp4", ".mov", ".avi"}
CACHE = Path(".benchmark_cache.json")


# ---------------------------------------------------------------- dataset + leakage-safe split
def ahash(img, size=8):
    a = np.asarray(img.convert("L").resize((size, size), Image.LANCZOS), float)
    return (a > a.mean()).flatten()


def collect(root):
    items = []
    for cat in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        for f in sorted(cat.iterdir()):
            if f.suffix.lower() in IMG:
                raw = f.read_bytes()
                img = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
                items.append({"path": f, "cat": cat.name, "y": 0 if cat.name.lower() == "real" else 1,
                              "sha": hashlib.sha1(raw).hexdigest(), "hash": ahash(img)})
    return items


def group_duplicates(items, max_bits=6):
    """Union-find over exact (same SHA1) and near-duplicate (perceptual hash within max_bits) images."""
    parent = list(range(len(items)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    H = np.array([it["hash"] for it in items])
    for i in range(len(items)):
        d = (H[i + 1:] != H[i]).sum(axis=1)
        for j in np.nonzero(d <= max_bits)[0]:
            parent[find(i)] = find(i + 1 + j)
    seen = {}
    for i, it in enumerate(items):
        if it["sha"] in seen:
            parent[find(i)] = find(seen[it["sha"]])
        seen.setdefault(it["sha"], i)
    groups = {}
    for i in range(len(items)):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def split(items, groups, seed, ratios=(0.6, 0.2, 0.2)):
    """Assign each GROUP to train/val/test. Conflicting groups (a real and a fake that look identical) are dropped."""
    rng = random.Random(seed)
    clean, dropped = [], 0
    for g in groups:
        if len({items[i]["y"] for i in g}) > 1:
            dropped += len(g); continue
        clean.append(g)
    out = {"train": [], "val": [], "test": []}
    for cat in sorted({items[g[0]]["cat"] for g in clean}):
        gs = [g for g in clean if items[g[0]]["cat"] == cat]
        rng.shuffle(gs)
        total, acc = sum(len(g) for g in gs), 0
        for g in gs:
            frac = acc / total
            part = "train" if frac < ratios[0] else "val" if frac < ratios[0] + ratios[1] else "test"
            out[part] += g; acc += len(g)
    return out, dropped


# ---------------------------------------------------------------- scoring with cache
def score_all(items, names):
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    key = lambda it: it["sha"] + "|" + ",".join(names)
    todo = [it for it in items if key(it) not in cache]
    for n, it in enumerate(todo, 1):
        img = ImageOps.exif_transpose(Image.open(it["path"])).convert("RGB")
        _, det = detector._ensemble(img)
        cache[key(it)] = {d["model"]: d["score"] for d in det}
        print(f"  scored {n}/{len(todo)}  {it['path'].name}", end="\r")
        if n % 20 == 0:
            CACHE.write_text(json.dumps(cache))
    CACHE.write_text(json.dumps(cache))
    return np.array([[cache[key(it)][n] for n in names] for it in items])


# ---------------------------------------------------------------- reporting
def pc(x):
    return "n/a" if x is None else f"{x:.1%}"


def show(title, m):
    cm = m["confusion_matrix"]
    ci = m["accuracy_decided_ci95"]
    print(f"\n{title}  (n={m['n']}: {m['n_real']} real, {m['n_fake']} fake; limits {m['thresholds']['low']:.2f}/{m['thresholds']['high']:.2f})")
    print(f"  confusion matrix (rows = truth, cols = verdict)   real  uncertain  fake")
    print(f"      truth real                                      {cm['real']['real']:4}  {cm['real']['uncertain']:9}  {cm['real']['fake']:4}")
    print(f"      truth fake                                      {cm['fake']['real']:4}  {cm['fake']['uncertain']:9}  {cm['fake']['fake']:4}")
    print(f"  decided {pc(m['coverage'])} of images | accuracy on decided {pc(m['accuracy_decided'])} (95% CI {ci[0]:.0%}-{ci[1]:.0%})")
    print(f"  precision {pc(m['precision'])}  recall {pc(m['recall'])}  F1 {pc(m['f1'])}  "
          f"false-positive rate {pc(m['false_positive_rate'])}  false-negative rate {pc(m['false_negative_rate'])}")
    print(f"  accuracy if forced to pick (0.5 cut, no 'uncertain'): {pc(m['accuracy_at_0.5_no_abstain'])}")


def sigm_p(S, names, w, b, platt):
    z = C.logit(S) @ np.array([w[n] for n in names]) + b
    return C.sigmoid(platt[0] * z + platt[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset"); ap.add_argument("--videos"); ap.add_argument("--save", action="store_true")
    ap.add_argument("--alpha", type=float, default=0.05, help="target error rate when choosing Real/Fake limits")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-small", action="store_true", help="run on tiny datasets (numbers will be unreliable)")
    a = ap.parse_args()
    detector._calib = {}                                  # score with the raw models, ignoring any old calibration
    detector.CALIB_PATH = ""
    names = [i for i, _ in detector.SPECS]

    if not Path(a.dataset).is_dir():
        sys.exit(f"Folder '{a.dataset}' not found. Run this from the deepshield folder (see dataset/README.txt).")
    items = collect(a.dataset)
    if not items:
        sys.exit("The dataset folder has no images yet. Put labelled images in dataset/real, dataset/ai_generated, "
                 "dataset/manipulated and dataset/deepfake (see dataset/README.txt), then run again.")
    groups = group_duplicates(items)
    parts, dropped = split(items, groups, a.seed)
    print(f"{len(items)} images in {len(groups)} duplicate-groups; {dropped} dropped (identical-looking images with conflicting labels).")
    for k, v in parts.items():
        ys = [items[i]["y"] for i in v]
        print(f"  {k:5} {len(v):4} images  ({ys.count(0)} real, {ys.count(1)} fake)")
        if (ys.count(0) < 10 or ys.count(1) < 10) and not a.allow_small:
            sys.exit(f"\nThe {k} split has fewer than 10 real or 10 fake images, so the numbers would mean nothing. "
                     "Add more images, or pass --allow-small to run anyway for a smoke test.")
    S = score_all(items, names)
    y = np.array([it["y"] for it in items])
    idx = {k: np.array(v) for k, v in parts.items()}

    # 1) TRAIN: stacker weights   2) VAL: Platt + limits   3) TEST: report only
    w, b = C.fit_logistic(C.logit(S[idx["train"]]), y[idx["train"]])
    z = lambda ids: C.logit(S[ids]) @ w + b
    pa, pb = C.fit_platt(z(idx["val"]), y[idx["val"]])
    p_val = C.sigmoid(pa * z(idx["val"]) + pb)
    low, high = C.pick_thresholds(p_val, y[idx["val"]], a.alpha)
    p_test = C.sigmoid(pa * z(idx["test"]) + pb)
    weights = dict(zip(names, map(float, w)))
    print("\nLearned model weights (train split):")
    for n, v in weights.items():
        print(f"  {v:+.2f}  {n}")
    m_val, m_test = C.metrics(p_val, y[idx["val"]], low, high), C.metrics(p_test, y[idx["test"]], low, high)
    show("VALIDATION (used to choose the limits)", m_val)
    show("TEST (held out, reported once)  <-- the figures that matter", m_test)

    print("\nBaselines on the same TEST images (0.5 cut, no 'uncertain'):")
    base = {}
    for i, n in enumerate(names):
        pred = S[idx["test"], i] >= 0.5
        yt = y[idx["test"]]
        base[n] = {"real_ok": float(np.mean(~pred[yt == 0])), "fake_ok": float(np.mean(pred[yt == 1]))}
        print(f"  {n:45} real->real {pc(base[n]['real_ok'])}   fake->fake {pc(base[n]['fake_ok'])}")
    gen = [i for i, (_, k) in enumerate(detector.SPECS) if k == "general"]
    pd = S[idx["test"]][:, gen].mean(axis=1)
    print(f"  {'default: mean of general models, 0.35/0.65':45} ", end="")
    md = C.metrics(pd, y[idx["test"]], 0.35, 0.65)
    print(f"accuracy on decided {pc(md['accuracy_decided'])}, coverage {pc(md['coverage'])}, FPR {pc(md['false_positive_rate'])}, FNR {pc(md['false_negative_rate'])}")

    per_cat = {}
    print("\nTEST recall by category (how often each kind of fake is caught, at the chosen limits):")
    for cat in sorted({it["cat"] for it in items} - {"real"}):
        sel = [j for j, i in enumerate(idx["test"]) if items[i]["cat"] == cat]
        if sel:
            caught = int(np.sum(p_test[sel] >= high)); per_cat[cat] = {"n": len(sel), "caught": caught}
            print(f"  {cat:15} {caught}/{len(sel)} flagged fake   ({np.sum(p_test[sel] <= low)} called real, {np.sum((p_test[sel] > low) & (p_test[sel] < high))} uncertain)")

    report = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": a.seed, "alpha": a.alpha, "models": names,
              "split_sizes": {k: len(v) for k, v in parts.items()}, "weights": weights, "platt": {"a": pa, "b": pb},
              "validation": m_val, "test": m_test, "per_category_test": per_cat, "single_models_test": base,
              "caveat": "Figures hold only for data like this dataset. Small or unrepresentative datasets give unreliable numbers."}

    if a.videos:                                          # never trained on: pure test with the final calibration
        detector._calib = {"weights": weights, "bias": float(b), "platt": {"a": pa, "b": pb}}
        vids = [(f, 0 if f.parent.name.lower() == "real" else 1) for d in sorted(Path(a.videos).iterdir()) if d.is_dir()
                for f in sorted(d.iterdir()) if f.suffix.lower() in VID]
        pv, yv = [], []
        for f, label in vids:
            r = detector.analyze_video(str(f), 16)
            v, st, _ = verdict.decide_video([x["fake_probability"] for x in r["frames"]], [x["time"] for x in r["frames"]], low, high)
            pv.append(r["fake_probability"]); yv.append(label)
            print(f"  {f.parent.name}/{f.name}: {v}  median {r['fake_probability']:.2f}  flagged frames {st['flagged_fraction']:.0%}")
        if len(set(yv)) == 2:
            mv = C.metrics(pv, yv, low, high)
            show("VIDEOS (test only; clip median score, same limits)", mv)
            report["videos"] = mv
        else:
            print("Need both real and manipulated videos for video metrics.")

    Path("reports").mkdir(exist_ok=True)
    out = Path("reports") / f"benchmark_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=2, default=float))
    print(f"\nFull report: {out}")
    if a.save:
        note = (f"Validated on a held-out test split of {m_test['n']} images "
                f"(accuracy on decided {pc(m_test['accuracy_decided'])}, FPR {pc(m_test['false_positive_rate'])}, "
                f"FNR {pc(m_test['false_negative_rate'])}). Holds only for images like the dataset.")
        small = m_test["n"] < 100
        C.save({"weights": weights, "bias": float(b)}, detector.__file__.replace("detector.py", "calibration.json"),
               {"platt": {"a": pa, "b": pb}, "low": low, "high": high, "validated": True, "note": note + (" Small test set: treat as rough." if small else ""),
                "validation": {"n_train": len(idx["train"]), "n_val": len(idx["val"]), "n_test": m_test["n"], "seed": a.seed, "alpha": a.alpha,
                               "test_accuracy_decided": m_test["accuracy_decided"], "test_fpr": m_test["false_positive_rate"],
                               "test_fnr": m_test["false_negative_rate"], "test_coverage": m_test["coverage"], "created": report["created"]}})
        print("Saved backend/calibration.json. Restart the backend to use it.")
    else:
        print("Report only: nothing was changed. Add --save to apply the calibration and thresholds.")


if __name__ == "__main__":
    main()
