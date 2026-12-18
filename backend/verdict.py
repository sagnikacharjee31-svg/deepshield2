"""Turn scores into a verdict. Shared by the API and tools/benchmark.py so both always agree."""
import numpy as np

MIN_RUN = 3   # consecutive frames needed before a stretch of a video can change the verdict


def decide(p, low, high):
    return "FAKE" if p >= high else "REAL" if p <= low else "INCONCLUSIVE"


def video_stats(scores, times, high):
    """Frame-level summary. `scores` = per-frame fake probability, in time order."""
    s = np.asarray(scores, float)
    flagged = s >= high
    best, run, start, best_span = 0, 0, 0, None
    for i, f in enumerate(flagged):
        if f:
            if run == 0:
                start = i
            run += 1
            if run > best:
                best, best_span = run, (times[start], times[i])
        else:
            run = 0
    return {"frames": int(len(s)), "median": float(np.median(s)), "mean": float(s.mean()), "max": float(s.max()),
            "std": float(s.std()), "flagged_fraction": float(flagged.mean()), "longest_run": int(best),
            "suspicious_span": list(best_span) if best >= MIN_RUN and best_span else None,
            # how much the score jumps between neighbouring frames: high = unstable, treat with care
            "jitter": float(np.abs(np.diff(s)).mean()) if len(s) > 1 else 0.0}


def decide_video(scores, times, low, high):
    """Video verdict from the MEDIAN frame score (one odd frame cannot decide it).
    Exception: if the median says REAL but MIN_RUN or more consecutive frames look fake, the video is
    INCONCLUSIVE, because a manipulation may cover only part of a clip."""
    st = video_stats(scores, times, high)
    v, note = decide(st["median"], low, high), None
    if v == "REAL" and st["longest_run"] >= MIN_RUN:
        v = "INCONCLUSIVE"
        a, b = st["suspicious_span"]
        note = f"Most frames look real, but a continuous stretch ({a}s to {b}s) looks manipulated."
    elif st["jitter"] > 0.3:
        note = "Frame scores jump around a lot, so this result is unstable."
    return v, st, note
