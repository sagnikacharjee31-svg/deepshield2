import csv, io, json, os, sqlite3, tempfile, time, uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape
from typing import Optional
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from PIL import Image, ImageOps
from . import calibrate, detector, verdict

ROOT = Path(__file__).resolve().parent.parent
DB = os.getenv("DEEPSHIELD_DB", str(ROOT / "deepshield.db"))
TYPES = {"image": {".jpg", ".jpeg", ".png", ".webp"}, "video": {".mp4", ".mov", ".avi"}}
LIMIT = {"image": 15 * 2**20, "video": 200 * 2**20}
FILES = Path(DB).resolve().parent / "saved_files"
FILES.mkdir(exist_ok=True)
Image.MAX_IMAGE_PIXELS = 40_000_000
app = FastAPI(title="DeepShield")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])
# Allow the page to be served by VS Code Live Server (or any other local static server on any port).
app.add_middleware(CORSMiddleware, allow_origin_regex=r"^http://(127\.0\.0\.1|localhost)(:\d+)?$",
                   allow_methods=["GET", "POST", "DELETE"], allow_headers=["X-DeepShield"],
                   expose_headers=["Content-Disposition"])

def query(sql, args=()):
    with closing(sqlite3.connect(DB)) as con, con:
        return con.execute(sql, args).fetchall()

query("CREATE TABLE IF NOT EXISTS analyses(id TEXT PRIMARY KEY, created TEXT, data TEXT)")
query("CREATE TABLE IF NOT EXISTS labels(id TEXT PRIMARY KEY, label TEXT)")      # what the user says is the truth
query("CREATE TABLE IF NOT EXISTS scores(id TEXT PRIMARY KEY, data TEXT)")       # cached per-model scores

def guard(value):
    # A custom header blocks other websites from silently posting to this local app.
    if value != "1":
        raise HTTPException(403, "Missing app header")

def get(aid):
    rows = query("SELECT data FROM analyses WHERE id=?", (aid,))
    if not rows:
        raise HTTPException(404, "Analysis not found")
    return json.loads(rows[0][0])

@app.get("/")
def index():
    return FileResponse(ROOT / "index.html")      # single UI: same file Live Server shows

@app.get("/api/health")
def health():
    return {"model": detector.MODEL_ID, "loaded": detector.loaded(), "calibration": detector.calibration_status(),
            "label_maps": detector.label_info(), "configured_models": [i for i, _ in detector.SPECS]}

@app.post("/api/analyze/{kind}")
def analyze(kind: str, file: UploadFile = File(...), frames: int = Form(16),
            low: Optional[float] = Form(None), high: Optional[float] = Form(None),
            x_deepshield: str = Header("")):
    guard(x_deepshield)
    if kind not in TYPES:
        raise HTTPException(404, "Unknown analysis type")
    name = Path(file.filename or "").name[:150]
    ext = Path(name).suffix.lower()
    if ext not in TYPES[kind]:
        raise HTTPException(415, "Allowed: " + ", ".join(sorted(TYPES[kind])))
    cal = detector._calibration()                      # thresholds picked on validation data win over the defaults
    low = low if low is not None else cal.get("low", 0.35)
    high = high if high is not None else cal.get("high", 0.65)
    if not (0 < low < high < 1 and 4 <= frames <= 48):
        raise HTTPException(422, "Invalid settings")
    raw = file.file.read(LIMIT[kind] + 1)
    if len(raw) > LIMIT[kind]:
        raise HTTPException(413, f"File exceeds {LIMIT[kind] // 2**20} MB")
    t0, note = time.time(), None
    try:
        if kind == "image":
            img = Image.open(io.BytesIO(raw))
            if img.format not in {"JPEG", "PNG", "WEBP"}:
                raise ValueError("File content is not JPG, PNG or WEBP")
            result = detector.analyze_image(ImageOps.exif_transpose(img).convert("RGB"))
        else:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / f"upload{ext}"
                path.write_bytes(raw)
                result = detector.analyze_video(str(path), frames)
    except (ValueError, Image.UnidentifiedImageError, Image.DecompressionBombError) as e:
        raise HTTPException(400, f"Could not analyse file: {e}")
    except (OSError, RuntimeError) as e:
        raise HTTPException(503, f"Model or processing error: {e}")
    p = result["fake_probability"]
    if kind == "video":
        v, stats, note = verdict.decide_video([f["fake_probability"] for f in result["frames"]],
                                              [f["time"] for f in result["frames"]], low, high)
        result["video_stats"] = stats
    else:
        v = verdict.decide(p, low, high)
    record = {**result, "id": uuid.uuid4().hex, "kind": kind, "name": name, "size": len(raw),
              "verdict": v, "note": note,
              "real_probability": 1 - p,
              # how lopsided the score is. This is NOT the accuracy of the detector.
              "confidence": max(p, 1 - p), "model": detector.MODEL_ID,
              "models_used": len(result.get("models") or []), "models_configured": len(detector.SPECS),
              "calibration": detector.calibration_status(), "elapsed_s": round(time.time() - t0, 2),
              "low": low, "high": high, "created": datetime.now(timezone.utc).isoformat()}
    (FILES / (record["id"] + ext)).write_bytes(raw)
    query("INSERT INTO analyses VALUES(?,?,?)", (record["id"], record["created"], json.dumps(record)))
    return record

@app.get("/api/analyses")
def history():
    rows = query("SELECT data FROM analyses ORDER BY created DESC")
    skip = {"preview", "heatmap", "frames", "models"}
    return [{k: v for k, v in json.loads(r[0]).items() if k not in skip} for r in rows]

@app.get("/api/analyses/{aid}/file")
def original(aid: str):
    r = get(aid)
    path = FILES / (r["id"] + Path(r["name"]).suffix.lower())
    if not path.is_file():
        raise HTTPException(404, "Original file was not saved for this older record")
    return FileResponse(path, filename=r["name"])

@app.get("/api/export.csv")
def export():
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["created_utc", "file", "type", "result", "fake_score", "model"])
    for (data,) in query("SELECT data FROM analyses ORDER BY created DESC"):
        r = json.loads(data)
        name = "'" + r["name"] if r["name"][:1] in "=+-@" else r["name"]
        w.writerow([r["created"], name, r["kind"], r["verdict"], round(r["fake_probability"], 4), r["model"]])
    return Response(out.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="deepshield-history.csv"'})

@app.get("/api/analyses/{aid}")
def one(aid: str):
    rec = get(aid)
    rows = query("SELECT label FROM labels WHERE id=?", (aid,))
    return {**rec, "label": rows[0][0] if rows else None}

@app.post("/api/analyses/{aid}/label")
def set_label(aid: str, label: str, x_deepshield: str = Header("")):
    guard(x_deepshield)
    get(aid)
    if label not in ("real", "fake"):
        raise HTTPException(422, "label must be real or fake")
    query("INSERT OR REPLACE INTO labels VALUES(?,?)", (aid, label))
    return {"id": aid, "label": label}

@app.get("/api/train/status")
def train_status():
    c = dict(query("SELECT label, COUNT(*) FROM labels GROUP BY label"))
    return {"real": c.get("real", 0), "fake": c.get("fake", 0), "trained": os.path.isfile(detector.CALIB_PATH)}

@app.post("/api/train")
def train(x_deepshield: str = Header("")):
    """Re-score every image you labelled with ALL models, then learn how much to trust each one."""
    guard(x_deepshield)
    names = [i for i, _ in detector.SPECS]
    S, y = [], []
    for aid, label in query("SELECT id, label FROM labels"):
        try:
            r = get(aid)
        except HTTPException:
            continue
        path = FILES / (aid + Path(r["name"]).suffix.lower())
        if r["kind"] != "image" or not path.is_file():
            continue
        cached = query("SELECT data FROM scores WHERE id=?", (aid,))
        sc = json.loads(cached[0][0]) if cached else {}
        if not all(n in sc for n in names):
            try:
                img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
                sc = {d["model"]: d["score"] for d in detector._ensemble(img)[1]}
            except (OSError, RuntimeError, ValueError) as e:
                raise HTTPException(503, f"Model or processing error: {e}")
            query("INSERT OR REPLACE INTO scores VALUES(?,?)", (aid, json.dumps(sc)))
        if all(n in sc for n in names):
            S.append([sc[n] for n in names]); y.append(1 if label == "fake" else 0)
    if len(y) < 10 or min(sum(y), len(y) - sum(y)) < 5:
        raise HTTPException(422, f"Need at least 5 images marked real and 5 marked fake (have {len(y) - sum(y)} real, {sum(y)} fake).")
    summary = calibrate.fit(S, y, names)
    calibrate.save(summary, detector.CALIB_PATH, {"validated": False, "note": "Trained on images you labelled in the app. Not independently validated: run tools/benchmark.py for that.",
                   "validation": {"method": "leave-one-out", "n_real": summary["n_real"], "n_fake": summary["n_fake"],
                                  "loo_real_ok": summary["loo_real_ok"], "loo_fake_ok": summary["loo_fake_ok"]}})
    detector._calib = None
    return summary

@app.delete("/api/analyses/{aid}")
def delete(aid: str, x_deepshield: str = Header("")):
    guard(x_deepshield)
    get(aid)
    for saved in FILES.glob(get(aid)["id"] + ".*"):
        saved.unlink()
    query("DELETE FROM analyses WHERE id=?", (aid,))
    query("DELETE FROM labels WHERE id=?", (aid,))
    query("DELETE FROM scores WHERE id=?", (aid,))
    return {"deleted": aid}

@app.get("/api/analyses/{aid}/pdf")
def pdf(aid: str):
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table
    r = get(aid)
    s = getSampleStyleSheet()
    rows = [["File", Paragraph(escape(r["name"]), s["Normal"])], ["Type", r["kind"]],
            ["Size", f"{r['size']/1024:.1f} KB"], ["Analysed (UTC)", r["created"][:19]],
            ["Result", r["verdict"]], ["Fake probability", f"{r['fake_probability']:.1%}"], ["Real probability", f"{1 - r['fake_probability']:.1%}"],
            ["Thresholds", f"REAL <= {r['low']:.0%}, FAKE >= {r['high']:.0%}"],
            ["Model", Paragraph(escape(r["model"]), s["Normal"])]]
    cs = (r.get("calibration") or {}).get("status", "default")
    rows.append(["Calibration", {"validated": "Validated on held-out data", "trained": "Trained, not independently validated"}.get(cs, "Default - not validated")])
    if r.get("note"):
        rows.append(["Note", Paragraph(escape(r["note"]), s["Normal"])])
    for d in r.get("models") or []:
        rows.append([Paragraph(escape(d["model"].split("/")[-1]), s["Normal"]), f"{d['score']:.1%} fake ({d['kind']})"])
    story = [Paragraph("DeepShield analysis report", s["Title"]), Table(rows, colWidths=[130, 320]), Spacer(1, 16)]
    if r.get("frames"):
        story.append(Table([["Time (s)", "Fake score"]] +
            [[f["time"], f"{f['fake_probability']:.1%}"] for f in r["frames"]],
            repeatRows=1))
    story.append(Paragraph("Detection is probabilistic. False positives and false negatives occur. "
                           "Scores are not calibrated probabilities and are not proof.", s["Italic"]))
    buf = io.BytesIO()
    SimpleDocTemplate(buf).build(story)
    return Response(buf.getvalue(), media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="deepshield-{r["id"][:8]}.pdf"'})
