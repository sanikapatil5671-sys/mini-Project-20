"""
Number Plate Detection - Single File Project
Use: Python, OpenCV, NumPy, Pandas, Matplotlib, Flask, SQLite, Tkinter, HTML, CSS, JavaScript.

VS Code Run:
python -m venv venv
venv\\Scripts\\activate
pip install -r requirements.txt
python app.py
Open: http://127.0.0.1:5000
"""

from __future__ import annotations
import io, json, os, sqlite3, sys, time, uuid, webbrowser
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, redirect, render_template_string, request, send_file, send_from_directory, url_for

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox
except Exception:
    tk = filedialog = messagebox = None

APP_TITLE = "Number Plate Detection System"
BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
UPLOADS = DATA / "uploads"
RESULTS = DATA / "results"
CROPS = DATA / "plates"
REPORTS = DATA / "reports"
DB = DATA / "number_plate_history.sqlite3"
ALLOWED = {"jpg", "jpeg", "png", "bmp", "webp"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024


@dataclass
class Plate:
    x: int
    y: int
    w: int
    h: int
    confidence: float
    method: str

    def dict(self) -> Dict[str, object]:
        return {
            "x": self.x, "y": self.y, "w": self.w, "h": self.h,
            "confidence": round(self.confidence, 2), "method": self.method
        }


def make_dirs() -> None:
    for p in [DATA, UPLOADS, RESULTS, CROPS, REPORTS]:
        p.mkdir(parents=True, exist_ok=True)


def db_conn() -> sqlite3.Connection:
    make_dirs()
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    return con


def init_db() -> None:
    con = db_conn()
    con.execute("""
        CREATE TABLE IF NOT EXISTS detections(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            original_file TEXT NOT NULL,
            result_file TEXT NOT NULL,
            plate_count INTEGER NOT NULL,
            methods TEXT NOT NULL,
            average_confidence REAL NOT NULL,
            boxes_json TEXT NOT NULL
        )
    """)
    con.commit()
    con.close()


def allowed_file(name: str) -> bool:
    return "." in name and name.rsplit(".", 1)[1].lower() in ALLOWED


def unique_name(name: str) -> str:
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else "jpg"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{stamp}_{uuid.uuid4().hex[:8]}.{ext}"


def read_img(path: Path) -> np.ndarray:
    arr = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Image not readable. Upload clear JPG/PNG vehicle image.")
    h, w = img.shape[:2]
    if w > 1200:
        scale = 1200 / w
        img = cv2.resize(img, (1200, int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def gray_img(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)
    return cv2.equalizeHist(gray)


def plate_cascade():
    names = ["haarcascade_russian_plate_number.xml", "haarcascade_licence_plate_rus_16stages.xml"]
    for n in names:
        p = Path(cv2.data.haarcascades) / n
        if p.exists():
            c = cv2.CascadeClassifier(str(p))
            if not c.empty():
                return c
    return None


def haar_detect(img: np.ndarray, gray: np.ndarray) -> List[Plate]:
    c = plate_cascade()
    if c is None:
        return []
    found = c.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=4, minSize=(70, 22), maxSize=(700, 220))
    plates = []
    for x, y, w, h in found:
        aspect = w / float(h)
        if 1.7 <= aspect <= 6.8 and w * h > 1200:
            conf = min(96.0, 62.0 + min(w * h / 900.0, 34.0))
            plates.append(Plate(int(x), int(y), int(w), int(h), conf, "Haar Cascade"))
    return plates


def contour_detect(img: np.ndarray, gray: np.ndarray) -> List[Plate]:
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    sobel = cv2.Sobel(blur, cv2.CV_8U, 1, 0, ksize=3)
    _, th = cv2.threshold(sobel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (19, 5))
    morph = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=2)
    morph = cv2.erode(morph, None, iterations=1)
    morph = cv2.dilate(morph, None, iterations=2)
    contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    plates, image_area = [], img.shape[0] * img.shape[1]

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        aspect = w / float(h) if h else 0
        if area < max(1200, image_area * 0.001): continue
        if not (2.0 <= aspect <= 6.5): continue
        if w < 70 or h < 18: continue
        if y < img.shape[0] * 0.10: continue

        roi = gray[y:y + h, x:x + w]
        edges = cv2.Canny(roi, 80, 160)
        density = np.count_nonzero(edges) / float(edges.size)
        contrast = float(np.std(roi))
        conf = 35 + min(density * 140, 35) + min(contrast / 3, 25)
        plates.append(Plate(int(x), int(y), int(w), int(h), max(40, min(conf, 92)), "Contour Detection"))
    return plates


def nms(boxes: List[Plate], limit: float = 0.35) -> List[Plate]:
    if not boxes:
        return []
    rects = np.array([[b.x, b.y, b.x + b.w, b.y + b.h, b.confidence] for b in boxes], dtype=float)
    x1, y1, x2, y2, score = rects[:, 0], rects[:, 1], rects[:, 2], rects[:, 3], rects[:, 4]
    area = (x2 - x1 + 1) * (y2 - y1 + 1)
    order, keep = score.argsort()[::-1], []
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx1, yy1 = np.maximum(x1[i], x1[order[1:]]), np.maximum(y1[i], y1[order[1:]])
        xx2, yy2 = np.minimum(x2[i], x2[order[1:]]), np.minimum(y2[i], y2[order[1:]])
        ww, hh = np.maximum(0, xx2 - xx1 + 1), np.maximum(0, yy2 - yy1 + 1)
        overlap = (ww * hh) / area[order[1:]]
        order = order[np.where(overlap <= limit)[0] + 1]
    ans = [boxes[i] for i in keep]
    return sorted(ans, key=lambda b: b.confidence, reverse=True)[:8]


def draw(img: np.ndarray, boxes: List[Plate]) -> np.ndarray:
    out = img.copy()
    for i, b in enumerate(boxes, 1):
        cv2.rectangle(out, (b.x, b.y), (b.x + b.w, b.y + b.h), (0, 255, 80), 3)
        text = f"Plate {i} | {b.confidence:.0f}%"
        ty = max(22, b.y - 8)
        cv2.rectangle(out, (b.x, ty - 22), (b.x + 180, ty + 5), (0, 0, 0), -1)
        cv2.putText(out, text, (b.x + 6, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 80), 2)
    return out


def save_crops(img: np.ndarray, boxes: List[Plate], stem: str) -> List[str]:
    files = []
    for i, b in enumerate(boxes, 1):
        px, py = int(b.w * 0.08), int(b.h * 0.18)
        x1, y1 = max(0, b.x - px), max(0, b.y - py)
        x2, y2 = min(img.shape[1], b.x + b.w + px), min(img.shape[0], b.y + b.h + py)
        crop = img[y1:y2, x1:x2]
        if crop.size:
            name = f"{stem}_plate_{i}.jpg"
            cv2.imwrite(str(CROPS / name), crop)
            files.append(name)
    return files


def save_record(rec: Dict[str, object]) -> None:
    con = db_conn()
    con.execute("""
        INSERT INTO detections(created_at,original_file,result_file,plate_count,methods,average_confidence,boxes_json)
        VALUES(?,?,?,?,?,?,?)
    """, (
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        rec["original_file"], rec["result_file"], rec["plate_count"],
        rec["methods"], rec["average_confidence"], json.dumps(rec["boxes"])
    ))
    con.commit()
    con.close()


def process(path: Path) -> Dict[str, object]:
    img = read_img(path)
    gray = gray_img(img)
    boxes = nms(haar_detect(img, gray) + contour_detect(img, gray))
    result_name = f"result_{path.stem}.jpg"
    cv2.imwrite(str(RESULTS / result_name), draw(img, boxes))
    crops = save_crops(img, boxes, path.stem)
    avg = float(np.mean([b.confidence for b in boxes])) if boxes else 0.0
    methods = sorted({b.method for b in boxes}) if boxes else ["No plate found"]
    rec = {
        "original_file": path.name,
        "result_file": result_name,
        "plate_count": len(boxes),
        "methods": ", ".join(methods),
        "average_confidence": round(avg, 2),
        "boxes": [b.dict() for b in boxes],
        "crop_files": crops,
    }
    save_record(rec)
    return rec


def history_df(limit: int = 100) -> pd.DataFrame:
    init_db()
    con = db_conn()
    df = pd.read_sql_query(
        "SELECT id,created_at,original_file,result_file,plate_count,methods,average_confidence "
        "FROM detections ORDER BY id DESC LIMIT ?", con, params=(limit,)
    )
    con.close()
    return df


def stats() -> Dict[str, object]:
    df = history_df(500)
    if df.empty:
        return {"images": 0, "plates": 0, "avg": 0, "method": "NA"}
    methods = df["methods"].astype(str).str.split(", ").explode()
    method = methods.value_counts().index[0] if not methods.empty else "NA"
    return {
        "images": int(len(df)),
        "plates": int(df["plate_count"].sum()),
        "avg": round(float(df["average_confidence"].mean()), 2),
        "method": method,
    }


def make_chart() -> Path:
    """
    Safe chart creator.
    First tries Matplotlib. If Matplotlib is broken/not installed, it creates chart using OpenCV.
    This fixes: ImportError cannot import name 'ft2font' from matplotlib.
    """
    df = history_df(100)
    p = REPORTS / "chart.png"

    # Try Matplotlib only when it is working.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.figure(figsize=(8, 4.3))
        if df.empty:
            plt.text(0.5, 0.5, "No detection history yet", ha="center", va="center", fontsize=14)
            plt.axis("off")
        else:
            d = df.sort_values("id").tail(10)
            plt.bar([str(x) for x in d["id"]], d["plate_count"])
            plt.title("Number Plates Detected - Last 10 Images")
            plt.xlabel("Detection ID")
            plt.ylabel("Plate Count")
            plt.grid(axis="y", alpha=0.25)
            plt.tight_layout()
        plt.savefig(p, dpi=140, bbox_inches="tight")
        plt.close()
        return p
    except Exception as e:
        print("Matplotlib not available, using OpenCV chart fallback:", e)

    # OpenCV fallback chart, no Matplotlib required.
    canvas = np.ones((520, 900, 3), dtype=np.uint8) * 255
    cv2.putText(canvas, "Number Plates Detected - Last 10 Images", (35, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2, cv2.LINE_AA)

    if df.empty:
        cv2.putText(canvas, "No detection history yet", (300, 260),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (80, 80, 80), 2, cv2.LINE_AA)
        cv2.imwrite(str(p), canvas)
        return p

    d = df.sort_values("id").tail(10)
    values = [int(v) for v in d["plate_count"].tolist()]
    labels = [str(v) for v in d["id"].tolist()]
    max_val = max(max(values), 1)

    left, bottom, top, right = 70, 450, 90, 860
    cv2.line(canvas, (left, top), (left, bottom), (40, 40, 40), 2)
    cv2.line(canvas, (left, bottom), (right, bottom), (40, 40, 40), 2)

    bar_area = right - left - 40
    gap = 14
    bar_w = max(18, int((bar_area - gap * (len(values) - 1)) / max(len(values), 1)))

    for i, val in enumerate(values):
        x1 = left + 25 + i * (bar_w + gap)
        x2 = x1 + bar_w
        bar_h = int((bottom - top - 35) * val / max_val)
        y1 = bottom - bar_h

        cv2.rectangle(canvas, (x1, y1), (x2, bottom), (34, 197, 94), -1)
        cv2.rectangle(canvas, (x1, y1), (x2, bottom), (25, 120, 60), 2)
        cv2.putText(canvas, str(val), (x1 + 4, max(78, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)
        cv2.putText(canvas, labels[i], (x1 + 2, bottom + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (60, 60, 60), 1, cv2.LINE_AA)

    cv2.putText(canvas, "Detection ID", (390, 500),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (60, 60, 60), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Plate Count", (8, 270),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (60, 60, 60), 1, cv2.LINE_AA)
    cv2.imwrite(str(p), canvas)
    return p



PAGE = """
<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{{title}}</title>
<style>
:root{--bg:#020617;--card:#0f172acc;--text:#f8fafc;--muted:#94a3b8;--line:#94a3b844;--green:#22c55e;--blue:#38bdf8}
*{box-sizing:border-box}body{margin:0;font-family:Arial,Helvetica,sans-serif;color:var(--text);background:radial-gradient(circle at top left,#38bdf844,transparent 35%),linear-gradient(135deg,#020617,#111827)}
a{text-decoration:none;color:inherit}.nav,.wrap{width:min(1150px,calc(100% - 30px));margin:auto}.nav{margin-top:22px;padding:18px 22px;border:1px solid var(--line);border-radius:24px;background:var(--card);display:flex;justify-content:space-between;gap:12px;align-items:center;box-shadow:0 20px 70px #0008}
.logo{width:48px;height:48px;border-radius:16px;background:linear-gradient(135deg,var(--green),var(--blue));display:grid;place-items:center;color:#020617;font-weight:900}.brand{display:flex;gap:13px;align-items:center}.brand h1{margin:0;font-size:21px}.brand p{margin:3px 0 0;color:var(--muted);font-size:13px}.btn{border:0;border-radius:999px;background:var(--green);color:#020617;font-weight:800;padding:11px 15px;cursor:pointer}.btn2{background:#ffffff12;color:var(--text);border:1px solid var(--line)}
.hero{width:min(1150px,calc(100% - 30px));margin:24px auto;display:grid;grid-template-columns:1.1fr .9fr;gap:20px}.card{border:1px solid var(--line);border-radius:28px;background:var(--card);box-shadow:0 20px 70px #0008;overflow:hidden}.left,.right,.box{padding:26px}
.tag{display:inline-block;border:1px solid #22c55e55;border-radius:999px;background:#22c55e22;color:#bbf7d0;padding:9px 13px;font-weight:800;font-size:13px}.title{font-size:clamp(34px,5vw,60px);line-height:.95;letter-spacing:-.06em;margin:20px 0 14px}.sub{color:#cbd5e1;line-height:1.65;font-size:16px}
.features{display:grid;grid-template-columns:repeat(2,1fr);gap:12px;margin-top:22px}.f{border:1px solid var(--line);background:#ffffff0d;border-radius:18px;padding:14px}.f span{color:var(--muted);font-size:13px}
.upload{border:2px dashed #38bdf877;border-radius:22px;background:#38bdf814;text-align:center;padding:26px}.upload.drag{border-color:var(--green);background:#22c55e1f}.icon{font-size:42px}input[type=file]{display:none}.preview{display:none;width:100%;max-height:210px;object-fit:contain;border-radius:16px;margin-top:15px;border:1px solid var(--line)}
.stats{width:min(1150px,calc(100% - 30px));margin:0 auto 24px;display:grid;grid-template-columns:repeat(4,1fr);gap:12px}.stat{border:1px solid var(--line);border-radius:20px;background:#ffffff0d;padding:18px}.stat span{color:var(--muted);font-size:13px}.stat b{display:block;font-size:25px;margin-top:5px}
.result{width:min(1150px,calc(100% - 30px));margin:24px auto;display:grid;gap:18px}.grid{display:grid;grid-template-columns:1.1fr .9fr;gap:20px}.img{width:100%;max-height:620px;object-fit:contain;border-radius:20px;background:#0005;border:1px solid var(--line)}
.item{border:1px solid var(--line);background:#ffffff0d;border-radius:16px;padding:13px;margin:10px 0;color:#cbd5e1}.crop{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}.crop img{width:100%;height:95px;object-fit:contain;border-radius:13px;background:#0005;border:1px solid var(--line)}
.chart{width:100%;border-radius:20px;background:#fff;border:1px solid var(--line)}.load{display:none;margin-top:14px;color:#bbf7d0;font-weight:800}.small{color:var(--muted);font-size:13px;line-height:1.5}
table{width:100%;border-collapse:collapse}th,td{padding:12px;border-bottom:1px solid var(--line);text-align:left;font-size:14px}th{background:#ffffff12}
@media(max-width:900px){.hero,.grid{grid-template-columns:1fr}.stats{grid-template-columns:repeat(2,1fr)}.nav{align-items:flex-start;flex-direction:column}}@media(max-width:560px){.features,.stats{grid-template-columns:1fr}.left,.right,.box{padding:18px}.title{font-size:38px}}
</style></head>
<body>
<nav class="nav"><div class="brand"><div class="logo">NP</div><div><h1>{{title}}</h1><p>Python + OpenCV + Flask + SQLite + Pandas + Matplotlib</p></div></div>
<div><a class="btn btn2" href="/history">History</a> <a class="btn btn2" href="/export/csv">CSV</a></div></nav>
<section class="hero"><div class="card left"><span class="tag">🚘 Smart number plate detector</span><h2 class="title">Upload vehicle image and detect number plate.</h2>
<p class="sub">OpenCV detects number plate area. SQLite stores scan history. Pandas creates table/export. Matplotlib creates chart. Flask runs web app with HTML, CSS and JavaScript.</p>
<div class="features"><div class="f"><b>Computer Vision</b><br><span>Haar Cascade + contour fallback.</span></div><div class="f"><b>NumPy</b><br><span>Image processing and confidence score.</span></div><div class="f"><b>Database</b><br><span>SQLite stores every detection.</span></div><div class="f"><b>Reports</b><br><span>Pandas CSV + Matplotlib chart.</span></div></div></div>
<div class="card right"><form id="form" action="/detect" method="post" enctype="multipart/form-data"><div id="drop" class="upload"><div class="icon">📷</div><h2>Choose vehicle image</h2>
<p class="small">Use clear JPG/PNG/BMP/WEBP image where plate is visible.</p><label class="btn" for="file">Select Image</label><input id="file" name="image" type="file" accept="image/*" required><br><br>
<button class="btn" type="submit">Detect Number Plate</button><div id="load" class="load">Processing image...</div><img id="preview" class="preview"></div></form></div></section>
<section class="stats"><div class="stat"><span>Total Images</span><b>{{s.images}}</b></div><div class="stat"><span>Total Plates</span><b>{{s.plates}}</b></div><div class="stat"><span>Avg Confidence</span><b>{{s.avg}}%</b></div><div class="stat"><span>Best Method</span><b style="font-size:17px">{{s.method}}</b></div></section>
{% if result %}<section class="result"><div class="card box"><div class="grid"><img class="img" src="/results/{{result.result_file}}"><div><h2>Detection Result</h2><p class="small">Plate Count: <b>{{result.plate_count}}</b><br>Method: <b>{{result.methods}}</b><br>Average Confidence: <b>{{result.average_confidence}}%</b></p>
{% if result.boxes %}{% for b in result.boxes %}<div class="item"><b>Plate {{loop.index}}</b><br>x={{b.x}}, y={{b.y}}, w={{b.w}}, h={{b.h}}<br>Confidence {{b.confidence}}% | {{b.method}}</div>{% endfor %}{% else %}<div class="item"><b>No plate found</b><br>Try clearer vehicle photo.</div>{% endif %}
{% if result.crop_files %}<h3>Plate Crops</h3><div class="crop">{% for c in result.crop_files %}<img src="/plates/{{c}}">{% endfor %}</div>{% endif %}</div></div></div></section>{% endif %}
<section class="result"><div class="card box"><h2>Detection Report Chart</h2><p class="small">Generated by Matplotlib from SQLite history.</p><img class="chart" src="/chart.png?v={{v}}"></div></section>
<script>
const file=document.getElementById("file"),preview=document.getElementById("preview"),drop=document.getElementById("drop"),form=document.getElementById("form"),load=document.getElementById("load");
function show(f){if(!f)return;const r=new FileReader();r.onload=e=>{preview.src=e.target.result;preview.style.display="block"};r.readAsDataURL(f)}
file.onchange=()=>show(file.files[0]);["dragenter","dragover"].forEach(e=>drop.addEventListener(e,x=>{x.preventDefault();drop.classList.add("drag")}));["dragleave","drop"].forEach(e=>drop.addEventListener(e,x=>{x.preventDefault();drop.classList.remove("drag")}));
drop.addEventListener("drop",e=>{if(e.dataTransfer.files.length){file.files=e.dataTransfer.files;show(file.files[0])}});form.onsubmit=()=>load.style.display="block";
</script></body></html>
"""

HISTORY = """
<!doctype html><html><head><title>History</title><style>
body{margin:0;background:#0f172a;color:#f8fafc;font-family:Arial}.wrap{width:min(1100px,calc(100% - 30px));margin:30px auto}.card{background:#ffffff12;border:1px solid #94a3b844;border-radius:22px;padding:20px;overflow:auto}a{color:#86efac;font-weight:800;text-decoration:none}table{width:100%;border-collapse:collapse}th,td{padding:11px;border-bottom:1px solid #94a3b844;text-align:left;font-size:14px}th{background:#ffffff12}
</style></head><body><div class="wrap"><a href="/">← Back</a><h1>Detection History</h1><p>Created using Pandas from SQLite database.</p><p><a href="/export/csv">Download CSV</a> | <a href="/chart.png">Open Chart</a></p><div class="card">{{table|safe}}</div></div></body></html>
"""


@app.route("/")
def index():
    init_db()
    make_chart()
    return render_template_string(PAGE, title=APP_TITLE, s=stats(), result=None, v=int(time.time()))


@app.route("/detect", methods=["POST"])
def detect():
    init_db()
    f = request.files.get("image")
    if not f or f.filename == "":
        return redirect(url_for("index"))
    if not allowed_file(f.filename):
        return "Invalid file type. Upload JPG, JPEG, PNG, BMP or WEBP.", 400
    name = unique_name(f.filename)
    path = UPLOADS / name
    f.save(path)
    try:
        result = process(path)
    except Exception as e:
        return f"Processing error: {e}", 500
    make_chart()
    return render_template_string(PAGE, title=APP_TITLE, s=stats(), result=result, v=int(time.time()))


@app.route("/history")
def history():
    df = history_df(300)
    table = "<p>No records yet.</p>" if df.empty else df.to_html(index=False, escape=True)
    return render_template_string(HISTORY, table=table)


@app.route("/api/history")
def api_history():
    df = history_df(100)
    return jsonify({"count": len(df), "records": df.to_dict(orient="records"), "stats": stats()})


@app.route("/export/csv")
def export_csv():
    df = history_df(1000)
    out = io.StringIO()
    df.to_csv(out, index=False)
    return Response(out.getvalue(), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=number_plate_history.csv"})


@app.route("/chart.png")
def chart_png():
    return send_file(make_chart(), mimetype="image/png")


@app.route("/results/<path:name>")
def result_file(name):
    return send_from_directory(RESULTS, name)


@app.route("/plates/<path:name>")
def plate_file(name):
    return send_from_directory(CROPS, name)


@app.route("/uploads/<path:name>")
def upload_file(name):
    return send_from_directory(UPLOADS, name)


def desktop_mode() -> None:
    if tk is None:
        print("Tkinter not available.")
        return
    make_dirs()
    init_db()
    root = tk.Tk()
    root.withdraw()
    img = filedialog.askopenfilename(title="Choose vehicle image", filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp")])
    if not img:
        return
    src = Path(img)
    if not allowed_file(src.name):
        messagebox.showerror("Error", "Invalid image file.")
        return
    dst = UPLOADS / unique_name(src.name)
    dst.write_bytes(src.read_bytes())
    try:
        rec = process(dst)
        result_path = RESULTS / rec["result_file"]
        messagebox.showinfo("Done", f"Plate count: {rec['plate_count']}\nConfidence: {rec['average_confidence']}%\nSaved: {result_path}")
        webbrowser.open(result_path.as_uri())
    except Exception as e:
        messagebox.showerror("Error", str(e))


def main() -> None:
    make_dirs()
    init_db()
    if "--desktop" in sys.argv:
        desktop_mode()
        return
    print("\nNumber Plate Detection running...")
    print("Open: http://127.0.0.1:5000")
    print("Desktop picker: python app.py --desktop\n")
    app.run(host="127.0.0.1", port=5000, debug=True)


if __name__ == "__main__":
    main()
