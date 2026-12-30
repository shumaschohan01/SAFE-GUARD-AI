from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
import cv2
import numpy as np
import io
import os
import sqlite3
from datetime import datetime
from PIL import Image

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = YOLO("PEP-DETECTION.pt")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FACES_DB = os.path.join(BASE_DIR, "worker_faces")
DB_PATH = os.path.join(BASE_DIR, "safety_violations.db")
os.makedirs(FACES_DB, exist_ok=True)

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute('''CREATE TABLE IF NOT EXISTS violations
                    (id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT, type TEXT, status TEXT,
                    equipment TEXT, worker_name TEXT,
                    worker_id TEXT, confidence REAL)''')
    conn.commit()
    conn.close()

init_db()

def identify_worker(face_img_rgb):
    try:
        from deepface import DeepFace
        if not os.path.exists(FACES_DB) or not os.listdir(FACES_DB):
            return "Unknown_N/A"
        results = DeepFace.find(
            img_path=face_img_rgb,
            db_path=FACES_DB,
            model_name='ArcFace',
            distance_metric='cosine',
            detector_backend='opencv',
            enforce_detection=False,
            silent=True
        )
        if len(results) > 0 and not results[0].empty:
            best_match = results[0].iloc[0]
            if best_match['distance'] < 0.55:
                return os.path.basename(best_match['identity']).split('.')[0]
    except Exception as e:
        print(f"DeepFace Error: {e}")
    return "Unknown_N/A"

def save_violation(v_type, v_conf, worker_info):
    try:
        name, wid = worker_info.split("_", 1) if "_" in worker_info else (worker_info, "N/A")
        clean_eq = v_type.lower().replace("no", "").replace("-", "").strip().capitalize()
        conn = sqlite3.connect(DB_PATH)
        conn.execute('''
            INSERT INTO violations
            (timestamp, type, status, equipment, worker_name, worker_id, confidence)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), v_type, "⚠️ Unsafe", clean_eq, name, wid, float(v_conf)))
        conn.commit()
        conn.close()
    except Exception as e:
        print("DB Save Error:", e)

@app.get("/")
@app.get("/health")
def health_check():
    return {"status": "running"}

@app.post("/register_worker/")
async def register_worker(name: str = Form(...), worker_id: str = Form(...), file: UploadFile = File(...)):
    contents = await file.read()
    img = Image.open(io.BytesIO(contents)).convert("RGB")
    clean_name = name.strip().replace(" ", "_")
    save_path = os.path.join(FACES_DB, f"{clean_name}_{worker_id.strip()}.jpg")
    img.save(save_path)
    # Remove old DeepFace cache
    for f in os.listdir(FACES_DB):
        if f.endswith(".pkl"):
            os.remove(os.path.join(FACES_DB, f))
    return {"status": "saved", "file": os.path.basename(save_path)}

@app.get("/violations/")
def get_violations():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM violations ORDER BY id DESC").fetchall()
    conn.close()
    return {"violations": [dict(r) for r in rows]}

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    img = Image.open(io.BytesIO(contents)).convert("RGB")
    img_np = np.array(img)
    results = model(img_np, verbose=False, conf=0.35)
    detections = []

    for r in results:
        for box in r.boxes:
            cls_name = model.names[int(box.cls)]
            conf = float(box.conf)
            x1, y1, x2, y2 = map(int, box.xyxy.tolist()[0])
            is_unsafe = any(w in cls_name.lower() for w in ["no", "missing", "unsafe"])

            worker_info = "Unknown_N/A"
            if is_unsafe:
                h, w, _ = img_np.shape
                y1_pad, y2_pad = max(0, y1 - 20), min(h, y2 + 20)
                x1_pad, x2_pad = max(0, x1 - 20), min(w, x2 + 20)
                face_crop = img_np[y1_pad:y2_pad, x1_pad:x2_pad]
                if face_crop.size > 0:
                    worker_info = identify_worker(face_crop)
                save_violation(cls_name, conf, worker_info)

            detections.append({
                "class": cls_name,
                "conf": conf,
                "bbox": [x1, y1, x2, y2],
                "worker": worker_info.split("_")[0]
            })

    return {"detections": detections}
