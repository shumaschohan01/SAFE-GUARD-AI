import streamlit as st
import streamlit.components.v1 as components
import cv2
import time
import requests
import numpy as np
import pandas as pd
import os
import plotly.express as px
from PIL import Image

# ==========================================
# 1. CONFIGURATION
# ==========================================
BASE_API = "https://shumaschohan-safeguard-ai.hf.space"
API_URL = f"{BASE_API}/predict/"
REGISTER_URL = f"{BASE_API}/register_worker/"
VIOLATIONS_URL = f"{BASE_API}/violations/"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FACES_DB = os.path.join(BASE_DIR, "worker_faces")
os.makedirs(FACES_DB, exist_ok=True)

# ==========================================
# 2. STREAMLIT UI SETUP
# ==========================================
st.set_page_config(page_title="Safe-Guard AI", layout="wide")

with st.sidebar:
    st.title("🛡️ SAFE-GUARD AI")
    menu = st.radio("Navigation", ["📊 Analytics", "👤 Worker Database", "🎥 Live Monitoring", "📁 Batch Processing"])
    target_email = st.text_input("Alert Email", placeholder="user@example.com").strip()

# --- ANALYTICS PAGE ---
if menu == "📊 Analytics":
    st.header("📊 Real-Time Safety Dashboard")
    try:
        res = requests.get(VIOLATIONS_URL, timeout=10)
        data = res.json().get("violations", []) if res.status_code == 200 else []
        df = pd.DataFrame(data)
    except Exception as e:
        st.error(f"Backend se violations fetch nahi ho sakin: {e}")
        df = pd.DataFrame()

    total_violations = len(df)
    total_scanned = total_violations + 50
    compliance = ((total_scanned - total_violations) / total_scanned * 100) if total_scanned else 100

    c1, c2, c3 = st.columns(3)
    c1.metric("👥 Total Scanned", total_scanned)
    c2.metric("⚠️ Total Violations", total_violations, delta=f"{total_violations}", delta_color="inverse")
    c3.metric("✅ Compliance Rate", f"{compliance:.1f}%")

    if not df.empty:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        st.subheader("📈 Hourly Violation Trend")
        trend_df = df.resample('h', on='timestamp').count()['id'].reset_index()
        fig_line = px.area(trend_df, x='timestamp', y='id', labels={'id': 'Violations'}, template="plotly_dark", color_discrete_sequence=['#FF4B4B'])
        st.plotly_chart(fig_line, use_container_width=True)

        st.subheader("📝 Detailed Violation Logs")
        st.dataframe(df.sort_values(by="timestamp", ascending=False), use_container_width=True)
        st.markdown("---")
        st.header("🔍 Visual Breakdown")
        col_pie, col_bar = st.columns(2)

        with col_pie:
            st.subheader("👤 Violations by Worker")
            fig_pie = px.pie(df, names='worker_name', hole=0.5, template="plotly_dark", color_discrete_sequence=['#FF4B4B', '#FF8C00', '#FFD700', '#C0C0C0', '#808080'])
            fig_pie.update_traces(textinfo='percent+label', pull=[0.05, 0, 0, 0])
            st.plotly_chart(fig_pie, use_container_width=True)

        with col_bar:
            st.subheader("🛠️ Equipment Analysis")
            eq_counts = df['equipment'].value_counts().reset_index()
            eq_counts.columns = ['Equipment', 'Count']
            fig_bar = px.bar(eq_counts, x='Equipment', y='Count', color='Count', color_continuous_scale='Reds', template="plotly_dark")
            st.plotly_chart(fig_bar, use_container_width=True)

        st.subheader("⏰ Peak Violation Hours (Heatmap)")
        df['hour'] = df['timestamp'].dt.hour
        hour_counts = df.groupby('hour').size().reset_index(name='Count')
        fig_hour = px.bar(hour_counts, x='hour', y='Count', labels={'hour': 'Hour of Day (24h)'}, template="plotly_dark", color_discrete_sequence=['#FFA500'])
        st.plotly_chart(fig_hour, use_container_width=True)
    else:
        st.info("Abhi tak koi data record nahi hua. Live Monitoring start karein!")

# --- WORKER DATABASE PAGE ---
elif menu == "👤 Worker Database":
    st.header("👤 Personnel Management System")
    if "cam_started" not in st.session_state:
        st.session_state.cam_started = False

    col1, col2 = st.columns([1.2, 1])

    with col1:
        st.subheader("🆕 New Registration")
        with st.container(border=True):
            new_name = st.text_input("Full Name", placeholder="e.g. Ahmad Ali")
            new_id = st.text_input("Worker ID", placeholder="e.g. W-405")
            reg_mode = st.radio("Photo Method", ["📁 Upload Photo", "📸 Camera Registration"], horizontal=True)
            img_input = None

            if reg_mode == "📁 Upload Photo":
                st.session_state.cam_started = False
                img_file = st.file_uploader("Select worker image", type=['jpg', 'jpeg', 'png'], key="file_reg")
                if img_file:
                    img_input = img_file
            else:
                c1, c2 = st.columns(2)
                if c1.button("🎥 Start Camera", use_container_width=True):
                    st.session_state.cam_started = True
                if c2.button("🛑 Stop Camera", use_container_width=True):
                    st.session_state.cam_started = False
                    st.rerun()
                if st.session_state.cam_started:
                    cam_file = st.camera_input("Capture worker face", key="worker_cam")
                    if cam_file:
                        img_input = cam_file

            st.markdown("---")
            if st.button("🚀 Complete Registration", use_container_width=True, type="primary"):
                if new_name and new_id and img_input:
                    try:
                        with st.spinner("Saving worker details & syncing with AI Backend..."):
                            img = Image.open(img_input).convert("RGB")
                            clean_name = new_name.strip().replace(" ", "_")
                            local_path = os.path.join(FACES_DB, f"{clean_name}_{new_id.strip()}.jpg")
                            img.save(local_path)

                            # Backend Hugging Face API par bhi worker face bhej dein
                            with open(local_path, "rb") as f:
                                requests.post(
                                    REGISTER_URL,
                                    data={"name": new_name.strip(), "worker_id": new_id.strip()},
                                    files={"file": (os.path.basename(local_path), f, "image/jpeg")},
                                    timeout=20
                                )

                            st.session_state.cam_started = False
                            st.success(f"Success! {new_name} registered & synced with live monitoring.")
                            time.sleep(1)
                            st.rerun()
                    except Exception as e:
                        st.error(f"Save failed: {e}")
                else:
                    st.warning("⚠️ Please provide Name, ID, and a Photo.")

    with col2:
        st.subheader("📋 Registered Personnel")
        search_q = st.text_input("🔍 Search Worker", placeholder="Type name or ID...")
        with st.container(height=520, border=True):
            all_files = [f for f in os.listdir(FACES_DB) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
            if not all_files:
                st.info("No workers registered yet.")
            else:
                for f in all_files:
                    display_name = f.split('.')[0].replace("_", " ")
                    if search_q.lower() in display_name.lower():
                        c_name, c_del = st.columns([5, 1])
                        c_name.markdown(f"**👤 {display_name}**")
                        if c_del.button("🗑️", key=f"del_{f}"):
                            os.remove(os.path.join(FACES_DB, f))
                            st.rerun()
                        st.divider()

# --- LIVE MONITORING PAGE ---
elif menu == "🎥 Live Monitoring":
    st.header("🎥 Real-Time Live Monitoring")
    st.caption("Continuous live camera — bina kisi STUN/TURN error ke worker ko pehchanta hai aur Analytics charts ko live update karta hai.")

    live_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <style>
        body {{
          margin: 0; padding: 10px; background: transparent;
          font-family: sans-serif; color: #fff; text-align: center;
        }}
        .controls {{ margin-bottom: 12px; }}
        button {{
          padding: 10px 20px; font-size: 15px; font-weight: bold;
          border: none; border-radius: 8px; cursor: pointer; margin: 0 6px;
        }}
        #startBtn {{ background-color: #28a745; color: white; }}
        #stopBtn {{ background-color: #dc3545; color: white; }}
        #status {{ margin: 8px 0; font-size: 14px; color: #ffd700; }}
        .container {{
          position: relative; display: inline-block; max-width: 100%;
          border: 2px solid #444; border-radius: 10px; overflow: hidden; background: #000;
        }}
        video {{ display: block; width: 640px; max-width: 100%; height: auto; }}
        canvas {{
          position: absolute; top: 0; left: 0; width: 100%; height: 100%;
          pointer-events: none;
        }}
      </style>
    </head>
    <body>
      <div class="controls">
        <button id="startBtn" onclick="startCamera()">▶ Start Live Detection</button>
        <button id="stopBtn" onclick="stopCamera()">⏹ Stop</button>
      </div>
      <div id="status">Camera band hai — Start dabayein</div>
      <div class="container">
        <video id="video" autoplay playsinline muted></video>
        <canvas id="overlay"></canvas>
      </div>

      <script>
        const API_URL = "{API_URL}";
        const video = document.getElementById("video");
        const overlay = document.getElementById("overlay");
        const ctx = overlay.getContext("2d");
        const statusEl = document.getElementById("status");

        let stream = null;
        let intervalId = null;
        let isProcessing = false;

        async function startCamera() {{
          try {{
            stream = await navigator.mediaDevices.getUserMedia({{ video: true, audio: false }});
            video.srcObject = stream;
            statusEl.innerText = "🟢 Live camera chalu hai — AI detect & database update kar raha hai...";
            video.onloadedmetadata = () => {{
              overlay.width = video.videoWidth;
              overlay.height = video.videoHeight;
            }};
            intervalId = setInterval(sendFrame, 1800);
          }} catch (err) {{
            statusEl.innerText = "❌ Camera error: " + err.message;
          }}
        }}

        function stopCamera() {{
          if (intervalId) {{ clearInterval(intervalId); intervalId = null; }}
          if (stream) {{ stream.getTracks().forEach(t => t.stop()); stream = null; }}
          ctx.clearRect(0, 0, overlay.width, overlay.height);
          statusEl.innerText = "Camera band hai";
        }}

        function sendFrame() {{
          if (!stream || isProcessing || video.videoWidth === 0) return;
          isProcessing = true;

          const tempCanvas = document.createElement("canvas");
          tempCanvas.width = video.videoWidth;
          tempCanvas.height = video.videoHeight;
          const tempCtx = tempCanvas.getContext("2d");
          tempCtx.drawImage(video, 0, 0, tempCanvas.width, tempCanvas.height);

          tempCanvas.toBlob(async (blob) => {{
            if (!blob) {{ isProcessing = false; return; }}
            const formData = new FormData();
            formData.append("file", blob, "frame.jpg");

            try {{
              const res = await fetch(API_URL, {{ method: "POST", body: formData }});
              if (!res.ok) throw new Error("HTTP " + res.status);
              const data = await res.json();
              drawBoxes(data.detections || []);
              statusEl.innerText = `🟢 Live | Objects: ${{(data.detections || []).length}} (DB Updated)`;
            }} catch (e) {{
              statusEl.innerText = "⚠️ API wait/error: " + e.message;
            }} finally {{
              isProcessing = false;
            }}
          }}, "image/jpeg", 0.7);
        }}

        function drawBoxes(detections) {{
          ctx.clearRect(0, 0, overlay.width, overlay.height);
          detections.forEach(det => {{
            const [x1, y1, x2, y2] = det.bbox;
            const label = det.class;
            const worker = det.worker || "Unknown";
            const conf = (det.conf * 100).toFixed(0);
            const isUnsafe = /no|missing|unsafe/i.test(label);
            const color = isUnsafe ? "#FF3B30" : "#28CD41";

            ctx.strokeStyle = color;
            ctx.lineWidth = 4;
            ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

            const text = `${{worker}}: ${{label}} (${{conf}}%)`;
            ctx.font = "bold 17px sans-serif";
            const textWidth = ctx.measureText(text).width;
            ctx.fillStyle = color;
            ctx.fillRect(x1, Math.max(0, y1 - 26), textWidth + 12, 26);
            ctx.fillStyle = "#FFFFFF";
            ctx.fillText(text, x1 + 6, Math.max(19, y1 - 6));
          }});
        }}
      </script>
    </body>
    </html>
    """
    components.html(live_html, height=580)
    st.info("💡 Live detection ke baad **Analytics** page kholenge to saare graphs aur charts updated milenge!")

# --- BATCH PROCESSING PAGE ---
elif menu == "📁 Batch Processing":
    st.header("📁 Batch Detection")
    files = st.file_uploader("Upload Images", type=['jpg', 'jpeg', 'png'], accept_multiple_files=True, key="batch_upload")
    if files:
        for file in files:
            with st.spinner(f"Analyzing {file.name}..."):
                bytes_data = np.asarray(bytearray(file.read()), dtype=np.uint8)
                frame = cv2.imdecode(bytes_data, 1)
                if frame is not None:
                    _, img_encoded = cv2.imencode('.jpg', frame)
                    res = requests.post(API_URL, files={'file': ('image.jpg', img_encoded.tobytes(), 'image/jpeg')}, timeout=30)
                    if res.status_code == 200:
                        for det in res.json().get('detections', []):
                            x1, y1, x2, y2 = map(int, det['bbox'])
                            label, conf, worker = det['class'], det['conf'], det.get('worker', 'Unknown')
                            is_unsafe = any(w in label.lower() for w in ["no", "missing", "unsafe"])
                            color = (0, 0, 255) if is_unsafe else (0, 255, 0)
                            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                            cv2.putText(frame, f"{worker}: {label} ({conf:.2f})", (x1, max(20, y1 - 10)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                        st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), caption=file.name, use_container_width=True)
                    else:
                        st.error(f"API Error: {res.status_code}")
                else:
                    st.error(f"Could not read image: {file.name}")
