from pathlib import Path
from datetime import datetime
import tempfile
import time
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "roadsense_outputs"
HISTORY_DIR = ROOT / "data" / "roadsense_history"
MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
HISTORY_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(page_title="RoadSense AI", page_icon="🚘", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1450px; padding-top: 1.3rem;}
.hero {padding: 1.3rem 1.5rem; border-radius: 18px;
       background: linear-gradient(120deg, rgba(22,92,150,.25), rgba(15,23,42,.55));
       border: 1px solid rgba(120,160,200,.25); margin-bottom: 1rem;}
div[data-testid="stMetric"] {border:1px solid rgba(120,140,160,.25);
  border-radius:12px; padding:12px; background:rgba(120,140,160,.06);}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model(weights_name):
    # Ultralytics downloads the official pretrained weights on first use.
    return YOLO(weights_name)

def choose_device():
    # Ultralytics accepts "0" for first CUDA GPU and "cpu" otherwise.
    try:
        import torch
        return "0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"

def persist_history(row):
    path = HISTORY_DIR / "analysis_history.csv"
    frame = pd.DataFrame([row])
    if path.exists():
        frame.to_csv(path, mode="a", header=False, index=False)
    else:
        frame.to_csv(path, index=False)

def class_summary(names, counts):
    rows = [{"object": names.get(k, str(k)), "count": int(v)}
            for k, v in sorted(counts.items(), key=lambda x: -x[1])]
    return pd.DataFrame(rows, columns=["object", "count"])

def scene_indicator(detections, width, height):
    """Visual crowding/proximity indicator only; not a calibrated collision-risk model."""
    if not detections:
        return "Insufficient detections", "No supported road-user objects were detected."
    centers = []
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        centers.append(((x1+x2)/2, (y1+y2)/2))
    min_norm = 1.0
    for i in range(len(centers)):
        for j in range(i+1, len(centers)):
            dx = (centers[i][0] - centers[j][0]) / max(width, 1)
            dy = (centers[i][1] - centers[j][1]) / max(height, 1)
            min_norm = min(min_norm, float((dx*dx + dy*dy)**0.5))
    if len(detections) >= 8 or min_norm < 0.10:
        return "Elevated visual interaction", "Several objects or closely spaced image locations were detected. Review the highlighted frame."
    if len(detections) >= 4 or min_norm < 0.20:
        return "Moderate visual interaction", "Multiple road users are visible. Review object positions and road context."
    return "Lower visual interaction", "Few supported objects or widely separated image locations were detected."

def draw_detections(frame, result, names):
    annotated = result.plot()
    detections = []
    counts = {}
    if result.boxes is not None:
        for box in result.boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            xyxy = box.xyxy[0].cpu().numpy().tolist()
            label = names.get(cls_id, str(cls_id))
            counts[label] = counts.get(label, 0) + 1
            detections.append({"class": label, "confidence": round(conf, 4),
                               "box": [float(x) for x in xyxy]})
    return annotated, detections, counts

def save_uploaded(uploaded, suffix):
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(uploaded.getbuffer())
    tmp.close()
    return Path(tmp.name)

st.markdown("""
<div class="hero">
  <h1 style="margin:0">🚘 RoadSense AI</h1>
  <p style="margin:.45rem 0 0 0; opacity:.82">
    Road Scene Intelligence · Object Detection · Visual Interaction Review
  </p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("Analysis settings")
    weights = st.selectbox("Detection model", ["yolo11n.pt", "yolov8n.pt"], index=0,
                           help="Small pretrained COCO model. First run downloads its weights.")
    confidence = st.slider("Detection confidence", 0.10, 0.90, 0.35, 0.05)
    st.caption(f"Compute device: {'GPU' if choose_device() != 'cpu' else 'CPU'}")
    st.divider()
    st.caption("Supported COCO objects include cars, buses, trucks, motorcycles, bicycles and people.")

st.write("Upload a road image or video. The application detects supported objects and creates annotated output.")
mode = st.radio("Choose input type", ["Image", "Video"], horizontal=True)
uploaded = st.file_uploader(
    "Upload road scene",
    type=["jpg", "jpeg", "png", "webp"] if mode == "Image" else ["mp4", "avi", "mov", "mkv"],
    help="Use a clear road-view image or a short video for the first test."
)

with st.expander("Optional scene context", expanded=False):
    c1, c2, c3 = st.columns(3)
    weather = c1.selectbox("Weather", ["Not specified", "Clear", "Rain", "Fog", "Snow"])
    road = c2.selectbox("Road surface", ["Not specified", "Dry", "Wet", "Damaged"])
    lighting = c3.selectbox("Lighting", ["Not specified", "Daylight", "Night", "Dawn/Dusk"])

if uploaded is None:
    st.info("Upload an image or video to begin. For your first test, use a short road scene with clearly visible vehicles or pedestrians.")
    st.stop()

if st.button("🔍 Analyze Scene", type="primary", use_container_width=True):
    start = time.time()
    progress = st.progress(0, text="Loading object-detection model...")
    try:
        model = load_model(weights)
        device = choose_device()
        progress.progress(10, text="Model ready. Preparing upload...")
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = Path(uploaded.name).name
        output_path = OUTPUT_DIR / f"{stamp}_{safe_name}"
        tmp_path = save_uploaded(uploaded, Path(uploaded.name).suffix.lower())

        if mode == "Image":
            image = Image.open(tmp_path).convert("RGB")
            frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            progress.progress(35, text="Detecting objects in image...")
            results = model.predict(frame, conf=confidence, device=device, verbose=False)
            annotated, detections, counts = draw_detections(frame, results[0], model.names)
            cv2.imwrite(str(output_path.with_suffix(".jpg")), annotated)
            st.session_state["roadsense_result"] = {
                "mode": "Image", "annotated": cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                "detections": detections, "counts": counts, "output": str(output_path.with_suffix(".jpg")),
                "width": frame.shape[1], "height": frame.shape[0],
            }
            progress.progress(100, text="Image analysis complete.")

        else:
            cap = cv2.VideoCapture(str(tmp_path))
            if not cap.isOpened():
                raise RuntimeError("Could not open this video. Try MP4 (H.264) or another supported format.")
            fps = cap.get(cv2.CAP_PROP_FPS)
            fps = fps if fps and fps > 0 else 20.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total_frames / fps if total_frames > 0 else 0
            max_frames = st.number_input("Maximum frames to analyse", min_value=10, max_value=600,
                                         value=120, step=10,
                                         help="Limits processing time. Frames are sampled across the clip.")
            target_count = min(int(max_frames), total_frames) if total_frames > 0 else int(max_frames)
            if target_count < 1:
                raise RuntimeError("The video contains no readable frames.")
            indices = np.linspace(0, max(total_frames-1, 0), target_count, dtype=int) if total_frames > 0 else None
            frames_to_process = []
            if indices is not None:
                for idx, frame_idx in enumerate(indices):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
                    ok, frame = cap.read()
                    if ok:
                        frames_to_process.append((int(frame_idx), frame))
                    if idx % 10 == 0:
                        progress.progress(15 + int(20*idx/max(len(indices), 1)),
                                          text=f"Extracting video frames: {idx+1}/{len(indices)}")
            else:
                while len(frames_to_process) < target_count:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    frames_to_process.append((len(frames_to_process), frame))
            cap.release()
            if not frames_to_process:
                raise RuntimeError("No frames could be extracted from the uploaded video.")

            h, w = frames_to_process[0][1].shape[:2]
            out_video = output_path.with_suffix(".mp4")
            writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"),
                                     max(1.0, fps * len(frames_to_process) / max(total_frames, 1)),
                                     (w, h))
            all_counts = {}
            all_detections = []
            preview_frames = []
            for i, (frame_idx, frame) in enumerate(frames_to_process):
                result = model.predict(frame, conf=confidence, device=device, verbose=False)[0]
                annotated, detections, counts = draw_detections(frame, result, model.names)
                if annotated.shape[1] != w or annotated.shape[0] != h:
                    annotated = cv2.resize(annotated, (w, h))
                writer.write(annotated)
                for k, v in counts.items():
                    all_counts[k] = all_counts.get(k, 0) + v
                for d in detections:
                    d["frame_number"] = frame_idx
                all_detections.extend(detections)
                if i in {0, len(frames_to_process)//2, len(frames_to_process)-1}:
                    preview_frames.append(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
                if i % 3 == 0 or i == len(frames_to_process)-1:
                    progress.progress(35 + int(60*(i+1)/len(frames_to_process)),
                                      text=f"Analysing sampled frames: {i+1}/{len(frames_to_process)}")
            writer.release()
            st.session_state["roadsense_result"] = {
                "mode": "Video", "preview_frames": preview_frames, "detections": all_detections,
                "counts": all_counts, "output": str(out_video), "width": w, "height": h,
                "frames_processed": len(frames_to_process), "duration": duration,
            }
            progress.progress(100, text="Video analysis complete.")

        result_data = st.session_state["roadsense_result"]
        risk, explanation = scene_indicator(result_data["detections"],
                                             result_data["width"], result_data["height"])
        result_data["visual_indicator"] = risk
        result_data["indicator_explanation"] = explanation
        history = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "filename": safe_name, "input_type": mode,
            "detections_total": len(result_data["detections"]),
            "unique_object_classes": len(result_data["counts"]),
            "visual_interaction_indicator": risk,
            "weather": weather, "road_surface": road, "lighting": lighting,
        }
        persist_history(history)
        st.success(f"Analysis completed in {time.time()-start:.1f} seconds.")
    except Exception as exc:
        st.error(f"Analysis failed: {exc}")
        st.exception(exc)
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass

if "roadsense_result" in st.session_state:
    result = st.session_state["roadsense_result"]
    st.divider()
    st.header("Analysis Results")
    st.warning("The visual interaction indicator is a simple image-space heuristic. It is not a calibrated collision probability, TTC estimate, or safety guarantee.")
    m1, m2, m3 = st.columns(3)
    m1.metric("Detected instances", f"{len(result['detections']):,}")
    m2.metric("Object classes", f"{len(result['counts']):,}")
    m3.metric("Visual interaction", result["visual_indicator"])
    st.write(result["indicator_explanation"])

    if result["mode"] == "Image":
        st.subheader("Annotated road image")
        st.image(result["annotated"], use_container_width=True)
    else:
        st.subheader("Annotated video previews")
        cols = st.columns(len(result["preview_frames"]))
        for col, frame in zip(cols, result["preview_frames"]):
            col.image(frame, use_container_width=True)
        st.caption(f"Processed {result['frames_processed']} sampled frames. Original duration: {result['duration']:.1f} seconds.")
        st.video(result["output"])

    st.subheader("Detected object summary")
    summary = class_summary(result.get("counts", {}), result.get("counts", {}))
    if not summary.empty:
        st.plotly_chart(
            __import__("plotly.express", fromlist=["express"]).bar(
                summary, x="count", y="object", orientation="h", color="count"
            ),
            use_container_width=True,
        )
        st.dataframe(summary, use_container_width=True, hide_index=True)
    else:
        st.info("No supported objects detected at the selected confidence threshold.")

    det_df = pd.DataFrame(result["detections"])
    if not det_df.empty:
        with st.expander("View detection-level details"):
            st.dataframe(det_df.drop(columns=["box"], errors="ignore"),
                         use_container_width=True, hide_index=True)
    out_file = Path(result["output"])
    if out_file.exists():
        mime = "video/mp4" if result["mode"] == "Video" else "image/jpeg"
        st.download_button("⬇️ Download annotated result", data=out_file.read_bytes(),
                           file_name=out_file.name, mime=mime, use_container_width=True)

with st.expander("Recent analysis history"):
    history_path = HISTORY_DIR / "analysis_history.csv"
    if history_path.exists():
        history_df = pd.read_csv(history_path)
        st.dataframe(history_df.tail(30).iloc[::-1], use_container_width=True, hide_index=True)
    else:
        st.caption("Your analysis history will appear here after the first successful run.")

st.caption("RoadSense AI is an academic prototype. Detection quality depends on image quality, camera angle, lighting and model limitations.")
