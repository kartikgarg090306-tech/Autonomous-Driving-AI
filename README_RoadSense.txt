# RoadSense AI — Upload-based starter

This is a separate Streamlit application. It does NOT replace your existing research dashboard.

## Features in this first version
- Upload road images (JPG/JPEG/PNG/WEBP).
- Upload road videos (MP4/AVI/MOV/MKV).
- YOLO pretrained COCO object detection.
- Bounding boxes and confidence scores.
- Object count summary.
- Video frame sampling and annotated MP4 output.
- Simple image-space visual interaction indicator.
- CSV analysis history.
- Download annotated image/video.

## Important model limitations
The app currently detects objects using a pretrained YOLO model. It does not yet estimate metric distance, actual vehicle speed, collision probability, or calibrated time-to-collision from a single image. The "visual interaction" indicator is only a simple image-space heuristic based on object count and center spacing. Do not describe it as a validated accident predictor.

Video analysis samples up to the selected number of frames and runs object detection on each sampled frame. This initial version does not yet perform persistent multi-object tracking or trajectory forecasting.

## Install into your existing project
1. Extract this ZIP.
2. Copy `roadsense_app.py`, `requirements_roadsense.txt`, and `Run_RoadSense_AI.bat` into your existing project root:
   `Autonomous_Driving_AI_Complete/`
3. Open PowerShell in that project root.
4. Install the extra packages:

```powershell
python -m pip install -r requirements_roadsense.txt
```

If you have trouble with an OpenCV conflict, send the complete pip error. Do not uninstall packages blindly.

## Run
```powershell
python -m streamlit run roadsense_app.py
```

Or double-click `Run_RoadSense_AI.bat`.

The first run downloads `yolo11n.pt` (or `yolov8n.pt`) from Ultralytics. An internet connection is needed for this initial model download. Keep the PowerShell window open while using the site.

## First test
Use a short road image with visible cars/pedestrians. Then test a short MP4 video (5–15 seconds). Keep maximum frames around 60–120 initially.

## Generated files
- `models/` — downloaded model weights are managed by Ultralytics (may be stored in its cache).
- `roadsense_outputs/` — annotated image/video files.
- `data/roadsense_history/analysis_history.csv` — analysis history.

## Existing project
Your current `dashboard/app.py` and warehouse tools are untouched. Run the original research dashboard separately:

```powershell
streamlit run dashboard/app.py
```

## Roadmap
Next steps after confirming this starter runs:
1. Add persistent video tracking (ByteTrack) and per-object track IDs.
2. Add calibrated/depth-aware distance estimation where camera setup permits.
3. Build a validated feature bridge to the existing nuScenes risk model; do not feed arbitrary image features into that model directly.
4. Add weather/road context to stored analysis records and explainable output.
5. Integrate research analytics and RoadSense app navigation.
