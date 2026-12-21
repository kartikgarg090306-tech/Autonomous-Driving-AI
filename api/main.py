"""RoadSense AI inference API.
Start from project root: python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
Docs: http://127.0.0.1:8000/docs
"""
from pathlib import Path
from typing import Optional
import tempfile
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import JSONResponse
from PIL import Image
from ultralytics import YOLO

ROOT=Path(__file__).resolve().parents[1]
app=FastAPI(title="RoadSense AI API",version="1.0.0",
 description="Academic road-scene object detection API. Outputs are not vehicle safety commands.")
_model=None

def model():
    global _model
    if _model is None:
        weights=ROOT/"yolo11n.pt"
        _model=YOLO(str(weights) if weights.exists() else "yolo11n.pt")
    return _model

@app.get("/health")
def health():
    return {"status":"ok","service":"RoadSense AI inference API",
            "warning":"Object detections are not collision predictions or safety guarantees."}

@app.post("/detect/image")
async def detect_image(file: UploadFile=File(...), confidence: float=Query(.35,ge=.1,le=.9)):
    if file.content_type not in {"image/jpeg","image/png","image/webp"}:
        raise HTTPException(415,"Upload a JPG, PNG or WEBP image.")
    raw=await file.read()
    if len(raw)>15*1024*1024: raise HTTPException(413,"Image must be 15 MB or smaller.")
    try:
        image=Image.open(__import__("io").BytesIO(raw)).convert("RGB")
        frame=cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2BGR)
        result=model().predict(frame,conf=confidence,verbose=False)[0]
        detections=[]
        if result.boxes is not None:
            for b in result.boxes:
                cls=int(b.cls[0].item())
                detections.append({"class":model().names.get(cls,str(cls)),
                    "confidence":round(float(b.conf[0].item()),4),
                    "box_xyxy":[round(float(v),2) for v in b.xyxy[0].cpu().numpy().tolist()]})
        return {"filename":file.filename,"width":frame.shape[1],"height":frame.shape[0],
                "detection_count":len(detections),"detections":detections,
                "interpretation":"Pretrained object detections only; no calibrated distance, TTC or crash probability."}
    except Exception as exc:
        raise HTTPException(400,f"Could not process image: {exc}")

