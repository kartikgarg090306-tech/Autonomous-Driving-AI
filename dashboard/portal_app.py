from pathlib import Path
from datetime import datetime
import tempfile, time, sqlite3
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
FEATURES = DATA / 'features'
PROCESSED = DATA / 'processed'
RESULTS = ROOT / 'reports' / 'results'
WAREHOUSE_REPORTS = ROOT / 'reports' / 'warehouse_analytics'
OUTPUTS = ROOT / 'roadsense_outputs'
HISTORY_DIR = DATA / 'roadsense_history'
for p in (OUTPUTS, HISTORY_DIR): p.mkdir(parents=True, exist_ok=True)

st.set_page_config(page_title='RoadSense AI', page_icon='🚘', layout='wide', initial_sidebar_state='expanded')
st.markdown('<style>\n@import url(\'https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap\');\n:root{--paper:#f2f0e9;--surface:#fbfaf6;--ink:#242722;--muted:#77796f;--line:#dcd9ce;--olive:#66735b;--olive-deep:#414b39;--clay:#b76543;--sand:#e7e2d6}\nhtml,body,[class*="css"]{font-family:\'DM Sans\',sans-serif}\n.stApp{background:var(--paper);color:var(--ink)}\n[data-testid="stHeader"]{background:rgba(242,240,233,.9);backdrop-filter:blur(16px)}\n.block-container{max-width:1460px;padding:1.35rem 2.3rem 3.5rem}\nh1,h2,h3,h4{font-family:\'Manrope\',sans-serif;color:var(--ink);letter-spacing:-.04em}\nh1{font-size:2.1rem;font-weight:800}h2{font-weight:750}h3{font-weight:700}\np,li{color:#4c5048;line-height:1.65}\n[data-testid="stSidebar"]{background:#e7e4da;border-right:1px solid #d5d1c5}\n[data-testid="stSidebar"]>div{padding-top:1.1rem}\n[data-testid="stSidebar"] h2{font-family:\'Manrope\';font-size:1.38rem;letter-spacing:-.05em}\n[data-testid="stSidebar"] [data-testid="stRadio"]>label{font-size:.68rem!important;text-transform:uppercase;letter-spacing:.14em;color:#8b8c80;font-weight:700;margin:1.05rem 0 .5rem}\n[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"]{gap:4px}\n[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label{border:1px solid transparent;border-radius:7px;padding:.56rem .72rem;transition:background .2s ease,border-color .2s ease,transform .2s ease}\n[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:hover{background:#dcded2;border-color:#d0d2c6;transform:translateX(3px)}\n[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked){background:#414b39;color:#fff;border-color:#414b39;box-shadow:0 4px 12px rgba(44,53,39,.13)}\n[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) *{color:#fff!important}\n[data-testid="stSidebar"] [data-testid="stSelectbox"],[data-testid="stSidebar"] [data-testid="stSlider"]{font-size:.9rem}\n[data-testid="stSidebar"] hr{border-color:#d1cec2;margin:1rem 0}\n.rs-topline{display:flex;align-items:center;justify-content:space-between;padding:.35rem 0 .9rem;border-bottom:1px solid var(--line);margin-bottom:1.35rem;color:#73766d;font-size:.76rem;letter-spacing:.12em;text-transform:uppercase}\n.rs-topline strong{color:var(--ink);font-family:\'Manrope\';font-size:.9rem;letter-spacing:-.02em}\n.hero{position:relative;overflow:hidden;min-height:255px;padding:2.45rem 2.7rem;border-radius:8px;background:#292e27;color:#f7f5ed;margin:0 0 1.65rem;box-shadow:0 16px 36px rgba(39,43,35,.12);animation:rs-enter .7s cubic-bezier(.2,.75,.25,1) both}\n.hero:before{content:\'\';position:absolute;right:-8%;top:-75%;width:58%;height:245%;border:1px solid rgba(238,235,220,.17);border-radius:50%;transform:rotate(-22deg);pointer-events:none}\n.hero:after{content:\'\';position:absolute;right:12%;top:0;width:1px;height:100%;background:rgba(238,235,220,.15);box-shadow:-105px 0 0 rgba(238,235,220,.08),105px 0 0 rgba(238,235,220,.08)}\n.hero h1{position:relative;color:#f7f5ed;font-size:clamp(2.1rem,4vw,3.35rem);line-height:1.04;max-width:720px;margin:.65rem 0 .8rem}\n.hero p{position:relative;color:#d1d2c8;max-width:650px;font-size:1rem}\n.rs-kicker{font-size:.68rem;letter-spacing:.17em;text-transform:uppercase;font-weight:800;color:var(--olive)}\n.hero .rs-kicker{color:#c8c9b9}\n.rs-card{position:relative;overflow:hidden;background:var(--surface);border:1px solid var(--line);border-radius:7px;padding:22px 23px;min-height:185px;box-shadow:0 3px 12px rgba(35,38,30,.025);transition:transform .28s cubic-bezier(.2,.75,.25,1),box-shadow .28s,border-color .28s;animation:rs-enter .65s ease both}\n.rs-card:after{content:\'\';position:absolute;left:0;bottom:0;width:0;height:3px;background:var(--olive);transition:width .3s ease}\n.rs-card:hover{transform:translateY(-5px);box-shadow:0 15px 30px rgba(35,38,30,.09);border-color:#b7b9aa}\n.rs-card:hover:after{width:100%}\n.rs-card h3{font-size:1.08rem;margin:.55rem 0}.rs-card p{font-size:.9rem;color:#696c63;line-height:1.65}\n.rs-card-index{font-family:\'Manrope\';font-size:2.1rem;font-weight:800;letter-spacing:-.08em;color:#c2c4b7}\n.rs-result{background:#e8e9df;border-left:3px solid var(--olive);border-radius:5px;padding:17px 20px;color:#353a31;margin:.7rem 0 1.1rem;line-height:1.7}\n.rs-muted{color:var(--muted);font-size:.9rem}\ndiv[data-testid="stMetric"]{background:var(--surface);border:1px solid var(--line);border-radius:7px;padding:15px 17px;box-shadow:0 4px 13px rgba(35,38,30,.025);animation:rs-enter .55s ease both;transition:transform .2s,box-shadow .2s}\ndiv[data-testid="stMetric"]:hover{transform:translateY(-3px);box-shadow:0 10px 22px rgba(35,38,30,.07)}\ndiv[data-testid="stMetricLabel"]{color:#74766d;font-weight:650}div[data-testid="stMetricValue"]{color:#292e27;font-family:\'Manrope\';font-weight:800}\n.stButton>button,.stDownloadButton>button{border-radius:6px;border:1px solid var(--olive);background:var(--olive);color:#fff;font-weight:700;min-height:2.65rem;transition:all .22s ease;box-shadow:0 3px 8px rgba(65,75,57,.10)}\n.stButton>button:hover,.stDownloadButton>button:hover{background:var(--olive-deep);border-color:var(--olive-deep);color:#fff;transform:translateY(-2px);box-shadow:0 7px 16px rgba(65,75,57,.18)}\n.stButton>button:active{transform:translateY(0)}\n[data-testid="stExpander"]{border:1px solid var(--line);border-radius:7px;background:rgba(251,250,246,.78)}\n[data-testid="stFileUploader"]{background:var(--surface);border:1px dashed #aeb19f;border-radius:7px;padding:12px;transition:border-color .2s,background .2s}\n[data-testid="stFileUploader"]:hover{border-color:var(--olive);background:#fff}\n[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:7px;overflow:hidden}\n[data-testid="stTabs"] button{font-weight:700;color:#62665c}\n[data-testid="stProgressBar"]>div>div{background:var(--olive)}\n[data-testid="stAlert"]{border-radius:7px}\nhr{border-color:var(--line)}\n.rs-footer{margin-top:3.2rem;padding:1.4rem 0 .4rem;border-top:1px solid var(--line);display:flex;justify-content:space-between;gap:1rem;align-items:center;color:#85877d;font-size:.76rem;letter-spacing:.04em}\n.rs-footer b{font-family:\'Manrope\';color:#454a40;letter-spacing:-.02em}\n@keyframes rs-enter{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:translateY(0)}}\n@keyframes rs-road{to{stroke-dashoffset:-56}}\n@media(prefers-reduced-motion:reduce){*,*:before,*:after{animation:none!important;transition:none!important;scroll-behavior:auto!important}}\n@media(max-width:850px){.block-container{padding:1rem 1rem 2rem}.hero{padding:1.65rem;min-height:220px}.hero h1{font-size:2.15rem}.rs-footer{display:block;line-height:1.8}}\n</style>', unsafe_allow_html=True)

@st.cache_data(ttl=180, max_entries=30, show_spinner=False)
def read_csv_cached(path_text, modified):
    p=Path(path_text)
    return pd.read_csv(p) if p.exists() else None

def csv_file(path):
    p=Path(path)
    if not p.exists(): return None
    try: return read_csv_cached(str(p), p.stat().st_mtime)
    except Exception: return None

def metric_file_rows(path):
    df=csv_file(path)
    return len(df) if df is not None else None

def fmt(value):
    return f'{value:,}' if isinstance(value,(int,np.integer)) else value

def load_yolo(weights):
    from ultralytics import YOLO
    return YOLO(weights)

@st.cache_resource(show_spinner=False)
def cached_model(weights): return load_yolo(weights)

def device_name():
    try:
        import torch
        return '0' if torch.cuda.is_available() else 'cpu'
    except Exception: return 'cpu'

def save_history(record):
    p=HISTORY_DIR/'analysis_history.csv'
    pd.DataFrame([record]).to_csv(p,mode='a',header=not p.exists(),index=False)

def object_summary(detections):
    if not detections: return pd.DataFrame(columns=['Object','Detections'])
    return pd.DataFrame(detections).groupby('class').size().reset_index(name='Detections').rename(columns={'class':'Object'}).sort_values('Detections',ascending=False)

def simple_visual_review(detections,w,h):
    # Image-space review cue only; never a collision probability.
    if not detections: return 'No objects detected','No supported objects were detected at this confidence setting.'
    centers=[]
    for d in detections:
        x1,y1,x2,y2=d['box']; centers.append(((x1+x2)/2/w,(y1+y2)/2/h))
    nearest=1.0
    for i in range(len(centers)):
        for j in range(i+1,len(centers)):
            nearest=min(nearest,float(np.linalg.norm(np.array(centers[i])-np.array(centers[j]))))
    if len(detections)>=8 or nearest<.10: return 'Elevated visual interaction','Several objects or close image-space positions were detected. Manually review the scene.'
    if len(detections)>=4 or nearest<.20: return 'Moderate visual interaction','Multiple road users appear in the frame. Review their positions and context.'
    return 'Lower visual interaction','Few supported objects or widely separated image-space positions were detected.'

def build_collision_forecast(result):
    """Explainable image-plane interaction estimate; deliberately not calibrated crash probability."""
    w=max(1,int(result.get('width',1))); h=max(1,int(result.get('height',1)))
    diag=float(np.hypot(w,h)); kind=result.get('kind')
    if kind=='Image':
        det=result.get('detections',[]); candidates=[]
        for i,a in enumerate(det):
            ax1,ay1,ax2,ay2=a['box']; acx=(ax1+ax2)/2; acy=(ay1+ay2)/2
            for b in det[i+1:]:
                bx1,by1,bx2,by2=b['box']; bcx=(bx1+bx2)/2; bcy=(by1+by2)/2
                # Edge-to-edge separation, normalized by image diagonal.
                gx=max(0.0,max(ax1-bx2,bx1-ax2)); gy=max(0.0,max(ay1-by2,by1-ay2))
                gap=float(np.hypot(gx,gy)); overlap=(gx==0 and gy==0)
                proximity=max(0.0,1.0-gap/(diag*.22))
                score= min(95.0, 18.0+77.0*proximity) if overlap else 77.0*proximity
                candidates.append({'Object A':a['class'],'Object B':b['class'],'Image-space gap (px)':round(gap,1),
                                   'Heuristic interaction score (%)':round(score,1),
                                   'Explanation':'Bounding boxes overlap in this snapshot' if overlap else ('Objects are close in the image; motion is unknown' if proximity>.35 else 'No strong image-space proximity cue')})
        pairs=pd.DataFrame(candidates).sort_values('Heuristic interaction score (%)',ascending=False) if candidates else pd.DataFrame()
        top=float(pairs.iloc[0]['Heuristic interaction score (%)']) if not pairs.empty else 0.0
        level='Elevated' if top>=65 else ('Moderate' if top>=30 else 'Lower')
        return {'score':top,'level':level,'pairs':pairs,'forecast':pd.DataFrame(),
                'explanation':'Still-image estimate only: based on bounding-box overlap/proximity. A single frame cannot establish speed, direction, time-to-collision or whether paths will actually cross.',
                'mode':'Snapshot proximity assessment'}

    tracks=result.get('trajectories',pd.DataFrame())
    if tracks is None or tracks.empty or 'track_id' not in tracks or 'frame_number' not in tracks:
        return {'score':0.0,'level':'Insufficient motion data','pairs':pd.DataFrame(),'forecast':pd.DataFrame(),
                'explanation':'Not enough persistent track observations to estimate motion. Try a longer, clearer video.','mode':'Video motion assessment'}
    fps=float(result.get('source_fps',20.0)); fps=max(1.0,fps)
    states=[]
    for tid,g in tracks.groupby('track_id'):
        g=g.sort_values('frame_number')
        if len(g)<2: continue
        a,b=g.iloc[-2],g.iloc[-1]; dt=max(1.0,(float(b.frame_number)-float(a.frame_number))/fps)
        x=float(b.center_x_px); y=float(b.center_y_px)
        vx=(x-float(a.center_x_px))/dt; vy=(y-float(a.center_y_px))/dt
        states.append({'id':int(tid),'class':str(b['class']),'x':x,'y':y,'vx':vx,'vy':vy})
    if len(states)<2:
        return {'score':0.0,'level':'Insufficient motion data','pairs':pd.DataFrame(),'forecast':pd.DataFrame(),
                'explanation':'At least two moving tracked objects with multiple observations are needed for a pairwise path-interaction estimate.','mode':'Video motion assessment'}
    forecasts=[]; pair_rows=[]; horizon=2.0
    for o in states:
        forecasts.append({'Track ID':o['id'],'Object':o['class'],'Direction':('right' if o['vx']>8 else 'left' if o['vx']<-8 else 'stationary')+' / '+('down' if o['vy']>8 else 'up' if o['vy']<-8 else 'little vertical movement'),
                          'Projected X after 2s (px)':round(o['x']+o['vx']*horizon,1),'Projected Y after 2s (px)':round(o['y']+o['vy']*horizon,1),
                          'Image velocity (px/s)':round(float(np.hypot(o['vx'],o['vy'])),1)})
    for i,a in enumerate(states):
        for b in states[i+1:]:
            rx=a['x']-b['x']; ry=a['y']-b['y']; vx=a['vx']-b['vx']; vy=a['vy']-b['vy']
            vv=vx*vx+vy*vy
            tstar=0.0 if vv<1e-8 else float(np.clip(-(rx*vx+ry*vy)/vv,0,horizon))
            sep=float(np.hypot(rx+vx*tstar,ry+vy*tstar))
            current=float(np.hypot(rx,ry)); norm=sep/diag
            # Threshold is a fraction of frame diagonal; score is a transparent heuristic index.
            closeness=max(0.0,1.0-norm/.12)
            closing=max(0.0,(current-sep)/max(current,1.0))
            score=float(np.clip(100*(.75*closeness+.25*closing),0,95))
            if tstar<=horizon and (score>=8 or current/diag<.15):
                why='Projected paths converge in the next 2 seconds' if score>=45 else 'Possible image-plane interaction; inspect the annotated video'
                pair_rows.append({'Object A':a['class']+f" #{a['id']}",'Object B':b['class']+f" #{b['id']}",'Closest projected separation (px)':round(sep,1),
                                  'Time of closest approach (s)':round(tstar,2),'Heuristic interaction score (%)':round(score,1),'Interpretation':why})
    pairs=pd.DataFrame(pair_rows)
    if not pairs.empty: pairs=pairs.sort_values('Heuristic interaction score (%)',ascending=False)
    top=float(pairs.iloc[0]['Heuristic interaction score (%)']) if not pairs.empty else 0.0
    level='Elevated' if top>=65 else ('Moderate' if top>=30 else 'Lower')
    return {'score':top,'level':level,'pairs':pairs,'forecast':pd.DataFrame(forecasts),
            'explanation':'Uses recent ByteTrack centre positions and constant-velocity extrapolation in image pixels. The percentage is a heuristic interaction index, not a calibrated probability of a crash. Perspective, camera motion, occlusion and sampled-frame tracking can change the estimate.',
            'mode':'2-second image-plane trajectory assessment'}

def analyse_image(upload,weights,confidence):
    from ultralytics import YOLO
    model=cached_model(weights); device=device_name()
    image=Image.open(upload).convert('RGB'); rgb=np.asarray(image); bgr=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
    result=model.predict(bgr,conf=confidence,device=device,verbose=False)[0]
    annotated=result.plot()
    det=[]
    if result.boxes is not None:
        for b in result.boxes:
            cls=int(b.cls[0].item()); xy=b.xyxy[0].cpu().numpy().tolist()
            det.append({'class':model.names.get(cls,str(cls)),'confidence':round(float(b.conf[0].item()),4),'box':[float(v) for v in xy]})
    out=OUTPUTS/f"{datetime.now():%Y%m%d_%H%M%S}_{Path(upload.name).stem}_annotated.jpg"
    cv2.imwrite(str(out),annotated)
    return {'kind':'Image','detections':det,'counts':object_summary(det),'output':str(out),'annotated':cv2.cvtColor(annotated,cv2.COLOR_BGR2RGB),'width':bgr.shape[1],'height':bgr.shape[0]}

def analyse_video(upload,weights,confidence,max_frames,progress):
    model=cached_model(weights); device=device_name()
    suffix=Path(upload.name).suffix.lower() or '.mp4'
    with tempfile.NamedTemporaryFile(delete=False,suffix=suffix) as f:
        f.write(upload.getbuffer()); tmp=Path(f.name)
    cap=cv2.VideoCapture(str(tmp))
    if not cap.isOpened(): tmp.unlink(missing_ok=True); raise RuntimeError('Could not open this video. Please try an MP4 (H.264) file.')
    fps=cap.get(cv2.CAP_PROP_FPS); fps=fps if fps and fps>0 else 20.0
    total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); duration=total/fps if total>0 else 0
    if total<1: cap.release(); tmp.unlink(missing_ok=True); raise RuntimeError('No readable frames were found in this video.')
    n=min(max_frames,total); indices=np.linspace(0,total-1,n,dtype=int)
    frames=[]
    for i,idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES,int(idx)); ok,frame=cap.read()
        if ok: frames.append((int(idx),frame))
        if i%10==0: progress.progress(min(15+int(15*(i+1)/n),30),text=f'Preparing frames {i+1}/{n}')
    cap.release(); tmp.unlink(missing_ok=True)
    if not frames: raise RuntimeError('Could not extract frames from this video.')
    h,w=frames[0][1].shape[:2]; out=OUTPUTS/f"{datetime.now():%Y%m%d_%H%M%S}_{Path(upload.name).stem}_annotated.mp4"
    writer=cv2.VideoWriter(str(out),cv2.VideoWriter_fourcc(*'mp4v'),max(1.0,fps*n/max(total,1)),(w,h))
    if not writer.isOpened(): raise RuntimeError('Could not create the output video. Try a shorter MP4 clip.')
    det_all=[]; previews=[]; sampled={0,len(frames)//2,len(frames)-1}
    track_history={}
    trajectory_rows=[]
    try:
        for i,(frame_no,frame) in enumerate(frames):
            # ByteTrack associates detections between sequentially sampled frames.
            res=model.track(frame,conf=confidence,device=device,verbose=False,
                            persist=True,tracker='bytetrack.yaml')[0]
            ann=res.plot()
            if ann.shape[:2]!=(h,w): ann=cv2.resize(ann,(w,h))
            writer.write(ann)
            if i in sampled: previews.append(cv2.cvtColor(ann,cv2.COLOR_BGR2RGB))
            if res.boxes is not None:
                ids = res.boxes.id.int().cpu().tolist() if res.boxes.id is not None else [None] * len(res.boxes)
                for b, track_id in zip(res.boxes, ids):
                    cls=int(b.cls[0].item()); xy=b.xyxy[0].cpu().numpy().tolist()
                    cx=(xy[0]+xy[2])/2; cy=(xy[1]+xy[3])/2
                    det_all.append({'class':model.names.get(cls,str(cls)),'confidence':round(float(b.conf[0].item()),4),'box':[float(v) for v in xy],'frame_number':frame_no,'track_id':track_id})
                    if track_id is not None:
                        track_history.setdefault(int(track_id), []).append((cx,cy,frame_no))
                        trajectory_rows.append({'track_id':int(track_id),'class':model.names.get(cls,str(cls)),
                                                 'frame_number':frame_no,'center_x_px':cx,'center_y_px':cy})
            # Draw recent image-space paths so a beginner can see tracked movement.
            for tid, points in track_history.items():
                recent=points[-30:]
                if len(recent)>1:
                    pts=np.array([[int(x),int(y)] for x,y,_ in recent],dtype=np.int32).reshape((-1,1,2))
                    cv2.polylines(ann,[pts],False,(255,180,0),2)
            if i%2==0 or i==len(frames)-1: progress.progress(30+int(65*(i+1)/len(frames)),text=f'Analysing sampled frames {i+1}/{len(frames)}')
    finally: writer.release()
    traj_df=pd.DataFrame(trajectory_rows)
    traj_path=OUTPUTS/f"{datetime.now():%Y%m%d_%H%M%S}_{Path(upload.name).stem}_tracks.csv"
    if not traj_df.empty: traj_df.to_csv(traj_path,index=False)
    return {'kind':'Video','detections':det_all,'counts':object_summary(det_all),'output':str(out),
            'previews':previews,'width':w,'height':h,'frames_processed':len(frames),
            'duration':duration,'source_fps':fps,'trajectories':traj_df,'trajectory_file':str(traj_path)}

# Sidebar navigation and global settings
with st.sidebar:
    st.markdown('<div style="padding:8px 2px 15px"><div style="font-size:.66rem;letter-spacing:.18em;color:#7c806f;font-weight:800">ROAD INTELLIGENCE</div><div style="font-family:Manrope;font-size:1.55rem;font-weight:800;letter-spacing:-.07em;color:#282d26;margin-top:3px">RoadSense<span style="color:#66735b">.</span></div><div style="font-size:.76rem;color:#77796f;margin-top:2px">Autonomous driving research</div></div>',unsafe_allow_html=True)
    page=st.radio('NAVIGATION',['Home','Project Guide','Upload & Analyse','Research Analytics','Model Performance','Research Experiments','Data Warehouse','Data Lab','Analysis History'],label_visibility='collapsed')
    st.divider()
    st.markdown('<div style="font-size:.68rem;letter-spacing:.15em;text-transform:uppercase;color:#85877d;font-weight:800;margin:1.1rem 0 .6rem">Model controls</div>',unsafe_allow_html=True)
    weights=st.selectbox('Object detection model',['yolo11n.pt','yolov8n.pt'],help='YOLO11 Nano is the newer lightweight detector and recommended default. YOLOv8 Nano is an older alternative. The n means Nano; .pt stores trained weights. Weights may download on first use.')
    st.caption('YOLO11n = newer Nano model · YOLOv8n = earlier Nano model')
    confidence=st.slider('Confidence threshold',0.10,0.90,0.35,0.05)
    st.caption('Compute: '+('GPU available' if device_name()!='cpu' else 'CPU mode'))
    with st.expander('What does this mean?'):
        st.write('YOLO detects and labels objects in each frame. Nano models are smaller and faster than larger model sizes. GPU mode uses a compatible NVIDIA/CUDA setup; otherwise the app automatically uses CPU.')
    st.divider()
    st.markdown('<div style="padding:12px 2px 2px;border-top:1px solid #d1cec2;font-size:.72rem;line-height:1.6;color:#85877d"><b style="color:#555b4d">JIIT Noida</b><br>DMDW Lab · Batch B8</div>',unsafe_allow_html=True)

st.markdown('<div class="rs-topline"><strong>RoadSense / Field intelligence</strong><span>Research workspace &nbsp;·&nbsp; Noida, India</span></div>',unsafe_allow_html=True)

if page=='Home':
    st.markdown('<div class="hero"><div class="rs-kicker">Road intelligence, made understandable</div><h1 style="color:white;margin:.45rem 0">See the road. Understand what may happen next.</h1><p>Explore vehicles, people and movement patterns through a clear, visual driving-analysis workspace.</p></div>',unsafe_allow_html=True)
    ann=metric_file_rows(PROCESSED/'nuscenes_annotations.csv'); traj=metric_file_rows(FEATURES/'object_trajectory_features.csv'); risk=metric_file_rows(FEATURES/'future_pair_risk_dataset.csv')
    a,b,c,d=st.columns(4)
    a.metric('Road-scene observations',fmt(ann) if ann is not None else '—',help='Object observations extracted from the nuScenes research sample.')
    b.metric('Movement records',fmt(traj) if traj is not None else '—',help='Records describing how tracked objects move over time.')
    c.metric('Road-user interaction records',fmt(risk) if risk is not None else '—',help='Pairs of road users analysed in the research dataset.')
    d.metric('Your analyses',metric_file_rows(HISTORY_DIR/'analysis_history.csv') or 0,help='Images and videos analysed using this website.')
    st.markdown('### Choose where to begin')
    c1,c2,c3=st.columns(3)
    with c1: st.markdown('<div class="rs-card"><div class="rs-kicker">01 / SCENE REVIEW</div><h3>📷 Upload & Analyse</h3><p>Upload a road photo or short video. See what is in the scene, which way tracked objects move and where their paths may lead.</p></div>',unsafe_allow_html=True)
    with c2: st.markdown('<div class="rs-card"><div class="rs-kicker">02 / RESEARCH LIBRARY</div><h3>📊 Research Analytics</h3><p>Understand the datasets, charts and patterns behind the project with explanations in everyday language.</p></div>',unsafe_allow_html=True)
    with c3: st.markdown('<div class="rs-card"><div class="rs-kicker">03 / DATA STRUCTURE</div><h3>🗄️ Data Warehouse</h3><p>See how road-scene information is organised and what questions it can help answer.</p></div>',unsafe_allow_html=True)
    st.markdown('### RoadSense in one minute')
    st.markdown('<div class="rs-result"><b>It looks at a road scene, identifies road users, follows their movement in video and highlights interactions that may deserve a closer look.</b><br><span class="rs-muted">You do not need to know AI or machine learning to understand the main results. Technical details are available when you want to explore further.</span></div>',unsafe_allow_html=True)
    st.caption('For the clearest movement analysis, start with a steady 5–15 second traffic video.')

elif page=='Project Guide':
    st.subheader('Project guide: what can I do here?')
    st.write('A short practical guide to using RoadSense. Each workspace now explains its own data and results, so you do not need to study a separate theory page first.')
    st.markdown('### Recommended workflow')
    st.markdown('1. **Upload & Analyse:** upload a clear road image or a short video. Review detections, object tracks, movement direction and image-space interaction estimates.\n2. **Research Analytics:** select a research dataset and read its purpose, units and interpretation before using the chart.\n3. **Model Performance:** compare algorithms and understand what each metric measures.\n4. **Data Warehouse:** inspect fact and dimension tables and see what questions each table can answer.\n5. **Data Lab:** upload a CSV such as US Accidents for independent cleaning and exploration.')
    st.info('RoadSense is an educational research prototype. It does not control a vehicle or provide safety-critical advice.')

elif page=='Upload & Analyse':
    st.subheader('Upload a road scene')
    st.write('Choose an image or video. RoadSense detects supported objects. Video analysis additionally estimates image-plane direction, short-horizon paths and possible pairwise path conflicts.')
    with st.expander('What this analysis does — and does not do'):
        st.markdown('- **Does:** detect objects, count classes, annotate frames and track detections across sampled video frames when the tracker can maintain identity.\n- **Does not:** infer reliable metres, calibrated TTC, lane-level intent or crash probability from an uncalibrated monocular upload.')
    mode=st.radio('Input type',['Image','Video'],horizontal=True)
    max_frames=120
    if mode=='Video': max_frames=st.slider('Frames to sample from video',20,300,120,10,help='More frames improve clip coverage but take longer to process.')
    uploaded=st.file_uploader('Choose road image/video',type=['jpg','jpeg','png','webp'] if mode=='Image' else ['mp4','avi','mov','mkv'])
    with st.expander('Optional road context'):
        x,y,z=st.columns(3); weather=x.selectbox('Weather',['Not specified','Clear','Rain','Fog','Snow']); surface=y.selectbox('Road surface',['Not specified','Dry','Wet','Damaged']); lighting=z.selectbox('Lighting',['Not specified','Daylight','Night','Dawn/Dusk'])
    if uploaded:
        if mode=='Image': st.image(uploaded,caption='Uploaded image',use_container_width=True)
        else: st.video(uploaded)
        if st.button('🔍 Analyse scene',type='primary',use_container_width=True):
            started=time.time(); prog=st.progress(0,text='Loading detection model...')
            try:
                result=analyse_image(uploaded,weights,confidence) if mode=='Image' else analyse_video(uploaded,weights,confidence,max_frames,prog)
                prog.progress(100,text='Analysis complete')
                result['visual_indicator'],result['indicator_explanation']=simple_visual_review(result['detections'],result['width'],result['height'])
                st.session_state['portal_result']=result
                save_history({'timestamp':datetime.now().isoformat(timespec='seconds'),'filename':uploaded.name,'input_type':mode,'detections_total':len(result['detections']),'unique_object_classes':len(result['counts']),'visual_interaction_indicator':result['visual_indicator'],'weather':weather,'road_surface':surface,'lighting':lighting})
                st.success(f"Completed in {time.time()-started:.1f} seconds.")
            except Exception as e: st.error(f'Analysis failed: {e}')
    result=st.session_state.get('portal_result')
    if result:
        st.divider(); st.subheader('Analysis results')
        forecast=build_collision_forecast(result)
        st.markdown('### What did RoadSense notice?')
        st.caption('A quick, plain-language reading of the uploaded scene.')
        f1,f2,f3=st.columns(3)
        f1.metric('Interaction indicator',f"{forecast['score']:.0f}/100",help='A visual interaction score based on positions and estimated movement. It is not a real-world crash probability.')
        f2.metric('Overall reading',forecast['level'])
        f3.metric('Pairs to review',len(forecast['pairs']) if not forecast['pairs'].empty else 0)
        if not forecast['pairs'].empty:
            first=forecast['pairs'].iloc[0]
            pair_a=str(first['Object A']); pair_b=str(first['Object B'])
            meaning=first.get('Interpretation',first.get('Explanation','These objects appear close in the frame.'))
            st.markdown(f'<div class="rs-result"><b>In everyday language</b><br>{pair_a} and {pair_b} are the pair to look at first. {meaning}. Their positions or estimated paths may bring them close together.</div>',unsafe_allow_html=True)
            with st.expander('See the details behind this finding'):
                st.dataframe(forecast['pairs'].head(12),use_container_width=True,hide_index=True)
        elif result['kind']=='Video':
            st.markdown('<div class="rs-result"><b>What this means</b><br>The tracked objects did not show a strong path-convergence pattern in the analysed frames. This does not confirm that the road is clear.</div>',unsafe_allow_html=True)
        else:
            st.markdown('<div class="rs-result"><b>What this means</b><br>A photo is one paused moment. It can show which objects are close, but a video is needed to understand where they are going.</div>',unsafe_allow_html=True)
        if not forecast['forecast'].empty:
            st.markdown('#### Where are the tracked objects heading?')
            st.write('Directions are described from the camera’s point of view. Open the technical details if you want to inspect the exact measurements.')
            with st.expander('View projected positions and movement details'):
                st.dataframe(forecast['forecast'],use_container_width=True,hide_index=True)
        with st.expander('How should I read this result?'):
            st.write('The interaction indicator is a visual score, not the chance of a crash. For video, the system extends recent movement in a straight line on the screen. Real traffic includes braking, turning, perspective and sudden changes, so treat the projected path as a helpful clue rather than a guarantee.')
        m1,m2,m3=st.columns(3); m1.metric('Detected instances',fmt(len(result['detections']))); m2.metric('Object classes',fmt(len(result['counts']))); m3.metric('Visual interaction',result['visual_indicator'])
        st.caption(result['indicator_explanation'])
        if result['kind']=='Image': st.image(result['annotated'],caption='Detected objects',use_container_width=True)
        else:
            st.write(f"Sampled {result['frames_processed']} frames from a {result['duration']:.1f}-second clip.")
            cols=st.columns(len(result['previews']))
            for col,frame in zip(cols,result['previews']): col.image(frame,use_container_width=True)
            st.markdown('#### Follow each road user')
            st.write('Each coloured trail follows one detected road user through the video, making it easier to see where they have been.')
            tracks=result.get('trajectories',pd.DataFrame())
            if not tracks.empty:
                track_ids=sorted(tracks.track_id.unique().tolist())
                chosen_ids=st.multiselect('Choose tracked IDs',track_ids,default=track_ids[:min(8,len(track_ids))])
                shown=tracks[tracks.track_id.isin(chosen_ids)]
                if not shown.empty:
                    st.plotly_chart(px.line(shown,x='center_x_px',y='center_y_px',color='track_id',
                                           hover_data=['frame_number','class'],markers=True,
                                           title='Observed image-plane paths (pixels; y-axis follows image coordinates)'),use_container_width=True)
                    st.caption('The chart follows positions on the screen. Camera movement or objects being hidden can affect the path.')
                # Estimate direction and short-horizon continuation from each track's observed pixel motion.
                motion=[]
                for tid,g in tracks.groupby('track_id'):
                    g=g.sort_values('frame_number')
                    if len(g)<2: continue
                    first,last=g.iloc[0],g.iloc[-1]
                    dx=float(last.center_x_px-first.center_x_px); dy=float(last.center_y_px-first.center_y_px)
                    dist=float(np.hypot(dx,dy))
                    if dist<3: direction='Nearly stationary in image'
                    elif abs(dx)>abs(dy)*1.7: direction='Image-right' if dx>0 else 'Image-left'
                    elif abs(dy)>abs(dx)*1.7: direction='Image-down' if dy>0 else 'Image-up'
                    else: direction='Diagonal: '+('right' if dx>0 else 'left')+' and '+('down' if dy>0 else 'up')
                    motion.append({'Track ID':int(tid),'Class':last['class'],'Observed direction':direction,
                                   'Pixel displacement':round(dist,1),'Frames observed':len(g)})
                if motion:
                    motion_df=pd.DataFrame(motion)
                    st.markdown('#### Which way is each object moving?')
                    st.write('Directions are described from the camera’s point of view: left, right, up or down on your screen.')
                    st.dataframe(motion_df,use_container_width=True,hide_index=True)
                    st.markdown('#### A short look ahead')
                    st.write('The dashed line extends the object’s recent movement briefly. It gives a simple idea of where it may go if it keeps moving in the same direction.')
                    horizon=0.5
                    forecasts=[]
                    fps_est=max(1.0,result['frames_processed']/max(result['duration'],0.01))
                    for tid,g in tracks.groupby('track_id'):
                        g=g.sort_values('frame_number')
                        if len(g)<2: continue
                        a0,b0=g.iloc[-2],g.iloc[-1]
                        frame_delta=max(1,int(b0.frame_number-a0.frame_number))
                        vx=(b0.center_x_px-a0.center_x_px)/frame_delta*fps_est
                        vy=(b0.center_y_px-a0.center_y_px)/frame_delta*fps_est
                        forecasts.append({'track_id':int(tid),'x_start':float(b0.center_x_px),'y_start':float(b0.center_y_px),
                                          'x_future':float(b0.center_x_px+vx*horizon),'y_future':float(b0.center_y_px+vy*horizon),
                                          'class':b0['class']})
                    if forecasts:
                        fdf=pd.DataFrame(forecasts)
                        fig=px.scatter(shown,x='center_x_px',y='center_y_px',color='track_id',hover_data=['frame_number'])
                        for _,rr in fdf.iterrows():
                            fig.add_scatter(x=[rr.x_start,rr.x_future],y=[rr.y_start,rr.y_future],mode='lines+markers',
                                            line=dict(dash='dash'),name=f"Track {rr.track_id} forecast",showlegend=False)
                        fig.update_layout(title='Observed tracks + 0.5-second constant-velocity continuation',xaxis_title='Horizontal pixels',yaxis_title='Vertical pixels')
                        fig.update_yaxes(autorange='reversed')
                        st.plotly_chart(fig,use_container_width=True)
                tp=Path(result.get('trajectory_file',''))
                if tp.exists():
                    st.download_button('Download tracked trajectory CSV',tp.read_bytes(),file_name=tp.name,mime='text/csv')
            else:
                st.info('No persistent track IDs were returned for these sampled frames. Try a clearer, longer clip with less occlusion.')
            op=Path(result['output'])
            if op.exists(): st.video(str(op))
        summary=result['counts']
        if not summary.empty:
            st.markdown('#### Object summary'); st.plotly_chart(px.bar(summary,x='Detections',y='Object',orientation='h',title='Detected objects by class'),use_container_width=True); st.dataframe(summary,use_container_width=True,hide_index=True)
        det=pd.DataFrame(result['detections'])
        if not det.empty:
            with st.expander('Detailed detections'): st.dataframe(det.drop(columns=['box'],errors='ignore'),use_container_width=True,hide_index=True)
        output=Path(result['output'])
        if output.exists(): st.download_button('⬇️ Download annotated result',output.read_bytes(),file_name=output.name,mime='video/mp4' if result['kind']=='Video' else 'image/jpeg',use_container_width=True)

elif page=='Research Analytics':
    st.subheader('Research analytics')
    st.markdown('Explore what the project learned from its driving data. Choose a topic below; each result starts with a simple explanation, with the detailed data available when you need it.')
    st.caption('The research results shown here were generated from the nuScenes mini sample included with the project.')
    choices={
      'Trajectory features':FEATURES/'object_trajectory_features.csv',
      'Dynamic road users':FEATURES/'dynamic_road_user_features.csv',
      'Object-pair risk features':FEATURES/'object_pair_risk_features.csv',
      'Future-proximity risk dataset':FEATURES/'future_pair_risk_dataset.csv',
      'Trajectory clusters':FEATURES/'trajectory_clusters.csv',
      'PCA projection':FEATURES/'trajectory_pca_2d.csv',
      'SHAP importance':RESULTS/'shap_feature_importance.csv',
      'LIME local explanation':RESULTS/'lime_local_explanation.csv',
      'Permutation importance':RESULTS/'permutation_feature_importance.csv',
      'Association rules':RESULTS/'association_rules.csv',
      'Regression metrics':RESULTS/'regression_model_metrics.csv',
      'Classification metrics':RESULTS/'model_metrics.csv',
    }
    selected=st.selectbox('Select an analysis',list(choices.keys()))
    df=csv_file(choices[selected])
    explanations={
      'Trajectory features':'One row describes an annotated object at a time point. Position and motion columns summarise observed movement across nuScenes samples. Use these to study road-user behaviour; estimates depend on annotation timing.',
      'Dynamic road users':'A filtered view of moving road users. It helps focus analysis on objects whose positions change across samples.',
      'Object-pair risk features':'Rows describe pairs of road users and their relative geometry/motion. They are inputs for studying potentially close interactions.',
      'Future-proximity risk dataset':'Each row is a pair at a current time, labelled by the minimum observed separation over a future horizon. High/Medium/Low are future-proximity proxy classes, not collision/crash labels.',
      'Trajectory clusters':'Each row is a trajectory record assigned to a cluster by an unsupervised algorithm. Cluster IDs are groups of similar feature patterns, not pre-defined driving behaviour labels.',
      'PCA projection':'Each point is a trajectory record projected onto two principal components. Nearby points have similar combinations of input features; axes are abstract components, not physical units.',
      'SHAP importance':'Mean absolute SHAP values summarise how strongly features influence model outputs on the analysed sample. They explain the trained model, not real-world causation.',
      'LIME local explanation':'A local approximation explaining one selected prediction. Contributions are specific to that example and should not be generalised to all scenes.',
      'Permutation importance':'Feature importance is estimated by shuffling one input and measuring performance degradation. Larger drops suggest the model relied more on that feature.',
      'Association rules':'Rules show item combinations that occur together. Support is overall frequency, confidence is conditional frequency, and lift compares confidence with the consequent baseline. Association is not causation.',
      'Regression metrics':'These values measure numeric prediction error. MAE is average absolute error, RMSE penalises larger errors more, and R² measures variance explained relative to a mean baseline.',
      'Classification metrics':'These metrics compare predicted risk-proxy classes with held-out reference labels. Precision, recall and F1 should be checked per class when classes are imbalanced.'
    }
    if df is not None:
        explanation_text = explanations.get(selected, "This table contains prepared research results. The rows below show the recorded measurements.")
        st.markdown(f'<div class="rs-result"><b>What you are looking at</b><br>{explanation_text}</div>',unsafe_allow_html=True)
    if df is None: st.info(f"'{choices[selected].relative_to(ROOT)}' is not available yet. Run the corresponding project analysis module first, or check that your generated files are in the expected folders.")
    else:
        st.metric('Rows available',fmt(len(df)))
        numeric=df.select_dtypes(include=np.number).columns.tolist()
        if selected in ('SHAP importance','Permutation importance') and len(df.columns)>=2:
            val=next((c for c in df.columns if 'importance' in c.lower() or 'shap' in c.lower()),numeric[-1] if numeric else None)
            key=next((c for c in df.columns if c!=val),None)
            if key and val: st.plotly_chart(px.bar(df.sort_values(val,ascending=False).head(15),x=val,y=key,orientation='h',title=selected),use_container_width=True)
        elif selected=='PCA projection' and len(numeric)>=2:
            pc=[c for c in numeric if c.lower().startswith(('pc','pca'))][:2] or numeric[:2]
            hue=next((c for c in df.columns if c not in pc and not pd.api.types.is_numeric_dtype(df[c])),None)
            st.plotly_chart(px.scatter(df.sample(min(5000,len(df)),random_state=42),x=pc[0],y=pc[1],color=hue,title='PCA projection'),use_container_width=True)
        elif selected in ('Regression metrics','Classification metrics') and len(df.columns)>=2:
            st.dataframe(df,use_container_width=True,hide_index=True)
        elif 'risk' in selected.lower() and 'risk_name' in df.columns:
            risk_counts=df['risk_name'].value_counts().rename_axis('Risk category').reset_index(name='Records')
            st.plotly_chart(px.bar(risk_counts,x='Risk category',y='Records',title='Future-proximity proxy label distribution'),use_container_width=True)
        elif numeric:
            col=st.selectbox('Numeric field to explore',numeric)
            st.plotly_chart(px.histogram(df.sample(min(10000,len(df)),random_state=42),x=col,title=f'Distribution of {col}'),use_container_width=True)
        st.dataframe(df.head(1000),use_container_width=True,hide_index=True)
        st.download_button('Download this dataset as CSV',df.to_csv(index=False).encode(),file_name=choices[selected].name,mime='text/csv')

elif page=='Model Performance':
    st.subheader('Model performance')
    st.write('Compare algorithms using held-out research data. Accuracy/F1 are classification measures; MAE/RMSE/R² are regression measures. Prefer scene-wise splits because frames from the same scene can be highly related.')
    with st.expander('What each algorithm does'):
        st.markdown('**Decision Tree / ID3-style:** splits features into branches; entropy-based trees use information gain. **Random Forest:** combines many decision trees to reduce variance. **SVM:** finds a separating boundary with a maximum margin. **KNN:** predicts from the nearest training examples. **Naive Bayes:** uses Bayes’ theorem with a conditional-independence assumption. **MLP/backpropagation:** learns layered nonlinear patterns by adjusting weights to reduce prediction error. **Regression:** predicts a continuous value such as next observed speed. **Clustering:** groups similar motion records without predefined labels.')
    files=[RESULTS/'future_proxy_scene_split_metrics.csv',RESULTS/'neural_network_metrics.csv',RESULTS/'tuning_ensemble_metrics.csv',RESULTS/'model_metrics.csv',RESULTS/'regression_model_metrics.csv']
    any_found=False
    for p in files:
        df=csv_file(p)
        if df is not None:
            any_found=True; st.markdown('#### '+p.stem.replace('_',' ').title())
            if 'regression' in p.stem:
                st.caption('Regression predicts a continuous value. Lower MAE/RMSE means smaller prediction errors; R² closer to 1 indicates better fit on this evaluation split.')
            elif 'neural' in p.stem:
                st.caption('This table evaluates the backpropagation multilayer perceptron. Compare its scores with the other classifiers using the same held-out data and target.')
            elif 'tuning' in p.stem:
                st.caption('This compares a Random Forest selected through scene-grouped cross-validation with a soft-voting ensemble. The tuning uses a reproducible bounded sample for desktop feasibility.')
            else:
                st.caption('Classification predicts a category. Accuracy is overall correctness; precision measures reliability of positive predictions; recall measures how many true positives are found; F1 balances precision and recall. For imbalanced risk classes, inspect per-class recall/F1 rather than accuracy alone.')
            st.dataframe(df,use_container_width=True,hide_index=True)
            metric_cols=[c for c in df.select_dtypes(include=np.number).columns if c.lower() in ('accuracy','f1','weighted_f1','precision','recall','r2','mae','rmse')]
            model_col=next((c for c in df.columns if 'model' in c.lower() or 'algorithm' in c.lower()),None)
            if metric_cols and model_col:
                met=st.selectbox(f'Metric for {p.stem}',metric_cols,key=p.stem)
                st.plotly_chart(px.bar(df,x=model_col,y=met,title=f'{met} by model'),use_container_width=True)
    if not any_found: st.info('Model metric CSVs are not available in reports/results yet.')
    st.caption('How to read these scores: they measure how well the models reproduce the project’s future-proximity labels. They are not measured crash-prevention rates.')
    st.caption('ROC-AUC is shown when a saved metrics file contains it. For multi-class problems, one-vs-rest weighted AUC compares class scores across thresholds. RMSE penalises large regression errors more strongly than MAE.')

elif page=='Research Experiments':
    st.subheader('Research experiments and reproducible methods')
    st.write('Run the remaining Python research workflows from the website. Each experiment writes its outputs into reports/results or the warehouse folders; long-running jobs may take several minutes.')
    st.caption('Research note: the reference labels describe future closeness between road users. They are useful for comparing methods, but are not records of actual crashes.')
    jobs={
      'Train backpropagation neural network (MLP)':'src.models.train_neural_network',
      'Hyperparameter tuning + soft-voting ensemble':'src.models.run_tuning_ensemble',
      'Mine Apriori association rules':'src.analytics.run_association_rules',
      'Run PCA dimensionality reduction':'src.analytics.run_pca',
      'Run trajectory clustering':'src.analytics.run_clustering',
      'Build data warehouse':'src.warehouse.build_warehouse',
      'Run warehouse analytics':'src.warehouse.run_warehouse_analytics',
    }
    selected_job=st.selectbox('Choose an experiment',list(jobs.keys()))
    descriptions={
      'Train backpropagation neural network (MLP)':'A multilayer perceptron learns nonlinear relationships using backpropagation. It is evaluated on held-out scenes.',
      'Hyperparameter tuning + soft-voting ensemble':'Uses GroupKFold scene-aware cross-validation to tune a Random Forest on a bounded sample, then compares it with a soft-voting ensemble of Random Forest, Extra Trees and Decision Tree. Saves both fitted models and evaluation metrics.',
      'Mine Apriori association rules':'Finds frequent combinations of road-user categories and future-proximity labels. Support, confidence and lift describe association, not causation.',
      'Run PCA dimensionality reduction':'Projects correlated motion features into fewer components while reporting explained variance.',
      'Run trajectory clustering':'Groups similar motion patterns without using risk labels as supervised targets.',
      'Build data warehouse':'Creates fact and dimension tables from the processed nuScenes annotations and pair-risk records.',
      'Run warehouse analytics':'Produces summary tables for scenes, object categories, distances and risk groups.'}
    st.info(descriptions[selected_job])
    if st.button('▶ Run selected experiment',type='primary',use_container_width=True):
        import subprocess, sys
        with st.spinner('Running '+selected_job+'...'):
            try:
                proc=subprocess.run([sys.executable,'-m',jobs[selected_job]],cwd=str(ROOT),capture_output=True,text=True,timeout=3600)
                if proc.returncode==0:
                    st.success('Experiment completed successfully.')
                    st.code((proc.stdout or 'Completed without console output')[-12000:])
                else:
                    st.error('Experiment failed. See the error below.')
                    st.code((proc.stderr or proc.stdout or 'No error details returned')[-12000:])
            except subprocess.TimeoutExpired:
                st.error('The experiment exceeded the one-hour limit. Try a smaller dataset or run the module from the project terminal.')
            except Exception as exc: st.error(f'Could not start experiment: {exc}')
    st.markdown('#### Existing experiment outputs')
    existing=sorted(RESULTS.glob('*.csv')) if RESULTS.exists() else []
    if existing:
        st.dataframe(pd.DataFrame([{'Output':f.name,'Size (KB)':round(f.stat().st_size/1024,1),'Updated':datetime.fromtimestamp(f.stat().st_mtime).strftime('%d %b %Y %H:%M')} for f in existing]),use_container_width=True,hide_index=True)

elif page=='Data Warehouse':
    st.subheader('Data warehouse explorer')
    st.write('A warehouse stores related facts and dimensions so users can ask consistent questions across scenes, objects, timestamps and risk pairs. Choose a table to inspect its grain and records.')
    db=DATA/'warehouse'/'autonomous_driving_dw.sqlite'
    if not db.exists(): st.info('Warehouse database not found. Build it with the project warehouse module first.');
    else:
        try:
            with sqlite3.connect(db) as con:
                tables=pd.read_sql_query("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name",con)['name'].tolist()
                st.success('Connected to autonomous_driving_dw.sqlite')
                table_rows=[]
                for t in tables: table_rows.append({'Table':t,'Rows':int(pd.read_sql_query(f'SELECT COUNT(*) AS n FROM "{t}"',con).iloc[0,0])})
                st.dataframe(pd.DataFrame(table_rows),use_container_width=True,hide_index=True)
                if tables:
                    chosen=st.selectbox('Preview a warehouse table',tables)
                    sample=pd.read_sql_query(f'SELECT * FROM "{chosen}" LIMIT 500',con)
                    st.caption('A row in a dimension table describes one entity. A row in a fact table describes one observation/relationship at the table’s defined grain. Foreign keys connect facts to shared dimensions for grouping and filtering.')
                    st.dataframe(sample,use_container_width=True,hide_index=True)
                    st.download_button('Download table preview CSV',sample.to_csv(index=False).encode(),file_name=f'{chosen}_preview.csv',mime='text/csv')
        except Exception as e: st.error(f'Could not read warehouse: {e}')
    st.markdown('#### Warehouse analytical exports')
    exports=sorted(WAREHOUSE_REPORTS.glob('*.csv')) if WAREHOUSE_REPORTS.exists() else []
    if exports:
        pick=st.selectbox('Choose an analytical export',[p.name for p in exports]); df=csv_file(WAREHOUSE_REPORTS/pick)
        if df is not None: st.dataframe(df.head(1000),use_container_width=True,hide_index=True); st.download_button('Download export',df.to_csv(index=False).encode(),file_name=pick,mime='text/csv')
    else: st.caption('No warehouse report exports found yet.')


elif page=='Data Lab':
    st.subheader('Data Lab — explore and prepare your own CSV')
    st.write('Upload a tabular dataset (for example, the US Accidents CSV) to inspect its structure, missing values, duplicates, numeric distributions and text fields. This module does not merge accident records with nuScenes sensor frames.')
    uploaded_csv=st.file_uploader('Upload a CSV dataset',type=['csv'],key='data_lab_csv')
    if uploaded_csv is not None:
        try:
            raw=pd.read_csv(uploaded_csv,low_memory=False)
            st.success(f'Loaded {len(raw):,} rows and {len(raw.columns):,} columns.')
            a,b,c,d=st.columns(4)
            a.metric('Rows',f'{len(raw):,}'); b.metric('Columns',f'{len(raw.columns):,}')
            bdup=int(raw.duplicated().sum()); c.metric('Duplicate rows',f'{bdup:,}')
            missing_cells=int(raw.isna().sum().sum()); d.metric('Missing cells',f'{missing_cells:,}')
            st.markdown('#### Data dictionary preview')
            schema=pd.DataFrame({'column':raw.columns,'dtype':[str(x) for x in raw.dtypes],
                                 'missing':[int(raw[c].isna().sum()) for c in raw.columns],
                                 'missing_%':[round(100*raw[c].isna().mean(),2) for c in raw.columns],
                                 'unique':[int(raw[c].nunique(dropna=True)) for c in raw.columns]})
            st.dataframe(schema,use_container_width=True,hide_index=True)
            st.markdown('#### Cleaning options')
            drop_duplicates=st.checkbox('Remove duplicate rows in analysis copy',value=True)
            fill_numeric=st.checkbox('Fill missing numeric values with column medians in analysis copy',value=False)
            clean=raw.copy()
            if drop_duplicates: clean=clean.drop_duplicates()
            if fill_numeric:
                for col in clean.select_dtypes(include=np.number).columns:
                    clean[col]=clean[col].fillna(clean[col].median())
            st.caption('Cleaning is applied to an in-memory analysis copy; your uploaded source file is not modified.')
            numeric=clean.select_dtypes(include=np.number).columns.tolist()
            if numeric:
                col=st.selectbox('Numeric variable to explore',numeric)
                left,right=st.columns(2)
                left.plotly_chart(px.histogram(clean.sample(min(15000,len(clean)),random_state=42),x=col,marginal='box',title=f'Distribution of {col}'),use_container_width=True)
                right.plotly_chart(px.box(clean.sample(min(15000,len(clean)),random_state=42),y=col,title=f'Outlier view: {col}'),use_container_width=True)
                st.dataframe(clean[numeric].describe().T,use_container_width=True)
                if len(numeric)>1:
                    corr=clean[numeric].corr(numeric_only=True)
                    st.plotly_chart(px.imshow(corr,text_auto='.2f',aspect='auto',title='Numeric feature correlation'),use_container_width=True)
            text_cols=clean.select_dtypes(include=['object','string']).columns.tolist()
            if text_cols:
                text_col=st.selectbox('Text/category column',text_cols)
                st.plotly_chart(px.bar(clean[text_col].fillna('(missing)').astype(str).value_counts().head(20).rename_axis(text_col).reset_index(name='records'),x='records',y=text_col,orientation='h',title=f'Top values in {text_col}'),use_container_width=True)
            st.markdown('#### Download cleaned analysis copy')
            st.download_button('Download cleaned CSV',clean.to_csv(index=False).encode('utf-8'),file_name=f'{Path(uploaded_csv.name).stem}_cleaned.csv',mime='text/csv')
        except Exception as exc:
            st.error(f'Could not read this CSV: {exc}')
    else:
        st.info('No CSV uploaded. You can still explore the precomputed nuScenes analysis in Research Analytics and Data Warehouse.')
        st.markdown('**US Accidents dataset note:** download the dataset separately and upload its CSV here. The project archive does not currently contain that dataset.')

elif page=='Analysis History':
    st.subheader('Upload analysis history')
    hp=HISTORY_DIR/'analysis_history.csv'; hist=csv_file(hp)
    if hist is None: st.info('No uploads analysed yet. Your completed analyses will appear here.')
    else:
        st.metric('Total analyses',fmt(len(hist)))
        st.dataframe(hist.sort_values('timestamp',ascending=False),use_container_width=True,hide_index=True)
        st.download_button('Download history CSV',hist.to_csv(index=False).encode(),file_name='roadsense_analysis_history.csv',mime='text/csv')

st.markdown('''
<div class="rs-footer">
  <span><b>RoadSense.</b> &nbsp; Driving intelligence, thoughtfully explained.</span>
  <span>JIIT Noida &nbsp;·&nbsp; DMDW Lab &nbsp;·&nbsp; Batch B8</span>
</div>
<div style="text-align:center;color:#a0a196;font-size:.68rem;margin-top:.55rem">Academic research prototype · Results are intended for analysis and learning.</div>
''',unsafe_allow_html=True)
