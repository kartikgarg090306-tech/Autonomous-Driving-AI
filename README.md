<<<<<<< HEAD
# Autonomous-Driving-AI
End-to-end autonomous driving AI and RoadSense analytics suite featuring nuScenes data warehousing, trajectory and pair-risk ML models, SHAP/LIME explainability, YOLO11 perception, and interactive dashboards.
=======
# Multimodal AI for Autonomous Driving Intelligence, Risk Prediction and Decision Analytics

## Dataset
Use your existing nuScenes mini extraction. Expected path:
`data/raw/nuscenes/{maps,samples,sweeps,v1.0-mini}`.
Do not put only the `.tar` archive there; extract it first.

Optional US Accidents CSVs go in `data/raw/us_accidents/`. Analyse them separately; they are not synchronized with nuScenes sensors.

## Run in VS Code PowerShell (system Python; no virtual environment)
From this project folder:
```powershell
python -m pip install -r requirements.txt
python -m src.data.extract_nuscenes
python -m src.features.build_features
python -m src.models.train_models
streamlit run dashboard/app.py
```

## Outputs
- processed annotations and sensor metadata
- object trajectory features
- same-sample nearby-object pair features and heuristic risk labels
- baseline ML metrics and saved models
- Streamlit dashboard

## Methodology cautions
Finite-difference annotation speeds are estimates, not ground truth. Pair distances compare annotated object centers within the same sample. TTC uses relative radial closing speed when available. Low/Medium/High labels are transparent heuristic proxies, not observed collision outcomes or calibrated crash probabilities. US Accidents remains a separate tabular dataset. The starter pipeline is an integrated baseline, not a production autonomous-driving stack.
>>>>>>> 0f55504f (Initial commit: Autonomous Driving AI & RoadSense suite)
