ROAD SENSE AI — PROJECT GUIDE AND RUNBOOK
========================================

PROJECT PURPOSE
RoadSense AI is an academic prototype for autonomous-driving scene understanding,
data mining, trajectory analysis, future-proximity risk modelling and explainable analytics.
It is not a production autonomous-driving stack and must not control a vehicle.

START THE WEBSITE (WINDOWS)
1. Install Python 3.11 and ensure "Add Python to PATH" is selected.
2. Double-click Start_RoadSense_AI.bat.
3. Wait for dependency checks and open http://localhost:8501.
4. Keep the terminal window open while using the website.
No virtual environment is required by this project setup.

WEBSITE WORKSPACES
- Home: project overview and current dataset counts.
- Learn the System: beginner explanations of sensors, fusion, tracking, trajectories,
  risk/TTC, ML, clustering, PCA, association rules, SHAP/LIME and warehouse schemas.
- Upload & Analyse: image/video detection. Video mode uses YOLO + ByteTrack where IDs
  can be maintained; the plotted paths are image-plane pixel coordinates.
- Research Analytics: explore precomputed nuScenes mini research outputs.
- Model Performance: classification/regression/neural-network metrics where present.
- Data Warehouse: browse SQLite warehouse tables and SQL analytical exports.
- Data Lab: upload a CSV such as US Accidents to inspect data quality, missing values,
  duplicates, distributions, correlations and categorical/text fields. Cleaning is an
  in-memory copy; download it to retain changes.

RESEARCH COMMANDS (RUN FROM PROJECT ROOT)
Build the future-proximity labels (if required):
  python -m src.features.build_future_risk_dataset

Train baseline classifiers:
  python -m src.models.train_models

Train the backpropagation neural network:
  python -m src.models.train_neural_network

Run Python Apriori association mining (R IS NOT USED):
  python -m src.analytics.run_association_rules

Run the other existing analytics:
  python -m src.analytics.run_clustering
  python -m src.analytics.run_pca
  python -m src.analytics.run_shap_lime

Build and query the warehouse:
  python -m src.warehouse.build_warehouse
  python -m src.warehouse.run_warehouse_analytics

OPTIONAL FASTAPI SERVICE
Double-click Run_RoadSense_API.bat.
- Health: http://127.0.0.1:8000/health
- Interactive API docs: http://127.0.0.1:8000/docs
- Image detection endpoint: POST /detect/image
The API is optional; the unified Streamlit website is the primary interface.

DATASET NOTES AND LIMITATIONS
1. nuScenes mini is the primary autonomous-driving sensor dataset. This archive contains
   its processed annotations/features and trained models; it may not contain the full raw
   nuScenes sensor payload. Camera/LiDAR/radar experiments require the corresponding raw
   sensor files, timestamps and calibration to be aligned.
2. The current future-risk target is a future-proximity proxy derived from later observed
   pair distance. It is NOT an observed crash label, a calibrated collision probability,
   or proof of collision.
3. YOLO detections on arbitrary uploads are pretrained COCO object detections. They are
   not the nuScenes research model and are not automatically passed into that model.
4. ByteTrack IDs may be interrupted by occlusion, missed detections, camera cuts or large
   gaps between sampled frames. Pixel-space trails are not metric ground-plane trajectories.
5. Reliable real-world distance/TTC requires camera calibration/depth or aligned 3D sensor
   data. Do not interpret image-space distance as metres.
6. US Accidents is a separate tabular dataset. It is not synchronised with nuScenes scenes.
   The archive does not currently include the US Accidents source CSV; upload it in Data Lab.
7. Python Apriori is used for association mining; no R or RStudio is required.
8. The neural-network script uses an MLPClassifier trained with backpropagation on the
   same future-proximity proxy target and scene-wise split. Metrics should be compared
   cautiously because the dataset is a limited mini subset.
9. SHAP/LIME explain model behaviour; they do not establish real-world causal explanations.

WHAT IS INCLUDED / WHAT NEEDS SOURCE DATA
Included: nuScenes processed annotation and feature tables, model files, SHAP/LIME results,
PCA/clustering outputs, SQLite warehouse and Streamlit portal.
Needs additional source data or validation: full raw nuScenes sensor stream for actual
camera-LiDAR-radar fusion experiments; US Accidents CSV for accident-specific analysis;
calibrated camera/depth/3D data for metric collision geometry and TTC; broader datasets
for robust external validation.

TROUBLESHOOTING
- If Python is not found, install Python 3.11 and enable PATH.
- If packages fail, run: python -m pip install -r requirements.txt
- If port 8501 is occupied, close another RoadSense terminal before relaunching.
- If YOLO weights are absent, the first upload may download yolo11n.pt; internet is needed.
- If a dataset file is missing, use the Data Lab upload or restore the corresponding file.


LATEST UPDATE: Upload & Analyse now includes per-track image-plane movement direction and a 0.5-second constant-velocity path continuation for videos. These are visual pixel-space estimates, not metric trajectory or calibrated collision predictions. Research Analytics, Model Performance and Data Warehouse pages include explanations of what their records and metrics represent. Project Guide is now a short practical workflow page.

LATEST WEBSITE POLISH + RESEARCH COMPLETION UPDATE
- Refined the Streamlit visual design: improved hero banner, metric cards, buttons, sidebar and expanders.
- Explained the YOLO model selector: YOLO11n is the recommended newer Nano model; YOLOv8n is an earlier Nano alternative. The n suffix means Nano. GPU mode is used only when CUDA is available.
- Added a Research Experiments workspace to run the Python MLP/backpropagation, Apriori association mining, PCA, clustering and warehouse workflows from the website.
- Added scene-aware GroupKFold hyperparameter tuning and a soft-voting ensemble experiment (Random Forest + Extra Trees + Decision Tree). It writes tuning_ensemble_metrics.csv and saves both fitted models.
- Expanded the Model Performance page with plain-language explanations of Decision Tree/ID3-style splitting, Random Forest, SVM, KNN, Naive Bayes, MLP, regression and clustering.
- The tuning/ensemble experiment uses a reproducible maximum 30,000-row sample for practical laptop execution; it holds out entire scenes and reports its sample size.
- All classification/risk labels remain future-proximity proxies, not actual crash outcomes. Upload video motion forecasts remain pixel-space constant-velocity illustrations, not calibrated physical trajectories or collision probabilities.
\n\nLATEST UI UPDATE — HUMAN-FRIENDLY EXPERIENCE\n- Refined dashboard styling, cards, spacing and upload controls.\n- Rewrote the home page around simple user tasks and everyday language.\n- Upload results now lead with a plain-language scene summary; detailed pair tables and projected measurements are tucked into expandable sections.\n- Replaced repeated warning banners with short contextual research notes.\n- Research Analytics now introduces the meaning of each selected result before the technical data.\n