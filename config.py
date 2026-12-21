from pathlib import Path
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
NUSCENES = DATA / "raw" / "nuscenes"
VERSION = "v1.0-mini"
PROCESSED = DATA / "processed"
FEATURES = DATA / "features"
MODELS = ROOT / "models"
RESULTS = ROOT / "reports" / "results"
FIGURES = ROOT / "reports" / "figures"
for p in [PROCESSED, FEATURES, MODELS, RESULTS, FIGURES]:
    p.mkdir(parents=True, exist_ok=True)
