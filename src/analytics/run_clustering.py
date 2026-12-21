"""Cluster road-user motion patterns using the project's trajectory features."""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[2]
FEATURE_DIR = ROOT / "data" / "features"
RESULT_DIR = ROOT / "reports" / "results"
MODEL_DIR = ROOT / "models"

def find_input():
    names = ["object_trajectory_features.csv", "multi_object_trajectory_features.csv",
             "dynamic_road_user_features.csv"]
    for name in names:
        p = FEATURE_DIR / name
        if p.exists():
            print(f"Using trajectory file: {p.name}")
            return p
    raise FileNotFoundError(f"No trajectory feature CSV found in {FEATURE_DIR}")

def main():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(find_input())
    df.columns = [str(c).strip().lower() for c in df.columns]

    aliases = {
        "speed": "speed_est", "velocity_x": "vx_est", "velocity_y": "vy_est",
        "acceleration": "accel_est", "delta_time": "dt"
    }
    for old, new in aliases.items():
        if new not in df.columns and old in df.columns:
            df.rename(columns={old: new}, inplace=True)

    candidates = ["speed_est", "vx_est", "vy_est", "accel_est", "dt"]
    features = [c for c in candidates if c in df.columns]
    if len(features) < 2:
        raise ValueError(f"Need at least two motion columns. Found: {list(df.columns)}")

    X = df[features].replace([np.inf, -np.inf], np.nan)
    imputer = SimpleImputer(strategy="median")
    X_imp = imputer.fit_transform(X)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imp)

    # Keep the sample bounded so clustering remains practical on a laptop.
    rng = np.random.RandomState(42)
    sample_idx = rng.choice(len(X_scaled), min(12000, len(X_scaled)), replace=False)
    sample = X_scaled[sample_idx]
    max_k = min(5, max(2, len(sample) - 1))
    best_k, best_score = 3, None
    for k in range(2, max_k + 1):
        labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(sample)
        if len(np.unique(labels)) > 1:
            score = silhouette_score(sample, labels)
            if best_score is None or score > best_score:
                best_k, best_score = k, score

    model = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    labels_all = model.fit_predict(X_scaled)
    out = df.copy()
    out["motion_cluster"] = labels_all
    out.to_csv(FEATURE_DIR / "trajectory_clusters.csv", index=False)

    summary = out.groupby("motion_cluster")[features].agg(["count", "mean", "median"]).round(4)
    summary.to_csv(RESULT_DIR / "clustering_summary.csv")
    joblib.dump({"imputer": imputer, "scaler": scaler, "model": model, "features": features},
                MODEL_DIR / "trajectory_kmeans.joblib")
    print(f"Rows clustered: {len(out)} | Features: {features} | Clusters: {best_k}")
    if best_score is not None:
        print(f"Sample silhouette score: {best_score:.4f}")
    print(f"Saved: {FEATURE_DIR / 'trajectory_clusters.csv'}")
    print(f"Saved: {RESULT_DIR / 'clustering_summary.csv'}")

if __name__ == "__main__":
    main()
