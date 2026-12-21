"""PCA dimensionality reduction for nuScenes trajectory motion features."""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
FEATURE_DIR = ROOT / "data" / "features"
RESULT_DIR = ROOT / "reports" / "results"
MODEL_DIR = ROOT / "models"

def main():
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    candidates = [
        FEATURE_DIR / "object_trajectory_features.csv",
        FEATURE_DIR / "multi_object_trajectory_features.csv",
        FEATURE_DIR / "dynamic_road_user_features.csv",
    ]
    source = next((p for p in candidates if p.exists()), None)
    if source is None:
        raise FileNotFoundError(f"No trajectory feature CSV found in {FEATURE_DIR}")

    df = pd.read_csv(source)
    df.columns = [str(c).strip().lower() for c in df.columns]
    aliases = {"speed": "speed_est", "velocity_x": "vx_est",
               "velocity_y": "vy_est", "acceleration": "accel_est",
               "delta_time": "dt"}
    for old, new in aliases.items():
        if new not in df.columns and old in df.columns:
            df.rename(columns={old: new}, inplace=True)

    features = [c for c in ["speed_est", "vx_est", "vy_est", "accel_est", "dt", "x", "y"]
                if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    if len(features) < 2:
        raise ValueError(f"PCA needs at least two numeric motion features. Found: {features}")

    X = df[features].replace([np.inf, -np.inf], np.nan)
    imputer = SimpleImputer(strategy="median")
    X_imp = imputer.fit_transform(X)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imp)

    # Keep the first two components for visualization and report explained variance.
    pca = PCA(n_components=2, random_state=42)
    transformed = pca.fit_transform(X_scaled)

    output = pd.DataFrame({
        "PCA1": transformed[:, 0],
        "PCA2": transformed[:, 1],
    })
    for col in ["instance_token", "category", "timestamp"]:
        if col in df.columns:
            output[col] = df[col].values
    if "motion_cluster" in df.columns:
        output["motion_cluster"] = df["motion_cluster"].values
    output.to_csv(FEATURE_DIR / "trajectory_pca_2d.csv", index=False)

    variance = pd.DataFrame({
        "component": ["PCA1", "PCA2"],
        "explained_variance_ratio": pca.explained_variance_ratio_,
        "cumulative_explained_variance": np.cumsum(pca.explained_variance_ratio_),
    })
    variance.to_csv(RESULT_DIR / "pca_explained_variance.csv", index=False)

    joblib.dump({
        "imputer": imputer,
        "scaler": scaler,
        "pca": pca,
        "features": features,
    }, MODEL_DIR / "trajectory_pca.joblib")

    print(f"Input: {source.name}")
    print(f"Rows processed: {len(df):,}")
    print(f"Features used: {features}")
    print(f"PCA1 variance: {pca.explained_variance_ratio_[0]:.4f}")
    print(f"PCA2 variance: {pca.explained_variance_ratio_[1]:.4f}")
    print(f"Total variance retained by 2 components: {pca.explained_variance_ratio_.sum():.4f}")
    print(f"Saved: {FEATURE_DIR / 'trajectory_pca_2d.csv'}")
    print(f"Saved: {RESULT_DIR / 'pca_explained_variance.csv'}")

if __name__ == "__main__":
    main()
