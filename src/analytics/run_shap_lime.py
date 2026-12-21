"""Train a scene-wise risk classifier and generate SHAP + LIME explanations.

Target: risk_name (preferred) or risk_label from future_pair_risk_dataset.csv.
The labels are future-proximity proxies, not observed crash outcomes.
"""
from pathlib import Path
import sys
import warnings
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[2]
FEATURE_DIR = ROOT / "data" / "features"
RESULT_DIR = ROOT / "reports" / "results"
MODEL_DIR = ROOT / "models"
PLOT_DIR = RESULT_DIR / "explainability_plots"

def load_data():
    path = FEATURE_DIR / "future_pair_risk_dataset.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run the future-proximity risk dataset builder first."
        )
    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    target = "risk_name" if "risk_name" in df.columns else (
        "risk_label" if "risk_label" in df.columns else None
    )
    if target is None:
        raise ValueError(f"Expected risk_name or risk_label. Found: {list(df.columns)}")

    # Exclude target fields, future outcome distance and identity columns.
    excluded = {
        target, "risk_name", "risk_label", "future_min_distance_m",
        "scene_token", "sample_token", "object_1", "object_2"
    }
    feature_cols = [c for c in df.columns if c not in excluded]
    X = df[feature_cols].copy()
    y = df[target].fillna("unknown").astype(str)
    X = pd.get_dummies(X, dummy_na=True)
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.loc[:, X.notna().any(axis=0)]
    if X.empty:
        raise ValueError("No usable input features remain after excluding leakage columns.")
    return df, X, y, target

def normalize_shap_values(values, n_features, n_classes):
    """Convert SHAP outputs across versions into (rows, features, classes)."""
    if isinstance(values, list):
        # Older SHAP versions: one (rows, features) array per class.
        return np.stack([np.asarray(v) for v in values], axis=-1)
    arr = np.asarray(values)
    if arr.ndim == 2:
        return arr[:, :, np.newaxis]
    if arr.ndim == 3:
        # Common forms: (rows, features, classes) or (classes, rows, features).
        if arr.shape[1] == n_features:
            return arr
        if arr.shape[0] == n_classes and arr.shape[2] == n_features:
            return np.transpose(arr, (1, 2, 0))
        if arr.shape[0] == n_features and arr.shape[1] != n_features:
            return np.transpose(arr, (1, 0, 2))
    raise ValueError(f"Unsupported SHAP output shape: {arr.shape}")

def main():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    # Optional dependencies are checked with actionable install guidance.
    try:
        import shap
    except ImportError:
        raise SystemExit(
            "SHAP is not installed. Run: python -m pip install shap"
        )
    try:
        from lime.lime_tabular import LimeTabularExplainer
    except ImportError:
        raise SystemExit(
            "LIME is not installed. Run: python -m pip install lime"
        )

    df, X, y, target = load_data()
    encoder = LabelEncoder()
    y_enc = encoder.fit_transform(y)
    if len(encoder.classes_) < 2:
        raise ValueError("At least two risk classes are required.")

    if "scene_token" in df.columns and df["scene_token"].nunique() >= 2:
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
        train_idx, test_idx = next(
            splitter.split(X, y_enc, groups=df["scene_token"])
        )
    else:
        train_idx, test_idx = train_test_split(
            np.arange(len(df)), test_size=0.3, random_state=42, stratify=y_enc
        )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_train = y_enc[train_idx]
    y_test = y_enc[test_idx]

    imputer = SimpleImputer(strategy="median")
    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp = imputer.transform(X_test)

    model = RandomForestClassifier(
        n_estimators=160,
        random_state=42,
        class_weight="balanced_subsample",
        n_jobs=-1,
    )
    model.fit(X_train_imp, y_train)
    pred = model.predict(X_test_imp)
    print(f"Target: {target}")
    print(f"Scene-wise test accuracy: {accuracy_score(y_test, pred):.4f}")
    print(f"Scene-wise weighted F1: {f1_score(y_test, pred, average='weighted'):.4f}")

    # Save reusable model bundle.
    joblib.dump({
        "imputer": imputer,
        "model": model,
        "feature_columns": list(X.columns),
        "label_classes": list(encoder.classes_),
    }, MODEL_DIR / "shap_lime_risk_model.joblib")

    # ----- SHAP global explanation -----
    rng = np.random.RandomState(42)
    shap_n = min(1000, len(X_test_imp))
    shap_idx = rng.choice(len(X_test_imp), shap_n, replace=False)
    X_shap = X_test_imp[shap_idx]

    explainer = shap.TreeExplainer(model)
    shap_values_raw = explainer.shap_values(X_shap)
    shap_values = normalize_shap_values(
        shap_values_raw, X.shape[1], len(encoder.classes_)
    )
    # Mean absolute contribution across rows and classes.
    global_importance = np.mean(np.abs(shap_values), axis=(0, 2))
    shap_table = pd.DataFrame({
        "feature": list(X.columns),
        "mean_abs_shap": global_importance,
    }).sort_values("mean_abs_shap", ascending=False)
    shap_table.to_csv(RESULT_DIR / "shap_feature_importance.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Use a class-specific beeswarm/summary plot for broad compatibility.
    class_to_plot = min(1, shap_values.shape[2] - 1)
    try:
        shap.summary_plot(
            shap_values[:, :, class_to_plot],
            X_shap,
            feature_names=list(X.columns),
            show=False,
            max_display=20,
        )
        plt.tight_layout()
        plt.savefig(PLOT_DIR / "shap_summary.png", dpi=160, bbox_inches="tight")
        plt.close()
    except Exception as exc:
        warnings.warn(f"Could not create SHAP summary plot: {exc}")

    # ----- LIME local explanation -----
    lime_n = min(5000, len(X_train_imp))
    lime_background_idx = rng.choice(len(X_train_imp), lime_n, replace=False)
    lime_background = X_train_imp[lime_background_idx]

    lime_explainer = LimeTabularExplainer(
        training_data=lime_background,
        feature_names=list(X.columns),
        class_names=[str(c) for c in encoder.classes_],
        mode="classification",
        discretize_continuous=True,
        random_state=42,
    )
    # Explain one held-out test example.
    row_idx = 0
    instance = X_test_imp[row_idx]
    lime_exp = lime_explainer.explain_instance(
        data_row=instance,
        predict_fn=model.predict_proba,
        num_features=min(15, X.shape[1]),
        top_labels=1,
        num_samples=2500,
    )
    predicted_class = int(model.predict(instance.reshape(1, -1))[0])
    lime_exp.save_to_file(str(PLOT_DIR / "lime_local_explanation.html"))
    local_rows = lime_exp.as_list(label=predicted_class)
    lime_table = pd.DataFrame(local_rows, columns=["feature_condition", "lime_weight"])
    lime_table.to_csv(RESULT_DIR / "lime_local_explanation.csv", index=False)

    print("\nTop 15 global SHAP features:")
    print(shap_table.head(15).to_string(index=False))
    print(f"\nSHAP table saved: {RESULT_DIR / 'shap_feature_importance.csv'}")
    print(f"SHAP plot saved: {PLOT_DIR / 'shap_summary.png'}")
    print(f"LIME table saved: {RESULT_DIR / 'lime_local_explanation.csv'}")
    print(f"LIME interactive HTML saved: {PLOT_DIR / 'lime_local_explanation.html'}")
    print(f"Explained test record predicted class: {encoder.classes_[predicted_class]}")
    print("\nNote: SHAP/LIME explain this trained proxy-risk model, not real crash causation.")

if __name__ == "__main__":
    main()
