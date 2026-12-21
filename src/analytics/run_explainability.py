"""Permutation-importance explanation for the future-proximity risk classifier."""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[2]
FEATURE_DIR = ROOT / "data" / "features"
RESULT_DIR = ROOT / "reports" / "results"
MODEL_DIR = ROOT / "models"

def main():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = FEATURE_DIR / "future_pair_risk_dataset.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run the future risk dataset builder first.")
    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]

    # Prefer readable class names in this project's actual schema.
    target = "risk_name" if "risk_name" in df.columns else (
        "risk_label" if "risk_label" in df.columns else
        next((c for c in ["risk_level", "future_risk_level", "risk_class", "label"] if c in df.columns), None)
    )
    if target is None:
        raise ValueError(f"Could not find risk target. Available columns: {list(df.columns)}")

    # Exclude numeric label code and future outcome distance to prevent leakage.
    forbidden = {
        target, "risk_label", "risk_name", "future_min_distance_m",
        "scene_token", "sample_token", "object_1", "object_2"
    }
    feature_cols = [c for c in df.columns if c not in forbidden]
    X = df[feature_cols].copy()
    y = df[target].fillna("unknown").astype(str)

    # Encode categorical feature columns; preserve numeric predictors.
    X = pd.get_dummies(X, dummy_na=True)
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.loc[:, X.notna().any(axis=0)]
    if X.shape[1] == 0:
        raise ValueError("No usable predictor columns remain after excluding target/leakage columns.")

    encoder = LabelEncoder()
    y_enc = encoder.fit_transform(y)
    if len(encoder.classes_) < 2:
        raise ValueError(f"Need at least two risk classes; found {list(encoder.classes_)}")

    if "scene_token" in df.columns and df["scene_token"].nunique() >= 2:
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
        train_idx, test_idx = next(splitter.split(X, y_enc, groups=df["scene_token"]))
    else:
        train_idx, test_idx = train_test_split(np.arange(len(df)), test_size=0.3,
                                               random_state=42, stratify=y_enc)
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y_enc[train_idx], y_enc[test_idx]

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=160, random_state=42,
            class_weight="balanced_subsample", n_jobs=-1
        ))
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print(f"Target column: {target}")
    print(f"Accuracy: {accuracy_score(y_test, pred):.4f}")
    print(f"Weighted F1: {f1_score(y_test, pred, average='weighted'):.4f}")

    # A bounded test sample keeps permutation importance practical.
    n = min(3000, len(X_test))
    result = permutation_importance(
        model, X_test.iloc[:n], y_test[:n], n_repeats=4,
        random_state=42, scoring="f1_weighted", n_jobs=-1
    )
    importance = pd.DataFrame({
        "feature": X.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std
    }).sort_values("importance_mean", ascending=False)
    out = RESULT_DIR / "permutation_feature_importance.csv"
    importance.to_csv(out, index=False)
    joblib.dump({
        "pipeline": model,
        "feature_columns": list(X.columns),
        "label_classes": list(encoder.classes_)
    }, MODEL_DIR / "explainability_risk_model.joblib")

    print("\\nTop 15 influential features:")
    print(importance.head(15).to_string(index=False))
    print(f"\\nSaved: {out}")
    print("Method: permutation importance (model-agnostic), not SHAP/LIME.")
    print("The target is future proximity risk, not an observed crash outcome.")

if __name__ == "__main__":
    main()
