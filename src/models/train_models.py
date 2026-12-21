"""
Train baseline models to predict FUTURE pair proximity from current features.

Evaluation is split by scene (GroupShuffleSplit), so frames from a scene do not
appear in both train and test. The target is a future-proximity proxy, not
observed crash labels or calibrated collision probability.
"""
import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, confusion_matrix
)
from config import FEATURES, MODELS, RESULTS, FIGURES

NUMERIC = [
    "distance_now_m", "relative_dx", "relative_dy",
    "relative_vx", "relative_vy", "closing_speed_mps", "ttc_now_s",
    "length_1", "width_1", "length_2", "width_2"
]
CATEGORICAL = ["category_1", "category_2"]
LABEL_NAMES = ["Low", "Medium", "High"]

def choose_scene_split(X, y, groups):
    # Try several deterministic scene-level splits to retain class coverage.
    splitter = GroupShuffleSplit(n_splits=40, test_size=0.25, random_state=42)
    all_classes = set(y.unique())
    fallback = None
    for train_idx, test_idx in splitter.split(X, y, groups):
        train_classes = set(y.iloc[train_idx].unique())
        test_classes = set(y.iloc[test_idx].unique())
        if fallback is None:
            fallback = (train_idx, test_idx)
        if train_classes == all_classes and test_classes == all_classes:
            return train_idx, test_idx
    if fallback is None:
        raise RuntimeError("Could not create a scene-wise train/test split.")
    print("WARNING: At least one class is absent from one side of the scene-wise split.")

def main():
    path = FEATURES / "future_pair_risk_dataset.csv"
    if not path.exists():
        raise FileNotFoundError(
            "First run: python -m src.features.build_future_risk_dataset"
        )
    df = pd.read_csv(path)
    if df.empty or df["risk_label"].nunique() < 2:
        raise ValueError("Not enough labelled examples/classes to train.")

    # Deliberately exclude future_min_distance_m and risk_name/risk_label.
    X = df[NUMERIC + CATEGORICAL].copy()
    y = df["risk_label"].astype(int)
    groups = df["scene_token"]
    train_idx, test_idx = choose_scene_split(X, y, groups)
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    prep = ColumnTransformer([
        ("numeric", numeric_pipe, NUMERIC),
        ("categorical", categorical_pipe, CATEGORICAL)
    ], sparse_threshold=0)

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=250, class_weight="balanced_subsample",
            random_state=42, n_jobs=-1
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=12, min_samples_leaf=5,
            class_weight="balanced", random_state=42
        ),
        "KNN": KNeighborsClassifier(n_neighbors=7, weights="distance"),
        "SVM": SVC(class_weight="balanced", random_state=42),
        "Naive Bayes": GaussianNB()
    }

    rows = []
    for name, estimator in models.items():
        pipe = Pipeline([("preprocess", prep), ("model", estimator)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, pred, average="weighted", zero_division=0
        )
        rows.append({
            "model": name,
            "accuracy": accuracy_score(y_test, pred),
            "precision_weighted": precision,
            "recall_weighted": recall,
            "f1_weighted": f1,
            "train_rows": X_train.shape[0],
            "test_rows": X_test.shape[0],
            "train_scene_count": groups.iloc[train_idx].nunique(),
            "test_scene_count": groups.iloc[test_idx].nunique()
        })
        safe_name = name.lower().replace(" ", "_")
        joblib.dump(pipe, MODELS / f"{safe_name}_future_proxy.joblib")
        print(f"\n===== {name} =====")
        print(classification_report(
            y_test, pred, labels=[0, 1, 2],
            target_names=LABEL_NAMES, zero_division=0
        ))
        print("Confusion matrix (rows=true, columns=predicted):")
        print(confusion_matrix(y_test, pred, labels=[0, 1, 2]))

    metrics = pd.DataFrame(rows).sort_values("f1_weighted", ascending=False)
    metrics.to_csv(RESULTS / "future_proxy_scene_split_metrics.csv", index=False)
    print("\nSCENE-WISE MODEL COMPARISON")
    print(metrics.to_string(index=False))
    print("\nInterpretation: scores measure prediction of future proximity proxy labels,")
    print("not real-world crash prediction. Only whole scenes were held out.")

if __name__ == "__main__":
    main()
