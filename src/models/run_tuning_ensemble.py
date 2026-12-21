"""Scene-aware hyperparameter tuning and ensemble experiment.
Uses a bounded sample for practical desktop execution. Target is a future-proximity
proxy label, not an observed collision/crash outcome.
Run: python -m src.models.run_tuning_ensemble
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, VotingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
from config import FEATURES, MODELS, RESULTS

NUMERIC = ["distance_now_m", "relative_dx", "relative_dy", "relative_vx", "relative_vy",
           "closing_speed_mps", "ttc_now_s", "length_1", "width_1", "length_2", "width_2"]
CATEGORICAL = ["category_1", "category_2"]

def main():
    path = FEATURES / "future_pair_risk_dataset.csv"
    if not path.exists():
        raise FileNotFoundError("Build the future risk dataset first: python -m src.features.build_future_risk_dataset")
    df = pd.read_csv(path)
    needed = NUMERIC + CATEGORICAL + ["risk_label", "scene_token"]
    df = df.dropna(subset=["risk_label", "scene_token"])
    if len(df) > 30000:
        # Fixed seed keeps this experiment reproducible and manageable on a laptop.
        df = df.sample(30000, random_state=42).reset_index(drop=True)
    X, y, groups = df[NUMERIC + CATEGORICAL], df["risk_label"].astype(int), df["scene_token"]
    splitter = GroupShuffleSplit(n_splits=30, test_size=.25, random_state=42)
    train_idx = test_idx = None
    for tr, te in splitter.split(X, y, groups):
        if y.iloc[tr].nunique() == y.nunique() and y.iloc[te].nunique() == y.nunique():
            train_idx, test_idx = tr, te
            break
    if train_idx is None:
        raise RuntimeError("Could not find a scene-wise split containing all classes. Try a larger sample.")
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                           ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL)
    ])
    base = Pipeline([("prep", prep), ("model", RandomForestClassifier(random_state=42, n_jobs=-1,
                       class_weight="balanced_subsample"))])
    search = RandomizedSearchCV(
        base,
        {"model__n_estimators": [100, 160], "model__max_depth": [None, 12, 20],
         "model__min_samples_leaf": [1, 3, 5], "model__max_features": ["sqrt", .7]},
        n_iter=6, scoring="f1_weighted", cv=GroupKFold(n_splits=3),
        random_state=42, n_jobs=1, refit=True, verbose=1
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search.fit(X.iloc[train_idx], y.iloc[train_idx], groups=groups.iloc[train_idx])
    tuned = search.best_estimator_
    pred = tuned.predict(X.iloc[test_idx])
    rows = [{"experiment": "Tuned Random Forest", "accuracy": accuracy_score(y.iloc[test_idx], pred),
             "precision_weighted": precision_recall_fscore_support(y.iloc[test_idx], pred, average="weighted", zero_division=0)[0],
             "recall_weighted": precision_recall_fscore_support(y.iloc[test_idx], pred, average="weighted", zero_division=0)[1],
             "f1_weighted": precision_recall_fscore_support(y.iloc[test_idx], pred, average="weighted", zero_division=0)[2],
             "best_cv_f1_weighted": search.best_score_, "best_parameters": str(search.best_params_),
             "sample_rows": len(df), "train_scenes": groups.iloc[train_idx].nunique(), "test_scenes": groups.iloc[test_idx].nunique()}]
    # A soft-voting ensemble combines diverse tree learners on the same scene split.
    ensemble = Pipeline([("prep", prep), ("model", VotingClassifier(estimators=[
        ("rf", RandomForestClassifier(n_estimators=140, max_depth=16, class_weight="balanced_subsample", n_jobs=-1, random_state=42)),
        ("extra", ExtraTreesClassifier(n_estimators=140, max_depth=16, class_weight="balanced", n_jobs=-1, random_state=42)),
        ("tree", DecisionTreeClassifier(max_depth=12, class_weight="balanced", random_state=42))
    ], voting="soft", weights=[2, 2, 1], n_jobs=1))])
    ensemble.fit(X.iloc[train_idx], y.iloc[train_idx])
    ep = ensemble.predict(X.iloc[test_idx])
    pr, re, f1, _ = precision_recall_fscore_support(y.iloc[test_idx], ep, average="weighted", zero_division=0)
    rows.append({"experiment": "Soft Voting Tree Ensemble", "accuracy": accuracy_score(y.iloc[test_idx], ep),
                 "precision_weighted": pr, "recall_weighted": re, "f1_weighted": f1,
                 "best_cv_f1_weighted": np.nan, "best_parameters": "RF + ExtraTrees + DecisionTree; soft voting",
                 "sample_rows": len(df), "train_scenes": groups.iloc[train_idx].nunique(), "test_scenes": groups.iloc[test_idx].nunique()})
    RESULTS.mkdir(parents=True, exist_ok=True); MODELS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / "tuning_ensemble_metrics.csv", index=False)
    joblib.dump(tuned, MODELS / "tuned_random_forest_future_proxy.joblib")
    joblib.dump(ensemble, MODELS / "soft_voting_ensemble_future_proxy.joblib")
    (RESULTS / "tuning_best_parameters.txt").write_text(str(search.best_params_), encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nTUNED RANDOM FOREST CLASSIFICATION REPORT")
    print(classification_report(y.iloc[test_idx], pred, zero_division=0))
    print("\nAll scores concern future-proximity proxy labels, not observed crashes.")

if __name__ == "__main__":
    main()
