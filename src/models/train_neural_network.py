"""Train a backpropagation neural network on nuScenes future-proximity proxy labels.
Run: python -m src.models.train_neural_network
"""
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, label_binarize
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from config import FEATURES, MODELS, RESULTS

NUMERIC = ["distance_now_m","relative_dx","relative_dy","relative_vx","relative_vy",
           "closing_speed_mps","ttc_now_s","length_1","width_1","length_2","width_2"]
CATEGORICAL = ["category_1","category_2"]

def main():
    df = pd.read_csv(FEATURES/"future_pair_risk_dataset.csv")
    X = df[NUMERIC+CATEGORICAL]
    y = df["risk_label"].astype(int)
    groups = df["scene_token"]
    splitter = GroupShuffleSplit(n_splits=40,test_size=.25,random_state=42)
    train_idx=test_idx=None
    for tr,te in splitter.split(X,y,groups):
        if set(y.iloc[tr].unique())==set(y.unique()) and set(y.iloc[te].unique())==set(y.unique()):
            train_idx,test_idx=tr,te; break
    if train_idx is None: raise RuntimeError("Could not create a scene-wise split containing all classes.")
    prep=ColumnTransformer([
      ("num",Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())]),NUMERIC),
      ("cat",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))]),CATEGORICAL)
    ])
    pipe=Pipeline([("prep",prep),("mlp",MLPClassifier(hidden_layer_sizes=(64,32),activation="relu",
             solver="adam",alpha=.001,batch_size=256,learning_rate_init=.001,
             max_iter=250,early_stopping=True,random_state=42))])
    pipe.fit(X.iloc[train_idx],y.iloc[train_idx])
    pred=pipe.predict(X.iloc[test_idx]); prob=pipe.predict_proba(X.iloc[test_idx])
    pr,re,f1,_=precision_recall_fscore_support(y.iloc[test_idx],pred,average="weighted",zero_division=0)
    try: auc=roc_auc_score(y.iloc[test_idx],prob,multi_class="ovr",average="weighted")
    except Exception: auc=np.nan
    row={"model":"Backpropagation Neural Network (MLP)","accuracy":accuracy_score(y.iloc[test_idx],pred),
         "precision_weighted":pr,"recall_weighted":re,"f1_weighted":f1,"roc_auc_ovr_weighted":auc,
         "train_scenes":groups.iloc[train_idx].nunique(),"test_scenes":groups.iloc[test_idx].nunique(),
         "train_rows":len(train_idx),"test_rows":len(test_idx)}
    RESULTS.mkdir(parents=True,exist_ok=True); MODELS.mkdir(parents=True,exist_ok=True)
    pd.DataFrame([row]).to_csv(RESULTS/"neural_network_metrics.csv",index=False)
    joblib.dump(pipe,MODELS/"neural_network_future_proxy.joblib")
    print(pd.DataFrame([row]).to_string(index=False))
    print("Target is future-proximity proxy risk, not observed crashes or calibrated collision probability.")

if __name__=="__main__": main()
