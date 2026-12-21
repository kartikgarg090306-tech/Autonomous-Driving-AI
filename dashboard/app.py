import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st
import plotly.express as px
from config import PROCESSED, FEATURES, RESULTS

st.set_page_config(
    page_title="Autonomous Driving AI | DMDW",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
.block-container {padding-top: 1rem; padding-bottom: 2rem; max-width: 1500px;}
[data-testid="stMetric"] {
    background: rgba(120,120,120,.08);
    border: 1px solid rgba(120,120,120,.18);
    padding: 12px 14px;
    border-radius: 12px;
}
[data-testid="stMetricValue"] {font-size: clamp(1.1rem, 2vw, 1.9rem);}
.small-note {font-size: .84rem; opacity: .72;}
</style>
""", unsafe_allow_html=True)

st.title("🚘 Multimodal AI for Autonomous Driving Intelligence")
st.caption("nuScenes mini | Trajectory analytics | Risk modelling | DMDW")

# Load only the selected section's data. This prevents every large CSV and chart
# from being processed on every Streamlit rerun.
@st.cache_data(ttl=300, max_entries=8, show_spinner=False)
def load_csv(path_string, mtime):
    path = Path(path_string)
    if not path.exists():
        return None
    return pd.read_csv(path)

def read(folder, filename):
    path = Path(folder) / filename
    if not path.exists():
        return None
    return load_csv(str(path), path.stat().st_mtime)

def missing(label, path):
    st.info(f"{label} not found: `{path}`")

def metric_unique(df, col):
    return int(df[col].nunique()) if col in df.columns else 0

# Only the small annotation file is loaded for the page header / filters.
ann_path = Path(PROCESSED) / "nuscenes_annotations.csv"
if not ann_path.exists():
    st.error(f"Missing annotation file: {ann_path}")
    st.code("python -m src.data.extract_nuscenes", language="powershell")
    st.stop()
ann = read(PROCESSED, "nuscenes_annotations.csv")

st.sidebar.header("Dashboard navigation")
section = st.sidebar.selectbox(
    "Choose analysis section",
    ["Overview", "Trajectories", "Risk", "Classification", "Regression",
     "Clustering", "Associations", "Explainability", "PCA", "Warehouse Design"],
)

# Header KPIs are compact; no large analytics files are read here.
k1, k2, k3, k4 = st.columns(4)
k1.metric("Annotation records", f"{len(ann):,}")
k2.metric("Unique objects", f"{metric_unique(ann, 'instance_token'):,}")
k3.metric("Scenes", f"{metric_unique(ann, 'scene_token'):,}")
k4.metric("Object categories", f"{metric_unique(ann, 'category'):,}")

if section == "Overview":
    st.subheader("Dataset overview")
    categories = sorted(ann.category.dropna().astype(str).unique()) if "category" in ann.columns else []
    selected = st.multiselect("Filter object categories", categories, default=categories[:5])
    filtered = ann[ann.category.astype(str).isin(selected)] if categories else ann
    left, right = st.columns(2)
    with left:
        counts = filtered.category.value_counts().head(15).rename_axis("category").reset_index(name="records")
        st.plotly_chart(px.bar(counts.sort_values("records"), x="records", y="category",
                               orientation="h", color="records", color_continuous_scale="Blues"),
                        use_container_width=True)
    with right:
        sc = ann.scene_token.value_counts().reset_index()
        sc.columns = ["scene_token", "annotations"]
        sc["scene"] = sc.scene_token.astype(str).str[:8]
        st.plotly_chart(px.bar(sc, x="scene", y="annotations"), use_container_width=True)
    st.dataframe(filtered.head(80), use_container_width=True, hide_index=True)

elif section == "Trajectories":
    st.subheader("Object trajectory explorer")
    traj = read(FEATURES, "object_trajectory_features.csv")
    if traj is None:
        missing("Trajectory features", Path(FEATURES) / "object_trajectory_features.csv")
    elif {"instance_token", "timestamp"}.issubset(traj.columns):
        ids = traj.instance_token.dropna().astype(str).unique().tolist()
        chosen = st.selectbox("Select object instance", ids)
        obj = traj[traj.instance_token.astype(str) == chosen].sort_values("timestamp")
        if {"x", "y"}.issubset(obj.columns):
            fig = px.line(obj, x="x", y="y", markers=True, title="Global X/Y trajectory")
            fig.update_yaxes(scaleanchor="x", scaleratio=1)
            st.plotly_chart(fig, use_container_width=True)
        motion = [c for c in ["speed_est", "accel_est", "vx_est", "vy_est"] if c in traj.columns]
        if motion:
            feature = st.selectbox("Motion feature distribution", motion)
            # Sample only for plotting; keep source data intact.
            plot_df = traj.sample(min(7000, len(traj)), random_state=42)
            st.plotly_chart(px.histogram(plot_df, x=feature, nbins=40, marginal="box"),
                            use_container_width=True)
        st.dataframe(obj.head(100), use_container_width=True, hide_index=True)
    else:
        st.warning("Trajectory file is missing instance_token or timestamp.")

elif section == "Risk":
    st.subheader("Future-proximity risk analysis")
    st.warning("These labels represent future proximity, not observed crashes or calibrated collision probabilities.")
    risk = read(FEATURES, "future_pair_risk_dataset.csv")
    if risk is None:
        risk = read(FEATURES, "object_pair_risk_features.csv")
    if risk is None:
        missing("Risk dataset", Path(FEATURES) / "future_pair_risk_dataset.csv")
    else:
        label = next((c for c in ["risk_name", "risk_level", "risk_label"] if c in risk.columns), None)
        if label:
            counts = risk[label].astype(str).value_counts().rename_axis("risk").reset_index(name="records")
            a, b = st.columns(2)
            a.plotly_chart(px.pie(counts, names="risk", values="records", hole=.45),
                           use_container_width=True)
            b.plotly_chart(px.bar(counts, x="risk", y="records", color="risk"),
                           use_container_width=True)
        if "future_min_distance_m" in risk.columns:
            sample = risk.sample(min(12000, len(risk)), random_state=42)
            st.plotly_chart(px.histogram(sample, x="future_min_distance_m",
                                         color=label, nbins=40),
                            use_container_width=True)
        st.dataframe(risk.head(80), use_container_width=True, hide_index=True)

elif section == "Classification":
    st.subheader("Classification model comparison")
    metrics = read(RESULTS, "future_proxy_scene_split_metrics.csv")
    if metrics is None:
        metrics = read(RESULTS, "model_metrics.csv")
    if metrics is None:
        missing("Classification metrics", Path(RESULTS) / "future_proxy_scene_split_metrics.csv")
    else:
        st.dataframe(metrics, use_container_width=True, hide_index=True)
        model_col = next((c for c in ["model", "Model", "classifier"] if c in metrics.columns), None)
        metric_cols = [c for c in ["accuracy", "Accuracy", "weighted_f1", "f1_weighted", "F1"] if c in metrics.columns]
        if model_col and metric_cols:
            metric = st.selectbox("Metric to compare", metric_cols)
            plot = metrics.copy()
            plot[metric] = pd.to_numeric(plot[metric], errors="coerce")
            st.plotly_chart(px.bar(plot, x=model_col, y=metric, color=model_col),
                            use_container_width=True)

elif section == "Regression":
    st.subheader("Next-recorded-speed regression")
    st.caption("Short-horizon dataset proxy, not a real-world speed guarantee.")
    metrics = read(RESULTS, "regression_model_metrics.csv")
    if metrics is None:
        missing("Regression metrics", Path(RESULTS) / "regression_model_metrics.csv")
    else:
        st.dataframe(metrics, use_container_width=True, hide_index=True)
        model_col = next((c for c in ["model", "Model"] if c in metrics.columns), None)
        metric_col = next((c for c in ["RMSE_mps", "MAE_mps", "R2"] if c in metrics.columns), None)
        if model_col and metric_col:
            st.plotly_chart(px.bar(metrics, x=model_col, y=metric_col, color=model_col),
                            use_container_width=True)

elif section == "Clustering":
    st.subheader("Motion-pattern clustering")
    clustered = read(FEATURES, "trajectory_clusters.csv")
    summary = read(RESULTS, "clustering_summary.csv")
    if clustered is None:
        missing("Clustered trajectory data", Path(FEATURES) / "trajectory_clusters.csv")
    elif "motion_cluster" in clustered.columns:
        counts = clustered.motion_cluster.value_counts().sort_index().reset_index()
        counts.columns = ["cluster", "records"]
        a, b = st.columns(2)
        a.metric("Clusters identified", f"{clustered.motion_cluster.nunique():,}")
        a.plotly_chart(px.bar(counts, x="cluster", y="records", color="cluster"),
                       use_container_width=True)
        if {"speed_est", "accel_est"}.issubset(clustered.columns):
            sample = clustered.sample(min(5000, len(clustered)), random_state=42)
            b.plotly_chart(px.scatter(sample, x="speed_est", y="accel_est",
                                      color=sample.motion_cluster.astype(str), opacity=.55),
                           use_container_width=True)
        if summary is not None:
            st.dataframe(summary, use_container_width=True)

elif section == "Associations":
    st.subheader("Category-pair association analysis")
    st.caption("Support = row share; confidence = risk share within a category pair; lift = confidence / overall risk share.")
    rules = read(RESULTS, "association_rules.csv")
    if rules is None:
        missing("Association rules", Path(RESULTS) / "association_rules.csv")
    else:
        for col in ["support", "confidence", "lift", "count"]:
            if col in rules.columns:
                rules[col] = pd.to_numeric(rules[col], errors="coerce")
        if "lift" in rules.columns and rules.lift.notna().any():
            lo, hi = float(rules.lift.min()), float(rules.lift.max())
            threshold = st.slider("Minimum lift", lo, max(hi, lo + .01), lo)
            rules = rules[rules.lift >= threshold]
        st.dataframe(rules.head(100), use_container_width=True, hide_index=True)
        if {"category_1", "category_2", "risk_name", "lift"}.issubset(rules.columns):
            top = rules.head(15).copy()
            top["pair"] = top.category_1.astype(str) + " + " + top.category_2.astype(str)
            st.plotly_chart(px.bar(top.sort_values("lift"), x="lift", y="pair",
                                   color="risk_name", orientation="h"),
                            use_container_width=True)

elif section == "Explainability":
    st.subheader("Explainability: Permutation Importance, SHAP and LIME")
    st.caption("These explain model behaviour for future-proximity proxy labels, not real crash causation.")
    perm = read(RESULTS, "permutation_feature_importance.csv")
    shap = read(RESULTS, "shap_feature_importance.csv")
    lime = read(RESULTS, "lime_local_explanation.csv")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Permutation importance**")
        if perm is not None:
            st.plotly_chart(px.bar(perm.head(12).sort_values("importance_mean"),
                                   x="importance_mean", y="feature", orientation="h"),
                            use_container_width=True)
        else:
            st.info("Permutation importance file not found.")
    with c2:
        st.markdown("**SHAP global importance**")
        if shap is not None:
            st.plotly_chart(px.bar(shap.head(12).sort_values("mean_abs_shap"),
                                   x="mean_abs_shap", y="feature", orientation="h"),
                            use_container_width=True)
        else:
            st.info("SHAP output not found.")
    shap_img = Path(RESULTS) / "explainability_plots" / "shap_summary.png"
    if shap_img.exists():
        with st.expander("View SHAP summary image", expanded=False):
            st.image(str(shap_img), use_container_width=True)
    if lime is not None:
        st.markdown("**LIME local explanation**")
        st.dataframe(lime, use_container_width=True, hide_index=True)
    lime_html = Path(RESULTS) / "explainability_plots" / "lime_local_explanation.html"
    if lime_html.exists():
        with st.expander("Load interactive LIME explanation (may take a moment)", expanded=False):
            st.caption("The interactive HTML is loaded only when you expand this section.")
            st.download_button("Download LIME HTML", data=lime_html.read_bytes(),
                               file_name="lime_local_explanation.html", mime="text/html")

elif section == "PCA":
    st.subheader("PCA dimensionality reduction")
    pca = read(FEATURES, "trajectory_pca_2d.csv")
    variance = read(RESULTS, "pca_explained_variance.csv")
    if pca is None:
        missing("PCA output", Path(FEATURES) / "trajectory_pca_2d.csv")
        st.code("python -m src.analytics.run_pca", language="powershell")
    else:
        color = "motion_cluster" if "motion_cluster" in pca.columns else ("category" if "category" in pca.columns else None)
        sample = pca.sample(min(5000, len(pca)), random_state=42)
        st.plotly_chart(px.scatter(sample, x="PCA1", y="PCA2", color=color, opacity=.55),
                        use_container_width=True)
        if variance is not None:
            st.dataframe(variance, use_container_width=True, hide_index=True)

elif section == "Warehouse Design":
    st.subheader("Data warehouse design")
    st.markdown("""
    **Selected model: Fact constellation.** Two nuScenes fact tables share conformed dimensions.

    - `fact_annotation`: one row per annotated object per sample.
    - `fact_pair_risk`: one row per object pair per sample.
    - Shared dimensions: `dim_scene`, `dim_object`, `dim_time`, `dim_sample`.
    """)
    st.code("""
dim_scene ─────┐
               ├── dim_sample ─── fact_annotation ─── dim_object
dim_time ──────┘          │
                          └────── fact_pair_risk ───── dim_object (object 1 & 2)

fact_us_accident (separate external dataset; not synchronized with nuScenes)
""", language="text")
    st.markdown("Schema: `warehouse/schema.sql`")
    st.markdown("Design notes: `warehouse/WAREHOUSE_DESIGN.md`")
    st.info("US Accidents is a separate tabular dataset. Do not present it as synchronized sensor data with nuScenes.")

st.divider()
st.markdown('<p class="small-note">Academic prototype using nuScenes mini. Outputs are exploratory and are not production autonomous-driving safety guarantees.</p>',
            unsafe_allow_html=True)
