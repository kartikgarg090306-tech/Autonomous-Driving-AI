from pathlib import Path
import sqlite3
import pandas as pd
import streamlit as st
import plotly.express as px

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "warehouse" / "autonomous_driving_dw.sqlite"

st.set_page_config(page_title="Warehouse Analytics", page_icon="🗄️", layout="wide")
st.title("🗄️ Data Warehouse Analytics")
st.caption("SQL analytics over the populated nuScenes fact constellation warehouse")

if not DB.exists():
    st.error(f"Database not found: {DB}")
    st.code("python -m src.warehouse.build_warehouse")
    st.stop()

@st.cache_data(ttl=300, max_entries=12)
def query(sql):
    with sqlite3.connect(DB) as con:
        return pd.read_sql_query(sql, con)

with sqlite3.connect(DB) as con:
    tables = ["dim_scene", "dim_object", "dim_time", "dim_sample",
              "fact_annotation", "fact_pair_risk"]
    counts = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables}

cols = st.columns(3)
cols[0].metric("Dimension records", f"{sum(counts[t] for t in tables[:4]):,}")
cols[1].metric("Annotation facts", f"{counts['fact_annotation']:,}")
cols[2].metric("Pair-risk facts", f"{counts['fact_pair_risk']:,}")

st.subheader("Warehouse table counts")
count_df = pd.DataFrame({"table": list(counts), "records": list(counts.values())})
st.plotly_chart(px.bar(count_df, x="table", y="records", color="table"), use_container_width=True)

tabs = st.tabs(["Scene Analysis", "Object Categories", "Risk Distribution",
                "Distance Analysis", "Closest Pairs", "Category Pair Analysis"])

with tabs[0]:
    df = query("""
        SELECT s.scene_token, COUNT(*) AS annotation_records,
               COUNT(DISTINCT f.object_key) AS unique_objects
        FROM fact_annotation f
        JOIN dim_sample sm ON f.sample_key=sm.sample_key
        JOIN dim_scene s ON sm.scene_key=s.scene_key
        GROUP BY s.scene_token ORDER BY annotation_records DESC
    """)
    st.subheader("Annotations per scene")
    st.plotly_chart(px.bar(df, x="scene_token", y="annotation_records",
                           hover_data=["unique_objects"]), use_container_width=True)
    st.dataframe(df, use_container_width=True, hide_index=True)

with tabs[1]:
    df = query("""
        SELECT o.category, COUNT(*) AS annotation_records,
               COUNT(DISTINCT o.object_key) AS unique_objects
        FROM fact_annotation f JOIN dim_object o ON f.object_key=o.object_key
        GROUP BY o.category ORDER BY annotation_records DESC
    """)
    st.subheader("Object category frequency")
    st.plotly_chart(px.bar(df.head(18).sort_values("annotation_records"),
                           x="annotation_records", y="category", orientation="h"),
                    use_container_width=True)
    st.dataframe(df, use_container_width=True, hide_index=True)

with tabs[2]:
    df = query("""
        SELECT risk_name, COUNT(*) AS pair_records,
               ROUND(100.0*COUNT(*)/(SELECT COUNT(*) FROM fact_pair_risk),3) AS percentage
        FROM fact_pair_risk GROUP BY risk_name ORDER BY pair_records DESC
    """)
    st.subheader("Future-proximity risk distribution")
    st.warning("These are future-proximity proxy labels, not observed crashes or calibrated collision probabilities.")
    a, b = st.columns(2)
    a.plotly_chart(px.pie(df, names="risk_name", values="pair_records", hole=.4),
                   use_container_width=True)
    b.plotly_chart(px.bar(df, x="risk_name", y="pair_records", color="risk_name"),
                   use_container_width=True)
    st.dataframe(df, use_container_width=True, hide_index=True)

with tabs[3]:
    df = query("""
        SELECT risk_name, COUNT(*) AS pair_records,
               ROUND(AVG(distance_now_m),3) AS avg_current_distance_m,
               ROUND(AVG(future_min_distance_m),3) AS avg_future_min_distance_m,
               ROUND(MIN(future_min_distance_m),3) AS minimum_future_distance_m
        FROM fact_pair_risk WHERE distance_now_m IS NOT NULL
        GROUP BY risk_name
    """)
    st.subheader("Distance statistics by risk class")
    st.dataframe(df, use_container_width=True, hide_index=True)
    if "avg_future_min_distance_m" in df.columns:
        st.plotly_chart(px.bar(df, x="risk_name", y="avg_future_min_distance_m",
                               color="risk_name"), use_container_width=True)

with tabs[4]:
    df = query("""
        SELECT s.scene_token, o1.category AS object_1_category,
               o2.category AS object_2_category, f.distance_now_m,
               f.future_min_distance_m, f.closing_speed_mps, f.ttc_now_s, f.risk_name
        FROM fact_pair_risk f
        JOIN dim_scene s ON f.scene_key=s.scene_key
        JOIN dim_object o1 ON f.object_1_key=o1.object_key
        JOIN dim_object o2 ON f.object_2_key=o2.object_key
        WHERE f.future_min_distance_m IS NOT NULL
        ORDER BY f.future_min_distance_m ASC LIMIT 100
    """)
    st.subheader("100 closest future-proximity pairs")
    st.dataframe(df, use_container_width=True, hide_index=True)

with tabs[5]:
    df = query("""
        SELECT o1.category AS category_1, o2.category AS category_2,
               f.risk_name, COUNT(*) AS pair_records,
               ROUND(AVG(f.future_min_distance_m),3) AS avg_future_min_distance_m
        FROM fact_pair_risk f
        JOIN dim_object o1 ON f.object_1_key=o1.object_key
        JOIN dim_object o2 ON f.object_2_key=o2.object_key
        GROUP BY o1.category, o2.category, f.risk_name
        HAVING COUNT(*) >= 10
        ORDER BY pair_records DESC LIMIT 200
    """)
    st.subheader("Category pair and risk analysis")
    st.dataframe(df, use_container_width=True, hide_index=True)

st.divider()
st.caption("Academic prototype. Risk values describe future proximity in nuScenes mini and are not real-world crash probabilities.")
