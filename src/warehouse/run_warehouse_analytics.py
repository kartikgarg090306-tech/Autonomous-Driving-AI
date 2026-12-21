"""Run analytical SQL queries against the populated SQLite warehouse.

Run from project root:
    python -m src.warehouse.run_warehouse_analytics

Outputs are written to reports/warehouse_analytics/.
"""
from pathlib import Path
import sqlite3
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "data" / "warehouse" / "autonomous_driving_dw.sqlite"
OUTPUT_DIR = ROOT / "reports" / "warehouse_analytics"

QUERIES = {
    "annotations_per_scene": """
        SELECT s.scene_token,
               COUNT(*) AS annotation_records,
               COUNT(DISTINCT o.object_key) AS unique_objects
        FROM fact_annotation f
        JOIN dim_sample sm ON f.sample_key = sm.sample_key
        JOIN dim_scene s ON sm.scene_key = s.scene_key
        JOIN dim_object o ON f.object_key = o.object_key
        GROUP BY s.scene_token
        ORDER BY annotation_records DESC
    """,
    "object_category_frequency": """
        SELECT o.category,
               COUNT(*) AS annotation_records,
               COUNT(DISTINCT o.object_key) AS unique_objects
        FROM fact_annotation f
        JOIN dim_object o ON f.object_key = o.object_key
        GROUP BY o.category
        ORDER BY annotation_records DESC
    """,
    "risk_distribution": """
        SELECT risk_name,
               COUNT(*) AS pair_records,
               ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM fact_pair_risk), 3) AS percentage
        FROM fact_pair_risk
        GROUP BY risk_name
        ORDER BY pair_records DESC
    """,
    "scene_wise_risk": """
        SELECT s.scene_token,
               COUNT(*) AS total_pairs,
               SUM(CASE WHEN f.risk_name = 'High' THEN 1 ELSE 0 END) AS high_risk_pairs,
               SUM(CASE WHEN f.risk_name = 'Medium' THEN 1 ELSE 0 END) AS medium_risk_pairs,
               SUM(CASE WHEN f.risk_name = 'Low' THEN 1 ELSE 0 END) AS low_risk_pairs,
               ROUND(100.0 * SUM(CASE WHEN f.risk_name = 'High' THEN 1 ELSE 0 END)
                     / NULLIF(COUNT(*), 0), 3) AS high_risk_percentage
        FROM fact_pair_risk f
        JOIN dim_scene s ON f.scene_key = s.scene_key
        GROUP BY s.scene_token
        ORDER BY high_risk_percentage DESC
    """,
    "distance_summary": """
        SELECT risk_name,
               COUNT(*) AS pair_records,
               ROUND(AVG(distance_now_m), 3) AS avg_current_distance_m,
               ROUND(AVG(future_min_distance_m), 3) AS avg_future_min_distance_m,
               ROUND(MIN(future_min_distance_m), 3) AS minimum_future_distance_m
        FROM fact_pair_risk
        WHERE distance_now_m IS NOT NULL
        GROUP BY risk_name
        ORDER BY CASE risk_name WHEN 'High' THEN 1 WHEN 'Medium' THEN 2 ELSE 3 END
    """,
    "closest_future_pairs": """
        SELECT s.scene_token,
               o1.category AS object_1_category,
               o2.category AS object_2_category,
               f.distance_now_m,
               f.future_min_distance_m,
               f.closing_speed_mps,
               f.ttc_now_s,
               f.risk_name
        FROM fact_pair_risk f
        JOIN dim_scene s ON f.scene_key = s.scene_key
        JOIN dim_object o1 ON f.object_1_key = o1.object_key
        JOIN dim_object o2 ON f.object_2_key = o2.object_key
        WHERE f.future_min_distance_m IS NOT NULL
        ORDER BY f.future_min_distance_m ASC
        LIMIT 100
    """,
    "category_pair_risk": """
        SELECT o1.category AS category_1,
               o2.category AS category_2,
               f.risk_name,
               COUNT(*) AS pair_records,
               ROUND(AVG(f.future_min_distance_m), 3) AS avg_future_min_distance_m
        FROM fact_pair_risk f
        JOIN dim_object o1 ON f.object_1_key = o1.object_key
        JOIN dim_object o2 ON f.object_2_key = o2.object_key
        GROUP BY o1.category, o2.category, f.risk_name
        HAVING COUNT(*) >= 10
        ORDER BY pair_records DESC
        LIMIT 200
    """,
}

def main():
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"Warehouse database not found: {DB_PATH}\n"
            "Run first: python -m src.warehouse.build_warehouse"
        )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DB_PATH) as con:
        integrity = con.execute("PRAGMA integrity_check").fetchone()[0]
        if integrity != "ok":
            raise RuntimeError(f"SQLite integrity check failed: {integrity}")

        print(f"Database: {DB_PATH}")
        print(f"Integrity check: {integrity}\n")
        for name, query in QUERIES.items():
            df = pd.read_sql_query(query, con)
            output = OUTPUT_DIR / f"{name}.csv"
            df.to_csv(output, index=False)
            print(f"{name:28s} {len(df):>7,} rows -> {output.name}")
            if not df.empty:
                print(df.head(5).to_string(index=False))
                print()

        table_names = [
            "dim_scene", "dim_object", "dim_time", "dim_sample",
            "fact_annotation", "fact_pair_risk"
        ]
        summary = []
        for table in table_names:
            count = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            summary.append({"table_name": table, "row_count": count})
        pd.DataFrame(summary).to_csv(OUTPUT_DIR / "warehouse_table_counts.csv", index=False)

    print(f"All analytics saved in: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
