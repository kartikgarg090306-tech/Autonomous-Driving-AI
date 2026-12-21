"""Build a local SQLite data warehouse from the project's nuScenes CSV outputs.

Run from the project root:
    python -m src.warehouse.build_warehouse

The loader uses only Python's standard sqlite3 module and pandas already used
by the project. It creates a fact constellation with annotation and pair-risk
facts sharing scene, object, time and sample dimensions.
"""
from pathlib import Path
import sqlite3
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
FEATURES = DATA / "features"
PROCESSED = DATA / "processed"
WAREHOUSE_DIR = ROOT / "warehouse"
DB_PATH = DATA / "warehouse" / "autonomous_driving_dw.sqlite"
SCHEMA_PATH = WAREHOUSE_DIR / "schema.sql"

def clean_text(value):
    if pd.isna(value):
        return None
    return str(value)

def to_int_timestamp(value):
    if pd.isna(value):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError, OverflowError):
        return None

def to_float(value):
    if pd.isna(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return None

def require_csv(path, description):
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {description}: {path}\n"
            "Run the extraction / feature-generation commands before building the warehouse."
        )
    return pd.read_csv(path)

def main():
    annotation_path = PROCESSED / "nuscenes_annotations.csv"
    risk_path = FEATURES / "future_pair_risk_dataset.csv"

    annotations = require_csv(annotation_path, "nuScenes annotations CSV")
    risks = require_csv(risk_path, "future pair risk CSV")

    annotations.columns = [str(c).strip().lower() for c in annotations.columns]
    risks.columns = [str(c).strip().lower() for c in risks.columns]

    annotation_required = {
        "instance_token", "sample_token", "scene_token", "timestamp",
        "category", "x", "y", "z", "length", "width", "height"
    }
    missing = sorted(annotation_required - set(annotations.columns))
    if missing:
        raise ValueError(f"Annotation CSV missing required columns: {missing}")

    risk_required = {
        "scene_token", "sample_token", "timestamp", "object_1", "object_2",
        "category_1", "category_2", "distance_now_m", "closing_speed_mps",
        "ttc_now_s", "future_min_distance_m", "risk_label", "risk_name"
    }
    missing = sorted(risk_required - set(risks.columns))
    if missing:
        raise ValueError(f"Future risk CSV missing required columns: {missing}")

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    WAREHOUSE_DIR.mkdir(parents=True, exist_ok=True)

    if not SCHEMA_PATH.exists():
        raise FileNotFoundError(f"Warehouse schema not found: {SCHEMA_PATH}")

    # Create/recreate warehouse tables so repeated runs are deterministic.
    with sqlite3.connect(DB_PATH) as con:
        con.execute("PRAGMA foreign_keys = ON")
        schema = SCHEMA_PATH.read_text(encoding="utf-8")
        con.executescript(schema)
        for table in [
            "fact_pair_risk", "fact_annotation", "dim_sample",
            "dim_object", "dim_time", "dim_scene"
        ]:
            con.execute(f"DELETE FROM {table}")
        con.commit()

        # Consolidate unique scene and sample metadata from both sources.
        scene_rows = {}
        for _, row in annotations[["scene_token"]].drop_duplicates().iterrows():
            token = clean_text(row["scene_token"])
            if token:
                scene_rows[token] = (token, None, None, None)
        for _, row in risks[["scene_token"]].drop_duplicates().iterrows():
            token = clean_text(row["scene_token"])
            if token:
                scene_rows.setdefault(token, (token, None, None, None))
        con.executemany(
            "INSERT OR IGNORE INTO dim_scene(scene_token, scene_name, description, log_token) VALUES (?, ?, ?, ?)",
            list(scene_rows.values())
        )
        scene_map = {token: key for key, token in con.execute("SELECT scene_key, scene_token FROM dim_scene")}

        # Object dimension includes annotation objects and pair objects.
        object_rows = {}
        for _, row in annotations[["instance_token", "category"]].drop_duplicates().iterrows():
            token = clean_text(row["instance_token"])
            if token:
                object_rows[token] = (token, clean_text(row["category"]), None)
        for _, row in risks[["object_1", "category_1", "object_2", "category_2"]].iterrows():
            for token_col, category_col in [("object_1", "category_1"), ("object_2", "category_2")]:
                token = clean_text(row[token_col])
                if token:
                    object_rows.setdefault(token, (token, clean_text(row[category_col]), None))
        con.executemany(
            "INSERT OR IGNORE INTO dim_object(instance_token, category, category_group) VALUES (?, ?, ?)",
            list(object_rows.values())
        )
        object_map = {token: key for key, token in con.execute("SELECT object_key, instance_token FROM dim_object")}

        # Time dimension is keyed by source timestamp (nuScenes timestamps are microseconds).
        all_timestamps = set()
        for val in annotations["timestamp"].dropna().unique():
            ts = to_int_timestamp(val)
            if ts is not None:
                all_timestamps.add(ts)
        for val in risks["timestamp"].dropna().unique():
            ts = to_int_timestamp(val)
            if ts is not None:
                all_timestamps.add(ts)
        time_rows = []
        for ts in sorted(all_timestamps):
            # Derive a readable UTC-like calendar representation only when value
            # is plausibly Unix microseconds; retain raw timestamp regardless.
            date_text = None
            hour = minute = None
            try:
                dt = pd.to_datetime(ts, unit="us", utc=True)
                date_text = dt.strftime("%Y-%m-%d")
                hour = int(dt.hour)
                minute = int(dt.minute)
            except Exception:
                pass
            time_rows.append((ts, date_text, hour, minute))
        con.executemany(
            "INSERT OR IGNORE INTO dim_time(timestamp_us, date_text, hour_of_day, minute_of_hour) VALUES (?, ?, ?, ?)",
            time_rows
        )
        time_map = {ts: key for key, ts in con.execute("SELECT time_key, timestamp_us FROM dim_time")}

        # Sample dimension.
        sample_rows = {}
        for frame in [annotations[["sample_token", "scene_token", "timestamp"]],
                      risks[["sample_token", "scene_token", "timestamp"]]]:
            for _, row in frame.drop_duplicates(subset=["sample_token"]).iterrows():
                sample = clean_text(row["sample_token"])
                scene = clean_text(row["scene_token"])
                ts = to_int_timestamp(row["timestamp"])
                if sample and scene in scene_map and ts in time_map:
                    sample_rows[sample] = (sample, scene_map[scene], time_map[ts])
        con.executemany(
            "INSERT OR IGNORE INTO dim_sample(sample_token, scene_key, time_key) VALUES (?, ?, ?)",
            list(sample_rows.values())
        )
        sample_map = {token: key for key, token in con.execute("SELECT sample_key, sample_token FROM dim_sample")}

        # Fact 1: annotation grain = one object annotation per sample.
        annotation_facts = []
        for row in annotations.itertuples(index=False):
            d = row._asdict()
            sample = clean_text(d["sample_token"])
            obj = clean_text(d["instance_token"])
            ts = to_int_timestamp(d["timestamp"])
            if sample not in sample_map or obj not in object_map or ts not in time_map:
                continue
            annotation_facts.append((
                sample_map[sample], object_map[obj], time_map[ts],
                to_float(d.get("x")), to_float(d.get("y")), to_float(d.get("z")),
                to_float(d.get("length")), to_float(d.get("width")), to_float(d.get("height"))
            ))
        con.executemany("""
            INSERT INTO fact_annotation
            (sample_key, object_key, time_key, x, y, z, length, width, height)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, annotation_facts)

        # Fact 2: pair-risk grain = one ordered pair per sample.
        risk_facts = []
        for row in risks.itertuples(index=False):
            d = row._asdict()
            sample = clean_text(d["sample_token"])
            scene = clean_text(d["scene_token"])
            ts = to_int_timestamp(d["timestamp"])
            obj1, obj2 = clean_text(d["object_1"]), clean_text(d["object_2"])
            if (sample not in sample_map or scene not in scene_map or ts not in time_map
                    or obj1 not in object_map or obj2 not in object_map):
                continue
            risk_facts.append((
                sample_map[sample], scene_map[scene], time_map[ts],
                object_map[obj1], object_map[obj2],
                to_float(d.get("distance_now_m")),
                to_float(d.get("closing_speed_mps")),
                to_float(d.get("ttc_now_s")),
                to_float(d.get("future_min_distance_m")),
                int(d["risk_label"]) if pd.notna(d.get("risk_label")) else None,
                clean_text(d.get("risk_name"))
            ))
        con.executemany("""
            INSERT INTO fact_pair_risk
            (sample_key, scene_key, time_key, object_1_key, object_2_key,
             distance_now_m, closing_speed_mps, ttc_now_s,
             future_min_distance_m, risk_label, risk_name)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, risk_facts)

        con.commit()

        counts = {}
        for table in ["dim_scene", "dim_object", "dim_time", "dim_sample",
                      "fact_annotation", "fact_pair_risk"]:
            counts[table] = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

    print(f"Warehouse created: {DB_PATH}")
    print("\nLoaded table counts:")
    for table, count in counts.items():
        print(f"{table:22s} {count:>10,}")
    print("\nFact grains:")
    print("- fact_annotation: one annotated object per nuScenes sample")
    print("- fact_pair_risk: one ordered object pair per sample")
    print("\nUS Accidents is not loaded because it is a separate optional dataset;")
    print("it must remain a separate fact table and must not be joined as synchronized nuScenes sensor data.")

if __name__ == "__main__":
    main()
