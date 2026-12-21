-- DMDW project: dimensional warehouse schema (SQLite-compatible core DDL)
-- The design separates annotation facts from object-pair risk facts.
-- US Accidents, if added, must be stored in a separate fact table/source;
-- it is not synchronized with nuScenes sensor observations.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS dim_scene (
    scene_key INTEGER PRIMARY KEY,
    scene_token TEXT NOT NULL UNIQUE,
    scene_name TEXT,
    description TEXT,
    log_token TEXT
);

CREATE TABLE IF NOT EXISTS dim_object (
    object_key INTEGER PRIMARY KEY,
    instance_token TEXT NOT NULL UNIQUE,
    category TEXT,
    category_group TEXT
);

CREATE TABLE IF NOT EXISTS dim_time (
    time_key INTEGER PRIMARY KEY,
    timestamp_us INTEGER NOT NULL UNIQUE,
    date_text TEXT,
    hour_of_day INTEGER,
    minute_of_hour INTEGER
);

CREATE TABLE IF NOT EXISTS dim_sample (
    sample_key INTEGER PRIMARY KEY,
    sample_token TEXT NOT NULL UNIQUE,
    scene_key INTEGER,
    time_key INTEGER,
    FOREIGN KEY (scene_key) REFERENCES dim_scene(scene_key),
    FOREIGN KEY (time_key) REFERENCES dim_time(time_key)
);

-- Fact constellation fact 1: object annotation measurements.
CREATE TABLE IF NOT EXISTS fact_annotation (
    annotation_key INTEGER PRIMARY KEY,
    sample_key INTEGER,
    object_key INTEGER,
    time_key INTEGER,
    x REAL,
    y REAL,
    z REAL,
    length REAL,
    width REAL,
    height REAL,
    FOREIGN KEY (sample_key) REFERENCES dim_sample(sample_key),
    FOREIGN KEY (object_key) REFERENCES dim_object(object_key),
    FOREIGN KEY (time_key) REFERENCES dim_time(time_key)
);

-- Fact constellation fact 2: pairwise proximity / future-proximity risk.
CREATE TABLE IF NOT EXISTS fact_pair_risk (
    pair_risk_key INTEGER PRIMARY KEY,
    sample_key INTEGER,
    scene_key INTEGER,
    time_key INTEGER,
    object_1_key INTEGER,
    object_2_key INTEGER,
    distance_now_m REAL,
    closing_speed_mps REAL,
    ttc_now_s REAL,
    future_min_distance_m REAL,
    risk_label INTEGER,
    risk_name TEXT,
    FOREIGN KEY (sample_key) REFERENCES dim_sample(sample_key),
    FOREIGN KEY (scene_key) REFERENCES dim_scene(scene_key),
    FOREIGN KEY (time_key) REFERENCES dim_time(time_key),
    FOREIGN KEY (object_1_key) REFERENCES dim_object(object_key),
    FOREIGN KEY (object_2_key) REFERENCES dim_object(object_key)
);

CREATE INDEX IF NOT EXISTS idx_fact_annotation_sample ON fact_annotation(sample_key);
CREATE INDEX IF NOT EXISTS idx_fact_annotation_object ON fact_annotation(object_key);
CREATE INDEX IF NOT EXISTS idx_fact_pair_risk_scene ON fact_pair_risk(scene_key);
CREATE INDEX IF NOT EXISTS idx_fact_pair_risk_label ON fact_pair_risk(risk_label);

-- Optional independent fact table for an external US Accidents dataset.
-- Do not join it to nuScenes samples as if the events were synchronized.
CREATE TABLE IF NOT EXISTS fact_us_accident (
    accident_key INTEGER PRIMARY KEY,
    source_record_id TEXT UNIQUE,
    start_time_text TEXT,
    end_time_text TEXT,
    latitude REAL,
    longitude REAL,
    severity INTEGER,
    temperature_f REAL,
    visibility_mi REAL,
    weather_condition TEXT,
    source_name TEXT
);
