# Data warehouse design (DMDW)

## Proposed model: Fact constellation

The warehouse contains two related nuScenes fact tables sharing conformed dimensions:

- `fact_annotation`: one row per annotated object at a sample/time.
- `fact_pair_risk`: one row per object pair at a sample/time, with current proximity measurements and future-proximity proxy label.

Shared dimensions:
- `dim_scene`
- `dim_object`
- `dim_time`
- `dim_sample`

This is a fact constellation because multiple fact tables share dimensions. `dim_sample` links sample identity to scene and time.

## Grain

- Annotation fact grain: one annotated object instance in one nuScenes sample.
- Pair-risk fact grain: one ordered object pair in one sample.
- US Accidents fact grain: one accident source record.

## Important source limitation

US Accidents is an external tabular dataset and is not synchronized with nuScenes sensor observations. Keep it in a separate fact table and analyse it independently or compare high-level aggregates only. Do not imply record-level sensor fusion between the two datasets.

## Star and snowflake alternatives

- Star schema: flatten scene/object/time descriptive attributes into each fact's dimensions for simpler querying.
- Snowflake schema: normalize object category into a separate `dim_category`, and calendar hierarchy into `dim_date` / `dim_time_of_day`.
- Fact constellation: retain the shared dimensions and both annotation and pair-risk fact tables. This is the selected design for the project.

Run the SQLite-compatible DDL in `schema.sql` using SQLite or adapt data types/identity syntax if implementing in MySQL.
