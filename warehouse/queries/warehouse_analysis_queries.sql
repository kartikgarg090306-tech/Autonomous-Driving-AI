-- 1. Annotation records per scene
SELECT s.scene_token, COUNT(*) AS annotation_records,
       COUNT(DISTINCT o.object_key) AS unique_objects
FROM fact_annotation f
JOIN dim_sample sm ON f.sample_key = sm.sample_key
JOIN dim_scene s ON sm.scene_key = s.scene_key
JOIN dim_object o ON f.object_key = o.object_key
GROUP BY s.scene_token
ORDER BY annotation_records DESC;

-- 2. Most frequent object categories
SELECT o.category, COUNT(*) AS annotation_records,
       COUNT(DISTINCT o.object_key) AS unique_objects
FROM fact_annotation f
JOIN dim_object o ON f.object_key = o.object_key
GROUP BY o.category
ORDER BY annotation_records DESC;

-- 3. Future-proximity risk distribution
SELECT risk_name, COUNT(*) AS pair_records,
       ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM fact_pair_risk), 3) AS percentage
FROM fact_pair_risk
GROUP BY risk_name
ORDER BY pair_records DESC;

-- 4. Scene-wise risk summary
SELECT s.scene_token, COUNT(*) AS total_pairs,
       SUM(CASE WHEN f.risk_name = 'High' THEN 1 ELSE 0 END) AS high_risk_pairs,
       SUM(CASE WHEN f.risk_name = 'Medium' THEN 1 ELSE 0 END) AS medium_risk_pairs,
       SUM(CASE WHEN f.risk_name = 'Low' THEN 1 ELSE 0 END) AS low_risk_pairs
FROM fact_pair_risk f
JOIN dim_scene s ON f.scene_key = s.scene_key
GROUP BY s.scene_token;

-- 5. Closest observed future-proximity pairs
SELECT s.scene_token, o1.category AS object_1_category,
       o2.category AS object_2_category, f.distance_now_m,
       f.future_min_distance_m, f.closing_speed_mps, f.ttc_now_s, f.risk_name
FROM fact_pair_risk f
JOIN dim_scene s ON f.scene_key = s.scene_key
JOIN dim_object o1 ON f.object_1_key = o1.object_key
JOIN dim_object o2 ON f.object_2_key = o2.object_key
WHERE f.future_min_distance_m IS NOT NULL
ORDER BY f.future_min_distance_m ASC
LIMIT 100;

-- 6. Category-pair risk summary
SELECT o1.category AS category_1, o2.category AS category_2,
       f.risk_name, COUNT(*) AS pair_records,
       ROUND(AVG(f.future_min_distance_m), 3) AS avg_future_min_distance_m
FROM fact_pair_risk f
JOIN dim_object o1 ON f.object_1_key = o1.object_key
JOIN dim_object o2 ON f.object_2_key = o2.object_key
GROUP BY o1.category, o2.category, f.risk_name
HAVING COUNT(*) >= 10
ORDER BY pair_records DESC;
