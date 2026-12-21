"""
Build a future-proximity risk dataset from nuScenes annotations.

Target definition (proxy, NOT crash ground truth):
For each pair of objects visible in a current keyframe, look ahead up to
1.5 seconds in the same scene. The target is based on the minimum observed
center-to-center distance of the SAME pair during that future window:
  High:   <= 3 m
  Medium: > 3 m and <= 6 m
  Low:    > 6 m
Only pairs with at least one future co-observation are retained.
"""
import numpy as np
import pandas as pd
from config import PROCESSED, FEATURES

DYNAMIC = {
    "vehicle.car", "vehicle.truck", "vehicle.bus.rigid", "vehicle.bus.bendy",
    "vehicle.motorcycle", "vehicle.bicycle", "human.pedestrian.adult",
    "human.pedestrian.child", "human.pedestrian.construction_worker",
    "human.pedestrian.police_officer"
}
LOOKAHEAD_SECONDS = 1.5
CURRENT_RADIUS_METERS = 30.0

def main():
    path = PROCESSED / "nuscenes_annotations.csv"
    if not path.exists():
        raise FileNotFoundError("Run: python -m src.data.extract_nuscenes")

    df = pd.read_csv(path)
    df = df[df["category"].isin(DYNAMIC)].copy()
    df = df.sort_values(["scene_token", "instance_token", "timestamp"])

    # Finite-difference velocity estimate for each object instance.
    grouped = df.groupby(["scene_token", "instance_token"], sort=False)
    dt = grouped["timestamp"].diff() / 1_000_000.0
    dx = grouped["x"].diff()
    dy = grouped["y"].diff()
    df["vx"] = dx / dt
    df["vy"] = dy / dt
    df.loc[~np.isfinite(df["vx"]), "vx"] = np.nan
    df.loc[~np.isfinite(df["vy"]), "vy"] = np.nan

    rows = []
    # Process one scene at a time: never match objects across scenes.
    for scene_token, scene in df.groupby("scene_token", sort=False):
        scene = scene.sort_values("timestamp")
        sample_groups = [
            (sample_token, g.copy())
            for sample_token, g in scene.groupby("sample_token", sort=False)
        ]
        sample_times = []
        sample_maps = []
        for sample_token, g in sample_groups:
            ts = int(g["timestamp"].iloc[0])
            sample_times.append(ts)
            sample_maps.append({
                r["instance_token"]: r
                for r in g.to_dict("records")
            })

        for i, (sample_token, current) in enumerate(sample_groups):
            current_records = current.to_dict("records")
            if len(current_records) < 2:
                continue

            future_indices = []
            for k in range(i + 1, len(sample_groups)):
                delta = (sample_times[k] - sample_times[i]) / 1_000_000.0
                if delta > LOOKAHEAD_SECONDS:
                    break
                if delta > 0:
                    future_indices.append(k)

            if not future_indices:
                continue

            for a_idx in range(len(current_records)):
                a = current_records[a_idx]
                ax, ay = float(a["x"]), float(a["y"])
                for b_idx in range(a_idx + 1, len(current_records)):
                    b = current_records[b_idx]
                    bx, by = float(b["x"]), float(b["y"])
                    dx_now, dy_now = bx - ax, by - ay
                    distance_now = float(np.hypot(dx_now, dy_now))
                    if distance_now <= 1e-6 or distance_now > CURRENT_RADIUS_METERS:
                        continue

                    id_a, id_b = a["instance_token"], b["instance_token"]
                    future_distances = []
                    for k in future_indices:
                        ma, mb = sample_maps[k].get(id_a), sample_maps[k].get(id_b)
                        if ma is None or mb is None:
                            continue
                        future_distances.append(float(np.hypot(
                            float(mb["x"]) - float(ma["x"]),
                            float(mb["y"]) - float(ma["y"])
                        )))
                    if not future_distances:
                        continue

                    future_min = min(future_distances)
                    if future_min <= 3.0:
                        label = 2
                    elif future_min <= 6.0:
                        label = 1
                    else:
                        label = 0

                    va = np.array([a.get("vx", np.nan), a.get("vy", np.nan)], dtype=float)
                    vb = np.array([b.get("vx", np.nan), b.get("vy", np.nan)], dtype=float)
                    if np.isfinite(va).all() and np.isfinite(vb).all():
                        rel_v = vb - va
                        closing = -float(np.dot(
                            np.array([dx_now, dy_now]), rel_v
                        ) / distance_now)
                        ttc = distance_now / closing if closing > 0.1 else np.nan
                        rvx, rvy = float(rel_v[0]), float(rel_v[1])
                    else:
                        closing, ttc, rvx, rvy = np.nan, np.nan, np.nan, np.nan

                    rows.append({
                        "scene_token": scene_token,
                        "sample_token": sample_token,
                        "timestamp": int(a["timestamp"]),
                        "object_1": id_a,
                        "object_2": id_b,
                        "category_1": a["category"],
                        "category_2": b["category"],
                        "distance_now_m": distance_now,
                        "relative_dx": dx_now,
                        "relative_dy": dy_now,
                        "relative_vx": rvx,
                        "relative_vy": rvy,
                        "closing_speed_mps": closing,
                        "ttc_now_s": ttc,
                        "length_1": float(a["length"]),
                        "width_1": float(a["width"]),
                        "length_2": float(b["length"]),
                        "width_2": float(b["width"]),
                        "future_min_distance_m": future_min,
                        "risk_label": label,
                        "risk_name": {0: "Low", 1: "Medium", 2: "High"}[label]
                    })

    result = pd.DataFrame(rows)
    if result.empty:
        raise RuntimeError("No pair records were created. Check annotations and look-ahead window.")
    target = FEATURES / "future_pair_risk_dataset.csv"
    result.to_csv(target, index=False)
    print("Saved:", target)
    print("Rows:", len(result))
    print("Scenes:", result["scene_token"].nunique())
    print("Risk classes:\n", result["risk_name"].value_counts())
    print("Future minimum distance is the target basis; it is excluded from model inputs.")

if __name__ == "__main__":
    main()
