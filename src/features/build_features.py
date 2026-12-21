import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from config import PROCESSED, FEATURES

DYNAMIC = ["vehicle.car","vehicle.truck","vehicle.bus.rigid","vehicle.bus.bendy",
"vehicle.motorcycle","vehicle.bicycle","human.pedestrian.adult","human.pedestrian.child",
"human.pedestrian.construction_worker","human.pedestrian.police_officer"]

def main():
    p = PROCESSED / "nuscenes_annotations.csv"
    if not p.exists():
        raise FileNotFoundError("Run python -m src.data.extract_nuscenes first")
    df = pd.read_csv(p).sort_values(["instance_token","timestamp"]).copy()
    g = df.groupby("instance_token", sort=False)
    df["dt"] = g["timestamp"].diff() / 1e6
    df["dx"] = g["x"].diff()
    df["dy"] = g["y"].diff()
    df["vx_est"] = df["dx"] / df["dt"]
    df["vy_est"] = df["dy"] / df["dt"]
    df["speed_est"] = np.hypot(df["vx_est"], df["vy_est"])
    df["accel_est"] = g["speed_est"].diff() / df["dt"]
    df.replace([np.inf,-np.inf], np.nan, inplace=True)
    df.to_csv(FEATURES / "object_trajectory_features.csv", index=False)
    dyn = df[df.category.isin(DYNAMIC)].copy()
    dyn.to_csv(FEATURES / "dynamic_road_user_features.csv", index=False)
    pairs = []
    for sample_token, group in dyn.groupby("sample_token"):
        group = group.reset_index(drop=True)
        if len(group) < 2: continue
        xy = group[["x","y"]].to_numpy()
        dm = cdist(xy, xy)
        for i in range(len(group)):
            for j in range(i+1, len(group)):
                d = float(dm[i,j])
                if 1e-6 < d <= 20:
                    a,b = group.iloc[i],group.iloc[j]
                    dx,dy = b.x-a.x,b.y-a.y
                    row = dict(sample_token=sample_token, scene_token=a.scene_token,
                        timestamp=a.timestamp, object_1=a.instance_token, object_2=b.instance_token,
                        category_1=a.category, category_2=b.category, distance_m=d,
                        relative_dx=dx, relative_dy=dy, length_1=a.length, width_1=a.width,
                        length_2=b.length, width_2=b.width)
                    if pd.notna(a.vx_est) and pd.notna(b.vx_est):
                        rvx,rvy=b.vx_est-a.vx_est,b.vy_est-a.vy_est
                        closing=-(dx*rvx+dy*rvy)/d
                        row.update(relative_vx=rvx,relative_vy=rvy,closing_speed_mps=closing,
                                   ttc_s=d/closing if closing>0.1 else np.nan)
                    else:
                        row.update(relative_vx=np.nan,relative_vy=np.nan,
                                   closing_speed_mps=np.nan,ttc_s=np.nan)
                    pairs.append(row)
    pairdf=pd.DataFrame(pairs)
    if not pairdf.empty:
        pairdf["risk_label"]=np.select([
            (pairdf.distance_m<=5)&pairdf.ttc_s.between(0,3),
            (pairdf.distance_m<=8)&pairdf.ttc_s.between(0,5),
            pairdf.distance_m<=5],[2,1,1],default=0)
        pairdf["risk_name"]=pairdf.risk_label.map({0:"Low",1:"Medium",2:"High"})
    pairdf.to_csv(FEATURES / "object_pair_risk_features.csv",index=False)
    print("Trajectory rows:",len(df),"dynamic rows:",len(dyn),"nearby pairs:",len(pairdf))
    if len(pairdf): print(pairdf.risk_name.value_counts())
if __name__ == "__main__": main()
