import pandas as pd
from nuscenes.nuscenes import NuScenes
from config import NUSCENES, VERSION, PROCESSED

def main():
    root = NUSCENES / VERSION
    if not root.exists():
        raise FileNotFoundError(f"Dataset folder not found: {root}")
    nusc = NuScenes(version=VERSION, dataroot=str(NUSCENES), verbose=True)
    anns, sensors = [], []
    for inst in nusc.instance:
        category = nusc.get("category", inst["category_token"])["name"]
        token = inst["first_annotation_token"]
        while token:
            a = nusc.get("sample_annotation", token)
            s = nusc.get("sample", a["sample_token"])
            anns.append(dict(instance_token=inst["token"], sample_token=a["sample_token"],
                scene_token=s["scene_token"], category=category, timestamp=s["timestamp"],
                x=a["translation"][0], y=a["translation"][1], z=a["translation"][2],
                length=a["size"][0], width=a["size"][1], height=a["size"][2]))
            token = a["next"]
    for s in nusc.sample:
        for channel, token in s["data"].items():
            d = nusc.get("sample_data", token)
            c = nusc.get("calibrated_sensor", d["calibrated_sensor_token"])
            pose = nusc.get("ego_pose", d["ego_pose_token"])
            sensor = nusc.get("sensor", c["sensor_token"])
            sensors.append(dict(sample_token=s["token"], scene_token=s["scene_token"],
                channel=channel, modality=sensor["modality"], filename=d["filename"],
                timestamp=d["timestamp"], is_key_frame=d["is_key_frame"],
                calibration_translation=str(c["translation"]),
                calibration_rotation=str(c["rotation"]),
                ego_translation=str(pose["translation"]), ego_rotation=str(pose["rotation"])))
    pd.DataFrame(anns).to_csv(PROCESSED / "nuscenes_annotations.csv", index=False)
    pd.DataFrame(sensors).to_csv(PROCESSED / "nuscenes_sensor_metadata.csv", index=False)
    print("Saved annotations:", len(anns), "| sensor records:", len(sensors))
if __name__ == "__main__":
    main()
