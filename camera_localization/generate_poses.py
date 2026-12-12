import csv
import numpy as np
from pathlib import Path

BASE = Path("/scratch/user/nitaishah/UAVSegmentationModel/monocular_depth")
DATA = Path("/scratch/user/nitaishah/SemanticDrone/SeeAndSay")

VIDEO = "vid_11"

csv_path = DATA / "telemetry" / f"{VIDEO}.csv"
out = BASE / "outputs" / "temporal_mapping" / VIDEO
out.mkdir(parents=True, exist_ok=True)

with csv_path.open() as f:
    rows = sorted(
        csv.DictReader(f),
        key=lambda r: int(r["source_frame"])
    )

# ----------------------------------------
# 1. GPS reference
# ----------------------------------------

lat0 = np.deg2rad(float(rows[0]["lat"]))
lon0 = np.deg2rad(float(rows[0]["lon"]))
alt0 = float(rows[0]["abs_alt_m"])

EARTH_RADIUS = 6371000.0

def gps_to_enu(lat, lon, alt):
    lat = np.deg2rad(lat)
    lon = np.deg2rad(lon)

    east = EARTH_RADIUS * np.cos(lat0) * (lon - lon0)
    north = EARTH_RADIUS * (lat - lat0)
    up = alt - alt0

    return np.array([east, north, up])


# ----------------------------------------
# 2. Rotation matrices
# ----------------------------------------

def Rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([
        [1, 0, 0],
        [0, c, -s],
        [0, s, c]
    ])

def Ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([
        [c, 0, s],
        [0, 1, 0],
        [-s, 0, c]
    ])

def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([
        [c, -s, 0],
        [s, c, 0],
        [0, 0, 1]
    ])


# North-East-Down -> East-North-Up
R_enu_ned = np.array([
    [0, 1, 0],
    [1, 0, 0],
    [0, 0, -1]
])

# Optical camera axes:
# Right, Down, Forward
#
# Gimbal axes:
# Forward, Right, Down
R_gimbal_camera = np.array([
    [0, 0, 1],
    [1, 0, 0],
    [0, 1, 0]
])


def camera_rotation(roll, pitch, yaw):
    roll, pitch, yaw = np.deg2rad([roll, pitch, yaw])

    R_ned_gimbal = Rz(yaw) @ Ry(pitch) @ Rx(roll)

    return R_enu_ned @ R_ned_gimbal @ R_gimbal_camera


def make_transform(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


# ----------------------------------------
# 3. Generate poses
# ----------------------------------------

frame_ids = []
timestamps = []
positions = []

poses_world_yaw = []
poses_relative_yaw = []

for row in rows:

    frame = int(row["source_frame"])

    t = gps_to_enu(
        float(row["lat"]),
        float(row["lon"]),
        float(row["abs_alt_m"])
    )

    roll = float(row["gimbal_roll_deg"])
    pitch = float(row["gimbal_pitch_deg"])
    yaw = float(row["gimbal_yaw_deg"])
    heading = float(row["heading_deg"])

    # Hypothesis A: Earth-referenced yaw
    R_a = camera_rotation(roll, pitch, yaw)

    # Hypothesis B: Heading-relative yaw,
    # with earth-referenced pitch and roll
    R_b = camera_rotation(roll, pitch, heading + yaw)

    for R in [R_a, R_b]:
        assert np.all(np.isfinite(R))
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-8)
        assert np.isclose(np.linalg.det(R), 1.0)

    assert np.all(np.isfinite(t))

    frame_ids.append(frame)
    timestamps.append(float(row["time_s"]))
    positions.append(t)

    poses_world_yaw.append(make_transform(R_a, t))
    poses_relative_yaw.append(make_transform(R_b, t))


frame_ids = np.array(frame_ids)
positions = np.array(positions)
poses_world_yaw = np.array(poses_world_yaw)
poses_relative_yaw = np.array(poses_relative_yaw)

assert len(frame_ids) == 750
assert len(np.unique(frame_ids)) == 750

# ----------------------------------------
# 4. Save results
# ----------------------------------------

np.savez_compressed(
    out / "camera_poses_initial.npz",
    frame_ids=frame_ids,
    timestamps=np.array(timestamps),
    positions_enu=positions,
    T_wc_world_yaw=poses_world_yaw,
    T_wc_relative_yaw=poses_relative_yaw
)

with (out / "camera_trajectory.csv").open("w") as f:
    writer = csv.writer(f)
    writer.writerow(["source_frame", "time_s", "east", "north", "up"])

    for frame, timestamp, t in zip(
        frame_ids, timestamps, positions
    ):
        writer.writerow([frame, timestamp, *t])


# ----------------------------------------
# 5. Diagnostics
# ----------------------------------------

np.set_printoptions(precision=4, suppress=True)

print("Total frames:", len(frame_ids))
print("Position array:", positions.shape)
print("Pose array:", poses_world_yaw.shape)

print("\nFirst frame:", frame_ids[0])
print(poses_world_yaw[0])

print("\nLast frame:", frame_ids[-1])
print(poses_world_yaw[-1])

print("\nPosition minimum:", positions.min(axis=0))
print("Position maximum:", positions.max(axis=0))

print("\nFirst camera optical axis:")
print(poses_world_yaw[0, :3, 2])

print("\nLast camera optical axis:")
print(poses_world_yaw[-1, :3, 2])

print("\nAll rotation matrix checks passed.")
print("Saved to:", out)
