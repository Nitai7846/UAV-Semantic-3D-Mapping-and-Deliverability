#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov  6 19:21:13 2026

@author: nitaishah
"""


import cv2
import numpy as np
import matplotlib.pyplot as plt
import open3d as o3d

# =====================================================
# 1. LOAD IMAGES
# =====================================================

left = cv2.imread(
    "/Users/nitaishah/Desktop/UAV_Stereo/Sample_Images/0075_L.png"
)

right = cv2.imread(
    "/Users/nitaishah/Desktop/UAV_Stereo/Sample_Images/0075_R.png"
)

gt = cv2.imread(
    "/Users/nitaishah/Desktop/UAV_Stereo/Sample_Groundtruth/dis0075_L.pfm",
    cv2.IMREAD_UNCHANGED
)

assert left is not None and right is not None and gt is not None

if gt.ndim == 3:
    gt = gt[:, :, 0]

left_gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
right_gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

H, W = left_gray.shape

assert right_gray.shape == (H, W)
assert gt.shape == (H, W)


# =====================================================
# 2. CAMERA PARAMETERS (PROVISIONAL)
# =====================================================

f_mm = 35.0
sensor_width_mm = 36.0
baseline = 15.0

fx = (f_mm / sensor_width_mm) * W
fy = fx

cx = W / 2
cy = H / 2

print("fx:", fx)
print("fy:", fy)
print("Baseline:", baseline)


# =====================================================
# 3. STEREO SGBM
# =====================================================

min_disp = 64
num_disp = 224
block_size = 5

stereo = cv2.StereoSGBM_create(
    minDisparity=min_disp,
    numDisparities=num_disp,
    blockSize=block_size,
    P1=8 * block_size**2,
    P2=32 * block_size**2,
    uniquenessRatio=10,
    speckleWindowSize=100,
    speckleRange=2,
    disp12MaxDiff=1,
    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
)

pred = stereo.compute(
    left_gray, right_gray
).astype(np.float32) / 16.0


# =====================================================
# 4. VALID PIXELS
# =====================================================

gt_valid = np.isfinite(gt) & (gt > 0)
pred_valid = np.isfinite(pred) & (pred >= min_disp)

# Exclude the left search border
roi = np.zeros((H, W), dtype=bool)
roi[:, min_disp + num_disp:] = True

# Use identical pixels for GT and SGBM comparison
valid = gt_valid & pred_valid & roi

# Downsample pixels for faster point-cloud visualization
sample = np.zeros((H, W), dtype=bool)
sample[::2, ::2] = True

valid = valid & sample

print("3D points:", np.count_nonzero(valid))


# =====================================================
# 5. BACK-PROJECTION INTO 3D
# =====================================================

# Pixel coordinates
u, v = np.meshgrid(np.arange(W), np.arange(H))

# RGB colors
rgb = cv2.cvtColor(left, cv2.COLOR_BGR2RGB) / 255.0
colors = rgb[valid]

def create_point_cloud(disparity):

    # Depth from disparity
    Z = fx * baseline / disparity[valid]

    # Back-project pixels into 3D
    X = (u[valid] - cx) * Z / fx

    # Flip Y for intuitive Open3D visualization (+Y upward)
    Y = -(v[valid] - cy) * Z / fy

    points = np.column_stack((X, Y, Z))

    pcd = o3d.geometry.PointCloud()

    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    return pcd, Z


# Ground-truth reconstruction
pcd_gt, depth_gt = create_point_cloud(gt)

# StereoSGBM reconstruction
pcd_pred, depth_pred = create_point_cloud(pred)


# =====================================================
# 6. DEPTH ERROR
# =====================================================

depth_error = np.abs(depth_gt - depth_pred)

print("\n3D Reconstruction Results")
print("---------------------------")
print(f"GT median depth: {np.median(depth_gt):.3f} m")
print(f"SGBM median depth: {np.median(depth_pred):.3f} m")
print(f"Depth MAE: {np.mean(depth_error):.3f} m")
print(f"Depth RMSE: {np.sqrt(np.mean(depth_error**2)):.3f} m")

# These depth values are provisional, not verified metric accuracy.


# =====================================================
# 7. SAVE POINT CLOUDS
# =====================================================

output_dir = "/Users/nitaishah/Desktop/UAV_Stereo/Visualizations/"

o3d.io.write_point_cloud(
    output_dir + "pointcloud_0001_gt.ply",
    pcd_gt
)

o3d.io.write_point_cloud(
    output_dir + "pointcloud_0001_sgbm.ply",
    pcd_pred
)

print("\nPoint clouds saved.")


# =====================================================
# 8. VISUALIZE DEPTH MAPS
# =====================================================

gt_depth_map = np.full((H, W), np.nan, dtype=np.float32)
pred_depth_map = np.full((H, W), np.nan, dtype=np.float32)

gt_depth_map[valid] = depth_gt
pred_depth_map[valid] = depth_pred

vmin = np.nanpercentile(gt_depth_map, 2)
vmax = np.nanpercentile(gt_depth_map, 98)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

im1 = axes[0].imshow(
    gt_depth_map, cmap="turbo", vmin=vmin, vmax=vmax
)
axes[0].set_title("Ground Truth Depth")

im2 = axes[1].imshow(
    pred_depth_map, cmap="turbo", vmin=vmin, vmax=vmax
)
axes[1].set_title("StereoSGBM Depth")

for ax in axes:
    ax.axis("off")

fig.colorbar(im2, ax=axes, label="Provisional depth (m)")

plt.savefig(
    output_dir + "depth_comparison_0001.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()


# =====================================================
# 9. VISUALIZE 3D POINT CLOUDS
# =====================================================

axes_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
    size=15.0
)

print("\nOpening ground-truth point cloud...")

o3d.visualization.draw_geometries(
    [pcd_gt, axes_frame],
    window_name="Ground Truth 3D Reconstruction",
    width=1100,
    height=750
)

print("Opening StereoSGBM point cloud...")

o3d.visualization.draw_geometries(
    [pcd_pred, axes_frame],
    window_name="StereoSGBM 3D Reconstruction",
    width=1100,
    height=750
)
