#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov  6 18:48:32 2026

@author: nitaishah
"""


import cv2
import numpy as np
import matplotlib.pyplot as plt
import csv

# =====================================================
# 1. PATHS
# =====================================================

image_dir = "/Users/nitaishah/Desktop/UAV_Stereo/Sample_Images/"
gt_dir = "/Users/nitaishah/Desktop/UAV_Stereo/Sample_Groundtruth/"
output_dir = "/Users/nitaishah/Desktop/UAV_Stereo/Visualizations/"

image_ids = ["0001", "0025", "0051", "0075", "0101", "0125"]


# =====================================================
# 2. STEREO SGBM PARAMETERS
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


# =====================================================
# 3. PROCESS ALL IMAGE PAIRS
# =====================================================

results = []

for image_id in image_ids:

    print(f"\nProcessing image {image_id}...")

    # Load images
    left = cv2.imread(image_dir + image_id + "_L.png")
    right = cv2.imread(image_dir + image_id + "_R.png")

    gt = cv2.imread(
        gt_dir + "dis" + image_id + "_L.pfm",
        cv2.IMREAD_UNCHANGED
    )

    if left is None or right is None or gt is None:
        print(f"Missing files for {image_id}")
        continue

    if gt.ndim == 3:
        gt = gt[:, :, 0]

    left_gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    right_gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

    if left_gray.shape != right_gray.shape or gt.shape != left_gray.shape:
        print(f"Dimension mismatch for {image_id}")
        continue

    # =================================================
    # 4. COMPUTE DISPARITY
    # =================================================

    disp = stereo.compute(
        left_gray, right_gray
    ).astype(np.float32) / 16.0

    # =================================================
    # 5. EVALUATION
    # =================================================

    gt_mask = np.isfinite(gt) & (gt > 0)

    # Exclude invalid left search border
    gt_mask[:, :min_disp + num_disp] = False

    pred_mask = np.isfinite(disp) & (disp >= min_disp)

    valid = gt_mask & pred_mask

    if not np.any(gt_mask) or not np.any(valid):
        print(f"No valid evaluation pixels for {image_id}")
        continue

    error = np.abs(disp - gt)

    mae = np.mean(error[valid])
    rmse = np.sqrt(np.mean(error[valid] ** 2))

    bad3 = 100 * np.mean(error[valid] > 3)

    coverage = 100 * np.mean(pred_mask[gt_mask])

    bad3_all = 100 * np.mean(
        (~pred_mask[gt_mask]) |
        (error[gt_mask] > 3)
    )

    gt_in_range = 100 * np.mean(
        (gt[gt_mask] >= min_disp) &
        (gt[gt_mask] < min_disp + num_disp)
    )

    results.append([
        image_id, mae, rmse, bad3,
        coverage, bad3_all, gt_in_range
    ])

    print(f"MAE:          {mae:.3f} px")
    print(f"RMSE:         {rmse:.3f} px")
    print(f"Bad-3:        {bad3:.2f}%")
    print(f"Coverage:     {coverage:.2f}%")
    print(f"Bad-3 All:    {bad3_all:.2f}%")
    print(f"GT in range:  {gt_in_range:.2f}%")

    # =================================================
    # 6. VISUALIZATION
    # =================================================

    # Remove invalid disparities from display
    disp_vis = disp.copy()
    disp_vis[~pred_mask] = np.nan

    gt_vis = gt.astype(np.float32).copy()
    gt_vis[~np.isfinite(gt_vis) | (gt_vis <= 0)] = np.nan

    error_vis = np.where(valid, error, np.nan)

    # Automatically scale disparity visualization
    # using the ground truth of each image.
    # Both prediction and GT use the SAME color limits.

    vmin = np.nanpercentile(gt_vis, 2)
    vmax = np.nanpercentile(gt_vis, 98)

    print(f"Visualization range: {vmin:.2f} - {vmax:.2f} px")

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    # Left RGB
    axes[0, 0].imshow(
        cv2.cvtColor(left, cv2.COLOR_BGR2RGB)
    )
    axes[0, 0].set_title("Left RGB")

    # Ground truth
    im1 = axes[0, 1].imshow(
        gt_vis,
        cmap="turbo",
        vmin=vmin,
        vmax=vmax
    )
    axes[0, 1].set_title("Ground Truth Disparity")
    fig.colorbar(im1, ax=axes[0, 1], label="Disparity (px)")

    # Predicted disparity
    im2 = axes[1, 0].imshow(
        disp_vis,
        cmap="turbo",
        vmin=vmin,
        vmax=vmax
    )
    axes[1, 0].set_title("StereoSGBM Disparity")
    fig.colorbar(im2, ax=axes[1, 0], label="Disparity (px)")

    # Absolute error
    im3 = axes[1, 1].imshow(
        error_vis,
        cmap="magma",
        vmin=0,
        vmax=20
    )
    axes[1, 1].set_title("Absolute Disparity Error")
    fig.colorbar(im3, ax=axes[1, 1], label="Error (px)")

    for ax in axes.flat:
        ax.axis("off")

    fig.suptitle(
        f"Image {image_id} | MAE: {mae:.3f} px | "
        f"Coverage: {coverage:.2f}%",
        fontsize=14
    )

    plt.tight_layout()

    plt.savefig(
        output_dir + f"sgbm_{image_id}.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.show()


# =====================================================
# 7. FINAL RESULTS TABLE
# =====================================================

print("\n" + "=" * 90)
print("STEREO SGBM - RESULTS SUMMARY")
print("=" * 90)

print(
    f"{'Image':<10} {'MAE':<10} {'RMSE':<10} "
    f"{'Bad-3':<10} {'Coverage':<12} "
    f"{'Bad-3 All':<12} {'GT in Range':<12}"
)

for r in results:
    print(
        f"{r[0]:<10} {r[1]:<10.3f} {r[2]:<10.3f} "
        f"{r[3]:<10.2f} {r[4]:<12.2f} "
        f"{r[5]:<12.2f} {r[6]:<12.2f}"
    )

if results:
    avg = np.mean(np.array([r[1:] for r in results]), axis=0)

    print("-" * 90)
    print(
        f"{'AVERAGE':<10} {avg[0]:<10.3f} {avg[1]:<10.3f} "
        f"{avg[2]:<10.2f} {avg[3]:<12.2f} "
        f"{avg[4]:<12.2f} {avg[5]:<12.2f}"
    )

    # Save results to CSV
    with open(output_dir + "sgbm_results.csv", "w", newline="") as f:
        writer = csv.writer(f)

        writer.writerow([
            "Image",
            "MAE_px",
            "RMSE_px",
            "Bad3_valid_pct",
            "Coverage_pct",
            "Bad3_all_pct",
            "GT_in_search_range_pct"
        ])

        writer.writerows(results)

    print("\nResults saved successfully.")
