# Source overview

Selected original implementations of the UAV semantic 3D mapping and deliverability project. The main pipeline is monocular; the stereo branch is exploratory.

| Directory | Contents |
|---|---|
| [`semantic_segmentation`](semantic_segmentation/) | Unified dataset loader and label remapping; SegFormer, Mask2Former and EoMT-DINOv3 model construction, training, evaluation and EoMT inference. |
| [`monocular_depth`](monocular_depth/) | MoGe2-Aerial integration and a representative MESSI inference workflow. |
| [`semantic_reconstruction`](semantic_reconstruction/) | Semantic back-projection, point-cloud export and batch fusion of depth and semantic predictions. |
| [`camera_localization`](camera_localization/) | Telemetry-based pose estimation, SIFT matching and robust depth-scale optimization for outdoor and urban flights. |
| [`temporal_mapping`](temporal_mapping/) | Persistent voxel fusion and MESSI vertical/path-flight mapping and sequence preparation. |
| [`deliverability`](deliverability/) | CSF ground extraction, geometric candidate scoring, V3 temporal hazard assessment and combined renderers. |
| [`stereo_reconstruction`](stereo_reconstruction/) | Exploratory stereo disparity, depth reconstruction and semantic fusion. |
| [`configs`](configs/) | Unified 11-class taxonomy and four source label mappings. |

## Reading the implementation

- Start with `semantic_segmentation/training/train_eomt_dinov3.py` and `semantic_reconstruction/fusion_test12.py` for the learned perception and back-projection stages.
- `camera_localization/optimize_scales.py` contains the robust scale solver reused by the MESSI pose scripts. `temporal_mapping/fuse_temporal_voxels.py` contains the outdoor static fusion implementation and shared rendering utilities.
- `deliverability/delivery_zone_batch.py` contains single-frame surface assessment; `deliverability/score_fused_deliverability_v3.py` and `deliverability/render_temporal_deliverability_v3.py` implement the later fused-map scoring and hazard replay. The combined renderers produce the demonstration layout. `manual_pipeline.py` is retained because the MESSI inference code imports its visualization helpers.

This is a curated research source snapshot, organized by technical contribution. Original Python files are unchanged, including their original HPRC and local paths and import conventions. Some references therefore point to the original directory layout rather than the folders in this showcase. Sequence-specific copies, debugging utilities, older standalone renderers and execution scripts are omitted. It is not a standalone runnable distribution. No datasets, weights or raw telemetry are included. External models and datasets remain subject to their own licenses.
