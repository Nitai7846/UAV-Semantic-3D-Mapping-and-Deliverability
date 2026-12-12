# UAV Semantic 3D Mapping and Deliverability

An end-to-end UAV perception pipeline combining aerial semantic segmentation, monocular depth estimation, multi-frame 3D reconstruction, persistent semantic mapping and dynamic delivery-zone assessment.

Developed as an independent computer vision project using Texas A&M University's High Performance Research Computing resources.


## Project Highlights

- **14,094 images** across four aerial datasets, harmonized into 11 semantic classes.
- **70% test mIoU** using fine-tuned EoMT-DINOv3.
- **3,041 mapped frames** across six core flight sequences, with additional urban path-flight experiments.
- **66.2% reduction in cross-frame alignment error** following robust depth-scale optimization.
- Persistent semantic surface mapping with separate dynamic obstacle observations.
- Geometry-aware delivery-zone detection, ranking and temporal hazard assessment.

## Experimental Demonstrations

The combined demonstrations show aerial imagery, projected delivery candidates, persistent semantic 3D maps, estimated drone trajectories and dynamic hazard status.

### Outdoor Environments — See&Say

#### Sequence 1 — vid_10

https://github.com/user-attachments/assets/7df3c17b-36b7-4a98-9d83-4d9920ab53cd

#### Sequence 2 — vid_11

https://github.com/user-attachments/assets/36d6a956-69d6-47b5-b129-d3328c971c84

#### Sequence 3 — vid_12

https://github.com/user-attachments/assets/35237f99-70f3-4b08-837c-a54d55d1cf0b

Source imagery: See&Say — Ghazanfari and Wei (2026).

### Urban Environments — MESSI

#### Sequence 1 — 100_0006

https://github.com/user-attachments/assets/4ed3856a-b405-4d14-90ec-53dbc90e52c1

#### Sequence 2 — 100_0031

https://github.com/user-attachments/assets/bc056026-1b65-4370-9c6e-aec3fc70aa6c

#### Sequence 3 — 100_0036

https://github.com/user-attachments/assets/6949d23a-3fc4-4f2e-939e-94f079e25884

Source imagery: MESSI — Pinkovich et al. (2025), CC BY-NC-SA 3.0. Visualizations are derived from the original dataset.



## System Architecture

```mermaid
flowchart TD
    A[Aerial RGB] --> B[EoMT-DINOv3 Segmentation]
    A --> C[MoGe2-Aerial Depth and Intrinsics]
    B --> D[Semantic 3D Reconstruction]
    C --> D
    E[GPS and Gimbal Telemetry] --> F[Camera Localization]
    D --> G[Robust Depth-Scale Optimization]
    F --> G
    G --> H[Persistent Static Voxel Fusion]
    G --> I[Dynamic Hazard Observations]
    H --> J[Geometric Surface Assessment]
    J --> K[Ranked Delivery Candidates]
    I --> K
    K --> L[Temporal Deliverability Status]
```

## Technical Report

[View the Technical Report (PDF)](docs/Technical_Report.pdf)

The report provides a technical overview of the perception
pipeline, methodology, experimental results and limitations.

## Semantic Segmentation

Four aerial datasets were combined into a unified semantic taxonomy. Three segmentation architectures were fine-tuned and evaluated using identical dataset splits.

| Model | Test mIoU |
|---|---:|
| SegFormer-B0 | 56.95% |
| Mask2Former + Swin-S | 67.86% |
| **EoMT-DINOv3** | **70.00%** |

EoMT-DINOv3 was selected for downstream semantic reconstruction and mapping.

## Semantic 3D Reconstruction

Pretrained MoGe2-Aerial predicts depth and camera intrinsics from monocular aerial imagery. Semantic predictions are back-projected into 3D, producing class-labeled point clouds.

GPS and gimbal telemetry provide initial camera poses, while SIFT correspondences and robust least-squares optimization improve cross-frame geometric consistency.

## Delivery-Zone Assessment

Potential delivery locations are evaluated using:

- Cloth Simulation Filtering for ground extraction.
- Semantic surface eligibility.
- RANSAC plane fitting.
- Surface slope and roughness.
- Footprint and obstacle clearance.
- Temporal dynamic hazard observations.

People, animals and vehicles are maintained separately from the persistent static map. Candidate status is updated as dynamic hazards are observed.

## Exploratory Stereo Reconstruction

An additional exploratory implementation investigates stereo disparity estimation using OpenCV StereoSGBM, depth recovery, semantic point-cloud fusion and delivery-zone assessment.

This branch is separate from the final monocular perception pipeline.

## Repository Structure

| Directory | Description |
|---|---|
| `UAVSemanticSegmentation/` | Unified taxonomy, dataset preparation, model training and evaluation |
| `UAVSegmentationModel/` | Monocular depth, semantic reconstruction, localization, mapping and deliverability |
| `StereoReconstruction/` | Exploratory stereo perception pipeline |

## Limitations

The project is an offline experimental perception system. Absolute metric geometry and telemetry-based camera poses have not been independently validated. Delivery candidates represent algorithmic assessments rather than certified safe delivery locations.

## Acknowledgments and References

### Datasets

- **See&Say:** Mahyar Ghazanfari and Peng Wei. *See&Say: Vision Language Guided Safe Zone Detection for Autonomous Package Delivery Drones*, 2026. [Paper](https://arxiv.org/abs/2604.13292) | [Dataset](https://huggingface.co/datasets/Mahyar-79/see-and-say)
- **MESSI:** Barak Pinkovich, Boaz Matalon, Ehud Rivlin and Hector Rotstein. *MESSI: A Multi-Elevation Semantic Segmentation Image Dataset of an Urban Environment*, TMLR, 2025. [Dataset and paper](https://github.com/messi-dataset/messi-dataset) | [License](https://creativecommons.org/licenses/by-nc-sa/3.0/)
- **Semantic Drone Dataset:** Graz University of Technology. [Dataset and usage terms](https://ivc.tugraz.at/research-project/semantic-drone-dataset/)
- **UAVid++:** Vivian Chiciudean, Sergiu Nedevschi and Florin Oniga. [Project](https://vivichiciudean.github.io/uavidplusplus/) | [Dataset](https://huggingface.co/datasets/vivianchiciudean/uavidplusplus)
- **UAVStereo:** [Dataset](https://github.com/rebecca0011/UAVStereo) | [Paper](https://arxiv.org/abs/2302.10082)

### Models and External Implementations

- [EoMT](https://github.com/tue-mps/eomt)
- [DINOv3](https://github.com/facebookresearch/dinov3)
- [AerialMetric / MoGe2-Aerial](https://github.com/kuieless/AerialMetric)
- [MoGe](https://github.com/microsoft/MoGe)

All original datasets and third-party models remain subject to their respective licenses.



