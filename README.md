# Ampere Data Mission

**Synthetic-to-real transfer for fisheye semantic segmentation with DINOv2**

This project studies how well a segmentation model trained on synthetic fisheye imagery transfers to real surround-view cameras for advanced driver assistance systems (ADAS). The experiments train on CARLA-generated SynWoodScape and evaluate on real WoodScape imagery. They examine label alignment, performance across the fisheye image, LiDAR-guided training, and the effect of adding labeled real frames.

![Six real WoodScape scenes shown as input images, ground-truth masks, predicted masks, overlays, and error maps](docs/figures/real-predictions.png)

*WoodScape predictions from the mixed-training model with a 40% real sampling ratio. The model captures large regions more reliably than thin markings and object boundaries. Source: thesis Figure 7.4.*

## Results at a glance

| Experiment | Evaluation setting | Reported result |
| --- | --- | --- |
| Synthetic-only transfer | Real WoodScape, full frame, thesis baseline | Mapped mIoU ≈ 0.300, versus ≈ 0.002 before taxonomy alignment |
| Central-field evaluation | Real WoodScape, focused analysis notebook | Priority-mIoU rose from **40.59%** full-frame to **48.27%** in the central region |
| LiDAR depth-weighted training | SynWoodScape test set and 267 real WoodScape frames | **0.5340** synthetic mIoU, **0.3440** real mIoU, and **68.13%** real pixel accuracy |
| Synthetic + real training | Reduced real validation subset, six epochs per candidate | Best tested ratio was **40% real**, with **0.2891** mIoU and **81.02%** pixel accuracy |

These runs use different checkpoints, splits, label spaces, or regions. Compare numbers within each experiment. The focused notebook records full-frame mIoU of 0.0078 before mapping and 0.2550 after mapping, while the thesis summarizes its baseline as approximately 0.002 and 0.300. The central-region Priority-mIoU result is reported in both sources.

## Data and model

- **[SynWoodScape](https://github.com/valeoai/SynWoodScape)** supplies simulated fisheye RGB images and semantic masks. The depth workflow also uses LiDAR point clouds and camera calibration.
- **[WoodScape](https://github.com/valeoai/WoodScape)** supplies real fisheye RGB frames and semantic labels from front, rear, left, and right surround-view cameras.
- **Taxonomy alignment** is required before scoring across domains. The focused evaluation maps synthetic predictions into the real label space with `SYN_TO_REAL`. The depth notebook maps supported real classes into the model's CARLA class IDs. Preserve the mapping and ignore-label conventions for the notebook you run.
- **[DINOv2](https://github.com/facebookresearch/dinov2)** supplies patch features from multiple transformer blocks. A lightweight fusion decoder combines them and upsamples to pixel-level logits. The focused baseline uses frozen ViT-B/14 features at 518 × 518. The mixed-training notebook configures a frozen ViT-S/14, and the depth experiment uses ViT-B/14 with its final two blocks fine-tuned.

![DINOv2 ViT-B/14 baseline pipeline with intermediate patch features, a multi-layer fusion decoder, and label mapping before evaluation](docs/figures/baseline-pipeline.png)

*Baseline architecture and evaluation pipeline. Source: thesis Figure 3.1.*

## Failure analysis and central field of view

IoU measures the overlap between predicted and labeled pixels for a class, divided by their union. **mIoU** averages class IoUs across the evaluation label set. **Priority-mIoU** focuses on road, lanemarks, person, and vehicles. Pixel accuracy is the fraction of evaluated pixels labeled correctly and can be dominated by frequent classes.

The focused analysis compares the full image with a centered circular mask that approximates a **90° field of view**. This changes which pixels are scored. Image-center radius measures position on the image plane, while the LiDAR analysis below uses distance in metres.

| Region | mIoU | Pixel accuracy | Priority-mIoU |
| --- | ---: | ---: | ---: |
| Full frame | 0.2550 | 82.69% | 40.59% |
| Central ≈90° | 0.2679 | 82.35% | 48.27% |
| Periphery | 0.2388 | 82.77% | 36.17% |

*Values are from Step 10 of the focused analysis notebook.*

![Bar charts comparing class IoUs and summary metrics across the full frame, central field of view, and periphery](docs/figures/central-fov.png)

*Central-region evaluation increases Priority-mIoU by 7.68 percentage points over full-frame scoring. Source: thesis Figure 8.1.*

![Heatmap and line plots showing segmentation IoU across five radial rings](docs/figures/radial-iou.png)

*Road and lanemark IoU fall sharply in the outer rings. Thin marks, object boundaries, and small people remain difficult. Source: thesis Figure 5.2.1.*

![WoodScape frames with labeled masks and attention rollout visualizations for the central field of view](docs/figures/attention-rollout.png)

*Attention rollout shows that the model still attends to peripheral patches where segmentation quality is weaker. The overlays are qualitative diagnostics. Source: thesis Figure 8.2.*

## LiDAR-guided training

The depth notebook projects LiDAR points onto fisheye RGB frames with camera calibration, builds sparse aligned depth maps, and weights the segmentation loss using distance. Model inference uses RGB. Distance-bin evaluation samples predictions and labels at the projected LiDAR locations.

![Depth-bin plots for segmentation accuracy, IoU, and projected LiDAR point count](docs/figures/depth-distance.png)

*Accuracy and mIoU decline with distance in the sampled pixels, and most projected points fall in the closest bin. Source: thesis Figure 6.5.*

The thesis reports near-range (<10 m) to far-range (>30 m) IoU ratios of **4.31×** for pedestrians and **4.36×** for vehicles within the depth-aware run. The experiment also changes backbone fine-tuning, so its score alone does not isolate the effect of depth weighting. The checked-in notebook uses depth thresholds of 10 m and 30 m with weights 2.0, 1.0, and 0.5. The thesis summary describes a different weighting configuration, so record the values used when rerunning.

## Mixed synthetic and real training

The ratio sweep varies the fraction of training samples drawn from real WoodScape under the same reduced training budget. It keeps the real training and held-out pairs separate and uses a reduced held-out subset for model selection.

| Real sampling ratio | Best validation mIoU | Pixel accuracy |
| ---: | ---: | ---: |
| 0% | 0.0310 | 9.87% |
| 10% | 0.1820 | 61.04% |
| 25% | 0.2493 | 76.18% |
| 40% | **0.2891** | **81.02%** |

![Line chart showing higher real validation mIoU at each tested real sampling ratio from 0% to 40%](docs/figures/mixing-ratio.png)

*The 40% real configuration reached about 9.3× the synthetic-only mIoU in this sweep. It was the highest ratio tested. Source: thesis Figure 7.1 and Table 7.1.*

## Run the notebooks

Clone the repository and open the notebook for the experiment you want to run. The repository contains notebook code and saved outputs. Obtain the datasets separately and supply a compatible trained segmentation checkpoint for the evaluation-only workflows. A DINOv2 backbone checkpoint alone is insufficient for those workflows.

```bash
git clone https://github.com/Faraz-NIT/Ampere-Data-Mission.git
cd Ampere-Data-Mission
```

Use a Jupyter-compatible Python environment with PyTorch, TorchVision, NumPy, Pillow, OpenCV, Matplotlib, pandas, seaborn, and tqdm as required by the notebook. Use GPU acceleration for training where available, and allow access to PyTorch Hub for DINOv2 weights. The notebooks use environment-specific paths and do not have a pinned dependency file.

| Notebook | Workflow and configuration |
| --- | --- |
| [Real-image evaluation](realimages__1_.ipynb) | Colab-oriented WoodScape inference and visualization. Set `REAL_IMG_DIR`, `REAL_MASK_DIR`, and the checkpoint paths, including `CKPT_PATH`. Use the model definition that matches the checkpoint. |
| [Focused transfer analysis](task4_Focused_synreal_seg_dissection_v1.ipynb) | Set `WOODSCAPE_ROOT`, `CHECKPOINT_PATH`, and `OUTPUT_DIR` in Step 1. Check the RGB and mask folders against your archive layout. Run Step 9 for mapped scores, Steps 10–12 for failure and spatial analysis, and Step 13 for test-time augmentation. |
| [Depth-aware LiDAR training](ch6_depth_aware_lidar__2___1_.ipynb) | Colab-oriented notebook with Google Drive archive inputs. Set the archive paths, dataset and calibration paths, and `cfg.out_dir`. Run projection and training before the qualitative, distance-bin, and real-frame evaluations. Set `REAL_IMG_DIR` and `REAL_LABEL_DIR` for the final real evaluation. |
| [Mixed-domain ratio sweep](dinov2-synthetic-to-real-transfer-analysis-updated.ipynb) | Replace the Kaggle defaults `SYN_ROOT` and `REAL_ROOT`. The notebook expects synthetic `rgb_images/` and `gtLabels/`, and real `rgb_images/` and `semantic_annotations/gtLabels/`. Run pairing, the ratio sweep, and the final visualizations. Outputs default to `ratio_sweep_outputs/`. |

When comparing results, keep the split, class mapping, ignore labels, checkpoint, and scoring region with the exported metrics. Small and rare classes, fisheye boundaries, and uneven LiDAR coverage limit the conclusions that can be drawn from the aggregate scores.

## Credits

Md Faraz Akhtar, Alek Coullon, Tianshi Wang, and Yuqin Zhou. Figures and thesis results are drawn from *Synthetic-to-Real Transfer Analysis for Fisheye Semantic Segmentation: Evaluation of DINOv2-Based Vision Transformer Models for ADAS Camera Systems*.

- [DINOv2: Learning Robust Visual Features without Supervision](https://openreview.net/forum?id=a68SUt6zFt)
- [WoodScape: A Multi-Task, Multi-Camera Fisheye Dataset for Autonomous Driving](https://openaccess.thecvf.com/content_ICCV_2019/html/Yogamani_WoodScape_A_Multi-Task_Multi-Camera_Fisheye_Dataset_for_Autonomous_Driving_ICCV_2019_paper.html)
