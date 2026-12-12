# Comparative Evaluation of Event–Frame Fusion Architectures for Automotive Object Detection

Grant Wang, Lily Bentacu, Raphael Allusson, Robert Roe

University of Michigan Rob 535: Self-Driving Cars: Perception and Control

## Overview

This repository accompanies our comparative evaluation of three event–frame fusion architectures for automotive object detection:

- **EFH:** Event-Fused Hybrid ANN–SNN Architecture
- **SODFormer:** Streaming Object Detection with Transformers
- **FAOD:** Frequency-Adaptive Low-Latency Object Detection

We evaluate pretrained implementations on the PKU-DAVIS-SOD dataset under normal, motion-blur, and low-light conditions.

This repository contains our experimental configurations, adapted preprocessing and evaluation scripts, and instructions for reproducing the results. Original model implementations and pretrained checkpoints are obtained from their respective authors.

## Original Implementations

| Model | Repository | Paper |
|---|---|---|
| EFH | [GitHub](https://github.com/zhangcj13/EFH) | [Paper](https://ieeexplore.ieee.org/document/11386767) |
| SODFormer | [GitHub](https://github.com/dianzl/SODFormer) | [Paper](https://arxiv.org/abs/2308.04047) |
| FAOD | [GitHub](https://github.com/Hatins/FAOD-master) | [Paper](https://arxiv.org/abs/2412.04149) |

## Dataset

All experiments use the PKU-DAVIS-SOD test split.

The dataset contains conventional intensity frames and asynchronous events captured using a DAVIS346 sensor. It includes three object classes: vehicles, pedestrians, and two-wheelers.

Dataset acquisition instructions are available in the [official SODFormer repository](https://github.com/dianzl/SODFormer).

Only the test split and corresponding annotations are required for reproducing our evaluation. Training and validation splits are not required unless retraining the models.

Our EFH evaluation pipeline extracted 56,001 frame pairs:

| Condition | Frame pairs |
|---|---:|
| Normal | 35,430 |
| Motion blur | 11,848 |
| Low light | 8,723 |
| Total | 56,001 |

## Experimental Environment
The architectures were evaluated using a GPU-enabled CAEN workstation in the George G. Brown Laboratory at the University of Michigan.

Separate Conda environments were used to accommodate model-specific dependencies within Windows Subsystem for Linux (WSL).

## Reproduction Instructions

### EFH

Follow the installation instructions in the original EFH repository. Our evaluation differs from the original implementation by directly processing the HDF5 representation of PKU-DAVIS-SOD.

See [EFH reproduction instructions](EFH/README.md) for dependency modifications, checkpoint configuration, and evaluation commands.

### SODFormer

Follow the original SODFormer repository's environment setup and dataset preparation instructions.

- [Original implementation](https://github.com/dianzl/SODFormer)
- [PKU-DAVIS-SOD Dataset (OpenI)](https://git.openi.org.cn/LiDianze/PKU-DAVIS-SOD)
- [Pretrained checkpoint (OpenI)](https://git.openi.org.cn/attachments/406139dd-81bf-4287-a465-ad92eb46839a?type=0)

See [SODFormer reproduction instructions](SODFormer/README.md) for our experimental configuration and condition-specific evaluation procedure.

### FAOD

Follow the original FAOD repository's installation and dataset preparation instructions.

## Results

Detection accuracy is reported using COCO mAP, averaged over IoU thresholds from 0.50 to 0.95.

| Model | Overall | Normal | Motion Blur | Low Light |
|---|---:|---:|---:|---:|
| EFH | 24.93 | 27.42 | 20.98 | 18.36 |
| SODFormer | 19.82 | 23.35 | 17.03 | 11.83 |
| FAOD | **30.50** | **33.74** | **26.68** | **20.93** |

### Relative Performance Degradation

Lower values indicate smaller relative degradation from normal-condition accuracy.

| Model | Motion Blur | Low Light |
|---|---:|---:|
| EFH | 23.49% | **33.04%** |
| SODFormer | 27.07% | 49.34% |
| FAOD | **20.92%** | 37.97% |

FAOD achieves the highest absolute detection accuracy across all evaluated conditions. EFH exhibits the smallest relative performance degradation under low illumination.

## Limitations

The architectures were evaluated using different pretrained checkpoints and model-specific preprocessing pipelines. Consequently, the effects of individual architectural components cannot be isolated.

Exact equivalence between our adapted EFH preprocessing pipeline and the original implementation has not been established.

Computational efficiency, energy consumption, and inter-frame detection performance were not systematically evaluated.

## Acknowledgments

We acknowledge the original authors of EFH, SODFormer, FAOD, and PKU-DAVIS-SOD for making their implementations and research resources available.

The original implementations, datasets, and pretrained checkpoints remain subject to their respective licenses.

We thank Professor Alan Papalia and the Rob 535 teaching staff for their support throughout the class