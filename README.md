# FuseDiff

This is the official implementation of the paper **"Fusion and Diffusion for Timestep-Aware UAV Shadow Removal"**.

## TODO

- [x] Release shadow removal inference code.
- [x] Release inference efficiency evaluation code.
- [x] Release pretrained models.
- [x] Release inference log.

## Overview

Shadow removal in uncrewed aerial vehicle (UAV) imagery faces two key challenges:

- **Lack of explicit coarse-to-fine restoration modeling:** Existing methods often lack explicit control over the progressive transition from global illumination correction to fine-grained texture recovery.

- **Lack of unified stage-wise coordination:** Restoration stages are often processed independently, without a unified mechanism to coordinate illumination correction and texture refinement throughout the restoration process.

FuseDiff consists of three key components:

- **Self-Supervised Inpainting Pretraining:** Learns structural and textural priors from shadow-free images without requiring paired supervision.
- **Timestep-Aware Dynamic Fusion (TADFuse):** Progressively integrates illumination and texture features under timestep guidance.
- **Coarse-to-Fine Diffusion (C2FDiff):** Refines coarse restoration results through conditional diffusion sampling.

![FuseDiff_framework](./FuseDiff_framework.png "FuseDiff_framework")

## Requirements

The implementation is based on Python and PyTorch.

Install the required dependencies using:

```bash
pip install -r requirements.txt
```

## Datasets

The datasets used in our experiments are provided below.

- UAV-SC: [ESC-Net](https://github.com/fzzfRS/ESC_Net)
- SRGTA: [RMMamba](https://github.com/xgd-cj/RMMamba)
- RS-SynShadow: [RS-GSSR](https://fzzfrs.github.io/RS-GSSR/#resources)

The current framework requires corresponding shadow masks as input. Since the UAV-SC dataset does not provide official shadow masks, we release the test masks used in our experiments available in [Google Drive](https://drive.google.com/file/d/1os8pLG30hZvoEcdtni4q6OU75h37mqI0/view?usp=drive_link).

## Pretrained Models

Please download the pretrained FuseDiff model and place it in the designated checkpoint directory.

- **FuseDiff:** [Google Drive](https://drive.google.com/file/d/1b2i2vOQOqs9Kotvc4-oR9rySnx-bsae9/view?usp=drive_link)

## Inference

### 1. Shadow Removal Inference

To perform shadow removal using the pretrained model, run:

```bash
python shadow_removal/test.py --config 'config_UAV-SC.yml'
```

### 2. Inference Efficiency Evaluation

To evaluate the inference efficiency of the model, first crop the test images into tiles and generate the corresponding data list. Then, run inference and stitch the predicted tiles back into full-resolution images:

```bash
python tools/crop_tiles.py --images [PATH_OF_SHADOWED_IMAGES] --masks [PATH_OF_MASK] --gt [PATH_OF_SHADOWFREE_IMAGES] --output shadow_removal/data/UAV-SC/test/tiles

python shadow_removal/data/data_list.py

python shadow_removal/test.py --config 'config_UAV-SC_tiles.yml'

python tools/stitch_tiles.py
```

## References
Our implementation is based on [Inpaint4shadow](https://github.com/tsingqguo/inpaint4shadow.git). We would like to thank them.

## Citation
If this work aids your research, we would appreciate a kindly citation:
```
@ARTICLE{11840125,
  author={Dong, Jian and He, Zhi and Liu, Shuang and Zhao, Di},
  journal={IEEE Transactions on Geoscience and Remote Sensing}, 
  title={Fusion and Diffusion for Timestep-Aware UAV Shadow Removal}, 
  year={2026},
  volume={},
  number={},
  pages={1-1},
  keywords={Shadow mapping;Autonomous aerial vehicles;Modeling;Lighting;Conferences;Training;Computer vision;Computers;Measurement;Noise reduction;Shadow removal;self-supervised pretraining;diffusion model;timestep-aware fusion;uncrewed aerial vehicle},
  doi={10.1109/TGRS.2026.3761848}}
```
