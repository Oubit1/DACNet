# Data Augmentation Strategies for Semi-Supervised Medical Image Segmentation
by Jiahui Wang, Mingfeng Jiang*, Dongsheng Ruan, Yang Li, Zefeng Wang, Yongquan Wu, Tao Tan, Guang Yang, Senior Member, IEEE, Ling Xia
## Introduction
This repository is for our paper '[Data Augmentation Strategies for Semi-SupervisedMedical Image Segmentation]
## Requirements
This repository is based on Pytorch 1.9.1, CUDA11.1 and Python 3.6.5
## Usage
### Install
Clone the repo:
```shell
git clone https://github.com/Oubit1/DACNet.git 
```
### Dataset
We use [the dataset of 2018 Atrial Segmentation Challenge](http://atriaseg2018.cardiacatlas.org/).
We use [the dataset of Pancreas-CT](https://drive.google.com/file/d/1qzFUtkHx-46kFvHE7RAMhjAdo6dmn4iT/view?usp=sharing/).
We use [the dataset of ACDC](https://www.creatis.insa-lyon.fr/Challenge/acdc/databases.html/).
### Preprocess
If you want to process .nrrd data into .h5 data, you can use `code/dataloaders/preprocess.py`.
### Diffusion model
Our code is origin from [score-MRI](https://github.com/HJ-harry/score-MRI)
Follow the class and function definitions involved in this code[inverse_problem_solver_ACDC_2d.py] can be found under that link.
### Pretrained models
The pretrained models were provided in (https://pan.quark.cn/s/7821f1646ea8
提取码：1eef）
### Train
python ./code/train_DACNet_3d.py --dataset_name LA --model acnet3d_v2 --exp DACNet --labelnum 8 --gpu 0 --temperature 0.1 --max_iteration 16000
python ./code/train_DACNet_2d.py --dataset_name ACDC --model acnet2d_v3 --exp DACNet --labelnum 14 --gpu 0 --temperature 0.1 --max_iteration 30000

### Test
python ./code/test_3d.py --dataset_name LA --model acnet3d_v2 --exp DACNet --labelnum 8 --gpu 0
python ./code/test_2d.py --dataset_name ACDC --model acnet2d_v3 --exp DACNet --labelnum 14 --gpu 0

## Acknowledgements
Our code is origin from [UAMT](https://github.com/yulequan/UA-MT), [SASSNet](https://github.com/kleinzcy/SASSnet), [DTC](https://github.com/HiLab-git/DTC), and [MC-Net+](https://github.com/ycwu1997/MC-Net),and [CC-Net+](https://github.com/Cuthbert-Huang/CC-Net) Thanks to these authors for their excellent work.


## Method Overview

![DACNet architecture](assets/architecture.png)

*Overview of DACNet: crop-stitch augmentation for labeled data, diffusion reconstruction with Laplacian-pyramid fusion for unlabeled data, and a shared-encoder multi-decoder network guided by spatial and channel dual attention.*

## Results

![Qualitative comparison on LA](assets/results.png)

*Qualitative comparison on the left atrium (LA) dataset with 20% (top) and 10% (bottom) labeled data. DACNet produces segmentations closest to the ground truth (GT), reaching 91.72% Dice with 20% labeled data.*

## Paper

[Data Augmentation Strategies for Semi-Supervised Medical Image Segmentation](https://www.sciencedirect.com/science/article/pii/S0031320324008677), *Pattern Recognition*, 2025.

## Citation

```bibtex
@article{wang2025data,
  title={Data augmentation strategies for semi-supervised medical image segmentation},
  author={Wang, Jiahui and Ruan, Dongshen and Li, Yang and Wang, Zefeng and Wu, Yongquan and Tan, Tao and Yang, Guan and Jiang, Mingfeng},
  journal={Pattern Recognition},
  volume={159},
  pages={111116},
  year={2025}
}
```
