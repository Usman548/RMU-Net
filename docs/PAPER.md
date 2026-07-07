# Reference Paper

**RMU-Net: A Novel Residual Mobile U-Net Model for Brain Tumor Segmentation from MR Images**

- Authors: Muhammad Usman Saeed, Ghulam Ali, Wang Bin, et al.
- Journal: *Electronics* 2021, 10, 1962
- DOI: https://doi.org/10.3390/electronics10161962
- URL: https://www.mdpi.com/2079-9292/10/16/1962

## Method summary

| Component | Description |
|-----------|-------------|
| Encoder | MobileNetV2 modified with residual blocks |
| Decoder | U-Net upsampling path with skip connections |
| Input | 4 MRI modalities (FLAIR, T1, T1ce, T2), resized to 224×224 |
| Output | Pixel-wise segmentation (ET, WT, TC regions) |
| Loss | Cross-entropy (+ deep supervision on decoder) |
| Optimizer | Adam, lr = 0.0001 |
| Batch size | 16 crops |
| Epochs | 200 (early stopping patience 10) |
| Augmentation | Flip, rotation, scale + crop |

## Reported Dice scores (with augmentation)

| Dataset | WT | TC | ET |
|---------|----|----|-----|
| BraTS 2020 | 91.35% | 88.13% | 83.26% |
| BraTS 2019 | 91.76% | 91.23% | 83.19% |
| BraTS 2018 | 90.80% | 86.75% | 79.36% |

## Dataset

Download BraTS data from the [BraTS challenge portal](https://www.synapse.org/#!Synapse:syn25829067/wiki/610118).

Expected layout:

```
data/BraTS2020/Training/
  BraTS20_Training_001/
    BraTS20_Training_001_flair.nii.gz
    BraTS20_Training_001_t1.nii.gz
    BraTS20_Training_001_t1ce.nii.gz
    BraTS20_Training_001_t2.nii.gz
    BraTS20_Training_001_seg.nii.gz
  ...
```
