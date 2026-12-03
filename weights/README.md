# Weights

Two checkpoints are needed. They are not in the repository (size); put them here as follows.

| file | what | size |
|---|---|---|
| `weights/DRIVE_unet.pth` | ResNet-50 U-Net trained on DRIVE (source model for SGP-TTA vessel segmentation) | 130 MB |
| `third_party/MINIMA/weights/minima_roma.pth` | MINIMA-RoMa dense matcher (from the MINIMA release) | 446 MB |

- `DRIVE_unet.pth`: the DRIVE checkpoint released with SGP-TTA (https://github.com/Boa-Jang/SGP-TTA), download from [Google Drive](https://drive.google.com/drive/folders/1QS-IQ3GwHPEJgSvr_lJzYCkiFbkuqFcn?usp=drive_link) and put it in `weights/`.
- `minima_roma.pth`: see `third_party/MINIMA/weights/download.sh` or the MINIMA repository (https://github.com/LSXI7/MINIMA).
- RoMa's DINOv2 ViT-L backbone (`dinov2_vitl14_pretrain.pth`) is downloaded automatically by torch hub on first use.
