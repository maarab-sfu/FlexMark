# Retraining FlexMark

The original checkpoints (FlexMark encoder/decoder and the JPEG surrogate U-Net) are lost, so the
model has to be retrained. `train.py` is a portable version of the training loop in `FlexMark.py`.

## What the paper used (MMSys'24, Sec. 5 and Table 2) — `--preset paper`
| Setting | Paper | `FlexMark.py` in this repo (`--preset code`) |
|---|---|---|
| Data | 15,000 random COCO images for training, 500 for testing, 128×128 | first 1,000 images found (loader default) |
| Epochs / batch | 50 / 16 | 101 / 16 (the demo used epoch 50) |
| Optimiser | Adam, lr 2e-4, β=(0.5, 0.999) | same |
| Loss | 0.7·MAE(image) + 0.29·BCE(message) + 0.01·adversarial | 0.9·MSE + 0.09·BCE + 0.01·adv |
| Message | 1 bit per block + 7 random padding bits; α = block side (32 → 16 bits) | loss on top 3 bits of each byte |
| Double embedding | β = 0.01 | same (`Generator1(alpha=0.01)`) |
| Training distortions | JPEG Q80 (learned U-Net surrogate), Gaussian blur σ∈{1,2,3}, Gaussian noise σ∈{0.01,0.02,0.03}, CropOut 0.2–0.4, DropOut p∈{0.1,0.2,0.3}, re-sampled each iteration | JPEG surrogate only |
| Hardware / time | one RTX 2080 Ti, ~30 h | — |

Unseen distortions in the paper's evaluation (WebP, JPEG2000, median/average filter, colour
adjustments, pixel elimination) are **not** used for training.

## Two stages
1. `train_surrogate.py` trains the U-Net that imitates JPEG (paper Table 1: L1 ≈ 0.007). FlexMark.py
   loaded it from `JPEG_model_95.pth`; this one is saved as `surrogates/JPEG_model_80.pth`.
2. `train.py --preset paper` trains FlexMark and writes `runs/.../flexmark.pth` for the API.
   Use `--alpha 16` (64 bits) or `--alpha 8` (256 bits) for the paper's other capacities.

## On a Windows PC with an NVIDIA GPU
```powershell
powershell -ExecutionPolicy Bypass -File training\windows\setup.ps1        # env + CUDA torch + COCO (~18 GB)
powershell -ExecutionPolicy Bypass -File training\windows\train_paper.ps1  # surrogate, then FlexMark
```
Ctrl+C is safe; re-running `train_paper.ps1` resumes from the newest checkpoint. Expect roughly the
paper's ~30 h on a 2080 Ti-class GPU; several distortion layers run on the CPU, so a faster GPU helps
less than you might expect. Needs ~25 GB disk for COCO plus ~5 GB for checkpoints.

## Elsewhere
`train_colab.ipynb` runs the same thing on Colab/Kaggle. Any Linux box: see `python training/train.py -h`.

## Fixes compared with the original `noise_layers.py`
- Gaussian blur, median and average filters returned images in [0, 2] instead of [-1, 1]
  (`(2*x - 1)/255` → `2*x/255 - 1`). The paper's model was trained with this offset.
- Hue/saturation passed [-1, 1] tensors to torchvision functions that expect [0, 1].
- Hard-coded `.cuda()` calls now follow the available device; surrogate paths are configurable.
