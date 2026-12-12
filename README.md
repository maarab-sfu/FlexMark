# FlexMark: Adaptive Watermarking Method for Images
<details>
<summary>Publication detail:</summary>
  Authors: [M. A. Arab, A. Ghorbanpour, M. Hefeeda]

  Publication: [MMSys, 2024]

  DOI: [(https://doi.org/10.1145/3625468.364761)]

  Paper: [https://dl.acm.org/doi/pdf/10.1145/3625468.3647611]
</details>

## Overview
This repository contains the code and datasets associated with our paper titled "FlexMark: Adaptive Watermarking Method for Images". The paper introduces FlexMark, a robust and adaptive watermarking method for images, which achieves a better capacity-robustness trade-off than current methods and can easily be used for different applications. FlexMark categorizes and models the fundamental aspects of various image transformations, enabling it to achieve high accuracy in the presence of many practical transformations. FlexMark introduces new ideas to further improve the performance, including double-embedding of the input message, employing self-attention layers to identify the most suitable regions in the image to embed the watermark bits, and utilization of a discriminator to improve the visual quality of watermarked images. In addition, FlexMark offers a parameter, α, to enable users to control the trade-off between robustness and capacity to meet the requirements of different applications. We implement FlexMark and assess its performance using datasets commonly used in this domain. Our results show that FlexMark is robust against a wide range of image transformations, including ones that were never seen during its training, which shows its generality and practicality. Our results also show that FlexMark substantially outperforms the closest methods in the literature in terms of capacity and robustness.



## API and demo

This repo includes an inference-only package (`flexmark/`), a small REST API (`api/`), and a Gradio demo
(`space/`) that all run from one Docker image. The same image works as a Hugging Face Docker Space.

### Weights
Training checkpoints are not in the repo. To retrain, see [training/README.md](training/README.md). Copy one (e.g. `saved_models/COCO-128bits/model_50.pth`, a dict
with `encoder_state_dict` and `decoder_state_dict`) to `models/flexmark.pth`, or point `FLEXMARK_WEIGHTS`
at it, or upload it to a Hugging Face model repo and set `FLEXMARK_HF_REPO=<user>/<repo>`.

### Run locally
```bash
docker compose up --build          # mounts ./models; UI at http://localhost:7860, API docs at /docs
```

### API
| Method | Path | Body (multipart) | Returns |
|---|---|---|---|
| GET | `/api/health` | | model status, capacity per setting |
| POST | `/api/embed` | `image`, one of `message`/`bits`/`hex`, `bits_per_block` (1–8, default: as trained), `full_res` | watermarked PNG; `X-FlexMark-Bits`, `X-FlexMark-PSNR` headers |
| POST | `/api/extract` | `image`, `bits_per_block`, optional `n_bits` | JSON: `bits`, `hex`, `text`, per-bit `confidence` |

```bash
curl -F image=@cat.jpg -F message=Hi -o marked.png http://localhost:7860/api/embed
curl -F image=@marked.png http://localhost:7860/api/extract
```

The image is split into α×α blocks (α = 32 → a 4×4 grid) and each block carries `bits_per_block` bits in the
most significant positions. The paper uses 1 bit per block (α = 32 → 16 bits, α = 16 → 64, α = 8 → 256);
more bits per block trade robustness for capacity. With `full_res=true` the 128×128 watermark
residual is upsampled onto the original image so the output keeps its resolution.

### Hugging Face Space
```bash
pip install huggingface_hub && huggingface-cli login
HF_SPACE=<user>/flexmark ./scripts/deploy_space.sh
```
Then set the Space variable `FLEXMARK_HF_REPO` (or bake `models/flexmark.pth` into the upload).

### Tests
```bash
pip install torch torchvision -r requirements-api.txt pytest httpx
PYTHONPATH=. pytest tests
```
