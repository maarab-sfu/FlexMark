"""Portable FlexMark training script.

Same model, message layout and optimiser as ``FlexMark.py`` (phase=train,
deepmark_level=1), without the hard-coded Windows paths. Two presets:

  --preset paper  settings from the MMSys'24 paper (Sec. 5 / Table 2):
                  15,000 COCO training images, 50 epochs, batch 16, Adam(2e-4, 0.5, 0.999),
                  loss = 0.7*MAE(image) + 0.29*BCE(message) + 0.01*adversarial,
                  1 message bit per block (7 padding bits), alpha = 32 -> 16 bits,
                  training distortions JPEG(Q80, learned U-Net surrogate), Gaussian blur
                  sigma in {1,2,3}, Gaussian noise sigma in {0.01,0.02,0.03}, CropOut
                  (0.2-0.4), DropOut p in {0.1,0.2,0.3}, re-sampled every iteration.
  --preset code   what FlexMark.py in this repo did: 0.9*MSE + 0.09*BCE + 0.01*adv,
                  loss on the top 3 bits of each byte, 1,000 images, 101 epochs, JPEG only.

Any flag given explicitly overrides the preset.

Writes:
  <out>/checkpoints/model_<epoch>.pth   full training state (same keys as FlexMark.py)
  <out>/flexmark.pth                    encoder + decoder only, what the API loads

Examples
--------
  # download COCO val2017 (5k images, ~800 MB) and train with differentiable JPEG
  python training/train.py --download-coco val2017 --data-dir data/coco --noises DiffJPEG

  # match the paper's setup: learned JPEG surrogate (train it first with train_surrogate.py)
  python training/train.py --data-dir data/coco --noises Compression --surrogate-dir surrogates
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
import urllib.request
import zipfile
from itertools import chain
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.nn.init import xavier_uniform_
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))          # noise_layers, diffJPEG
sys.path.insert(0, str(HERE.parent))   # flexmark package

from flexmark.model import Decoder2, Discriminator, Generator1  # noqa: E402

IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
COCO_URL = "http://images.cocodataset.org/zips/{split}.zip"

# Distortion strengths used in FlexMark.py
INFO = {'pixel_ratio': 0.1, 'cropout_ratio': (0.2, 0.4), 'crop_ratio': (0.03, 0.04), 'prob': 0.3,
        'sigma': 2.0, 'Standard_deviation': 0.03, 'Amount': 0.05, 'hue_factor': 0.05, 'sat_factor': 1.5,
        'bri_factor': 1.5, 'con_factor': 0.66, 'sha_factor': 1.5, 'col_factor': 1.5, 'ave_kernel': 3,
        'med_kernel': 5, 'jpeg_quality': 80}


PRESETS = {
    "paper": dict(epochs=50, max_train_images=15000, train_bits=1, image_loss="mae",
                  loss_weights="0.7,0.29,0.01", alpha=32, randomize_params=1,
                  noises="Compression,GaussianBlur,GaussianNoise,CropOut,DropOut"),
    "code": dict(epochs=101, max_train_images=1000, train_bits=3, image_loss="mse",
                 loss_weights="0.9,0.09,0.01", alpha=32, randomize_params=0, noises="Compression"),
}

# Table 2 training ranges, sampled per iteration when --randomize-params 1
RANDOM_RANGES = {"GaussianBlur": ("sigma", [1.0, 2.0, 3.0]),
                 "GaussianNoise": ("Standard_deviation", [0.01, 0.02, 0.03]),
                 "DropOut": ("prob", [0.1, 0.2, 0.3])}


def resample_strengths(distortion):
    for layer in distortion.noise_layers:
        spec = RANDOM_RANGES.get(type(layer).__name__)
        if spec:
            setattr(layer, spec[0], random.choice(spec[1]))


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

class ImageFolderFlat(Dataset):
    def __init__(self, files, img_size):
        self.files = files
        self.tf = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,) * 3, (0.5,) * 3),
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return self.tf(Image.open(self.files[i]).convert("RGB"))


def list_images(d):
    return sorted(str(p) for p in Path(d).rglob("*") if p.suffix.lower() in IMG_EXT)


def download_coco(split, dest):
    dest = Path(dest)
    target = dest / split
    if target.exists() and any(target.iterdir()):
        print(f"COCO {split} already at {target}")
        return
    dest.mkdir(parents=True, exist_ok=True)
    zpath = dest / f"{split}.zip"
    if not zpath.exists():
        url = COCO_URL.format(split=split)
        print(f"downloading {url} ...")
        urllib.request.urlretrieve(url, zpath)
    print("extracting ...")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(dest)
    zpath.unlink()


# ---------------------------------------------------------------------------
# message layout (vectorised make_pair from FlexMark.py)
# ---------------------------------------------------------------------------

def make_pair(n, data_dim, img_size, device):
    grid = int(2 ** ((math.log2(data_dim) - 3) // 2))
    block = img_size // grid
    vals = torch.rand(n, grid * grid, device=device)                     # one value per block
    secret = vals.view(n, 1, grid, grid).repeat_interleave(block, 2).repeat_interleave(block, 3)
    secret = secret.expand(n, 3, img_size, img_size) * 2.0 - 1.0          # Normalize(0.5, 0.5)
    byte = (vals * 255).int()
    mask = 2 ** torch.arange(7, -1, -1, device=device)
    message = byte.unsqueeze(-1).bitwise_and(mask).ne(0).float().view(n, -1)  # MSB first
    return secret.contiguous(), message


def decode(decoder, imgs, grid, block):
    n = imgs.size(0)
    tiles = [imgs[:, :, r * block:(r + 1) * block, c * block:(c + 1) * block]
             for r in range(grid) for c in range(grid)]
    out = decoder(torch.cat(tiles, 0))                       # (grid*grid*n, 8), tile-major
    return out.view(grid * grid, n, 8).transpose(0, 1).reshape(n, -1)


def top_bits(m, k):
    n = m.size(0)
    return m.view(n, -1, 8)[:, :, :k].reshape(n, -1)


def weights_init_normal(m):
    name = m.__class__.__name__
    if name.find("Conv2") != -1 or name.find("Linear") != -1:
        xavier_uniform_(m.weight)
        torch.nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif name.find("BatchNorm2d") != -1:
        torch.nn.init.normal_(m.weight.data, 1.0, 0.02)
        torch.nn.init.constant_(m.bias.data, 0.0)


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, help="folder of training images (searched recursively)")
    ap.add_argument("--val-dir", help="validation images; default: hold out --val-size from data-dir")
    ap.add_argument("--download-coco", choices=["val2017", "train2017"], help="download COCO into --data-dir first")
    ap.add_argument("--download-only", action="store_true", help="just download the data and exit")
    ap.add_argument("--max-train-images", type=int,
                    help="cap the training set (paper: 15000; FlexMark.py's loader capped at 1000); 0 = all")
    ap.add_argument("--val-size", type=int, default=500, help="held-out test images (paper: 500)")
    ap.add_argument("--img-size", type=int, default=128)
    ap.add_argument("--preset", choices=list(PRESETS), default="paper")
    ap.add_argument("--alpha", type=int, choices=[8, 16, 32, 64],
                    help="block size in pixels (paper's alpha); 32 -> 16 bits, 16 -> 64 bits, 8 -> 256 bits")
    ap.add_argument("--data-dim", type=int, help="advanced: overrides --alpha (8 * (128/alpha)**2)")
    ap.add_argument("--train-bits", type=int, help="top bits per byte in the message loss (MBE)")
    ap.add_argument("--image-loss", choices=["mae", "mse"])
    ap.add_argument("--loss-weights", help="image,message,adversarial, e.g. 0.7,0.29,0.01")
    ap.add_argument("--randomize-params", type=int, choices=[0, 1],
                    help="re-sample blur/noise/dropout strengths every iteration (paper)")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--b1", type=float, default=0.5)
    ap.add_argument("--b2", type=float, default=0.999)
    ap.add_argument("--noises",
                    help="comma list of DistortionLayer names, e.g. Compression,GaussianBlur,DropOut; "
                         "'none' for no distortion")
    ap.add_argument("--surrogate-dir", help="folder with JPEG_model_95.pth etc. (for Compression/WebP/JPEG2000)")
    ap.add_argument("--out", default="runs/flexmark")
    ap.add_argument("--save-every", type=int, default=1)
    ap.add_argument("--keep-last", type=int, default=3,
                    help="full checkpoints to keep (each is ~1.4 GB with optimiser state); 0 = keep all")
    ap.add_argument("--resume", help="path to a checkpoints/model_<epoch>.pth to continue from")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (smoke tests)")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--push-to-hub", help="HF model repo id to upload flexmark.pth to when done")
    args = ap.parse_args()
    for k, v in PRESETS[args.preset].items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    if args.data_dim is None:
        args.data_dim = 8 * (args.img_size // (args.alpha or 32)) ** 2
    w_img, w_msg, w_adv = (float(x) for x in args.loss_weights.split(","))
    print("config:", json.dumps({k: v for k, v in vars(args).items()}))

    if args.surrogate_dir:
        os.environ["FLEXMARK_SURROGATE_DIR"] = args.surrogate_dir
    from noise_layers import DistortionLayer  # after env var is set

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device)
    out = Path(args.out); (out / "checkpoints").mkdir(parents=True, exist_ok=True)

    if args.download_coco:
        download_coco(args.download_coco, args.data_dir)
    if args.download_only:
        return

    files = list_images(args.data_dir)
    random.Random(args.seed).shuffle(files)
    if args.val_dir:
        val_files = list_images(args.val_dir)[:args.val_size]
    else:
        val_files, files = files[:args.val_size], files[args.val_size:]
    if args.max_train_images:
        files = files[:args.max_train_images]
    if len(files) < args.batch_size:
        sys.exit(f"need at least {args.batch_size} training images, found {len(files)} in {args.data_dir}")
    print(f"train images: {len(files)}  val images: {len(val_files)}  device: {device}")

    dl = DataLoader(ImageFolderFlat(files, args.img_size), batch_size=args.batch_size, shuffle=True,
                    drop_last=True, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    vdl = DataLoader(ImageFolderFlat(val_files, args.img_size), batch_size=args.batch_size,
                     shuffle=False, drop_last=True, num_workers=min(2, args.num_workers))

    grid = int(2 ** ((math.log2(args.data_dim) - 3) // 2))
    block = args.img_size // grid

    noises = [] if args.noises.lower() == "none" else [n.strip() for n in args.noises.split(",") if n.strip()]
    distortion = DistortionLayer(noises, INFO, device).to(device)
    distortion_eval = DistortionLayer(noises, INFO, device).to(device)

    encoder = Generator1(in_channel=6, g_conv_dim=64, alpha=0.01).to(device)
    decoder = Decoder2(in_channel=3, g_conv_dim=64, img_size=block).to(device)
    disc = Discriminator(d_conv_dim=64).to(device)
    opt_g = torch.optim.Adam(chain(encoder.parameters(), decoder.parameters()), lr=args.lr, betas=(args.b1, args.b2))
    opt_d = torch.optim.Adam(disc.parameters(), lr=args.lr, betas=(args.b1, args.b2))

    start, g_hist, d_hist = 0, [], []
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        encoder.load_state_dict(ck["encoder_state_dict"]); decoder.load_state_dict(ck["decoder_state_dict"])
        disc.load_state_dict(ck["discriminator_state_dict"])
        opt_g.load_state_dict(ck["optimizer_G"]); opt_d.load_state_dict(ck["optimizer_D"])
        g_hist, d_hist = ck.get("g_loss_train", []), ck.get("d_loss_train", [])
        start = ck["epoch"] + 1
        print(f"resumed from epoch {ck['epoch']}")
    else:
        for m in (encoder, decoder, disc):
            m.apply(weights_init_normal)

    bce = nn.BCELoss()
    img_loss = nn.L1Loss() if args.image_loss == "mae" else nn.MSELoss()
    log = open(out / "log.jsonl", "a")
    step = 0

    def evaluate():
        encoder.eval(); decoder.eval()
        acc = {1: [], 3: [], 8: []}; psnrs = []
        with torch.no_grad():
            for imgs in vdl:
                imgs = imgs.to(device)
                secret, msg = make_pair(imgs.size(0), args.data_dim, args.img_size, device)
                cont = encoder(torch.cat([imgs, secret], 1), secret)
                noised = distortion_eval([cont.clone(), imgs])[0]
                pred = decode(decoder, noised, grid, block)
                for k in acc:
                    acc[k].append(((top_bits(pred, k) >= 0.5) == (top_bits(msg, k) >= 0.5)).float().mean().item())
                m = ((cont.clamp(-1, 1) - imgs) / 2).pow(2).mean(dim=(1, 2, 3))
                psnrs.extend((10 * torch.log10(1.0 / m.clamp_min(1e-10))).tolist())
        encoder.train(); decoder.train()
        return {f"acc_top{k}": float(np.mean(v)) for k, v in acc.items()} | {"psnr": float(np.mean(psnrs))}

    def save(epoch, final=False):
        ck = {"epoch": epoch, "encoder_state_dict": encoder.state_dict(), "decoder_state_dict": decoder.state_dict(),
              "discriminator_state_dict": disc.state_dict(), "optimizer_G": opt_g.state_dict(),
              "optimizer_D": opt_d.state_dict(), "g_loss_train": g_hist, "d_loss_train": d_hist}
        torch.save(ck, out / "checkpoints" / f"model_{epoch}.pth")
        if args.keep_last:
            old = sorted((out / "checkpoints").glob("model_*.pth"), key=lambda p: int(p.stem.split("_")[1]))
            for p in old[:-args.keep_last]:
                p.unlink()
        torch.save({"epoch": epoch, "encoder_state_dict": encoder.state_dict(),
                    "decoder_state_dict": decoder.state_dict(), "data_dim": args.data_dim,
                    "train_bits": args.train_bits, "preset": args.preset, "noises": noises},
                   out / "flexmark.pth")
        print(f"saved epoch {epoch} -> {out / 'flexmark.pth'}")

    encoder.train(); decoder.train(); disc.train()
    done = False
    for epoch in range(start, args.epochs):
        t0 = time.time()
        for imgs in dl:
            imgs = imgs.to(device, non_blocking=True)
            n = imgs.size(0)
            secret, msg = make_pair(n, args.data_dim, args.img_size, device)
            ones, zeros = torch.ones(n, device=device), torch.zeros(n, device=device)

            if args.randomize_params:
                resample_strengths(distortion)

            # encoder + decoder
            opt_g.zero_grad()
            cont = encoder(torch.cat([imgs, secret], 1), secret)
            noised = distortion([cont, imgs])[0]
            pred = decode(decoder, noised, grid, block)
            g_adv = bce(disc(cont).view(-1), ones)
            g_sec = bce(top_bits(pred, args.train_bits), top_bits(msg, args.train_bits))
            g_cov = img_loss(cont, imgs)
            g = w_adv * g_adv + w_msg * g_sec + w_img * g_cov
            g.backward(); opt_g.step()

            # discriminator
            opt_d.zero_grad()
            d = 0.5 * (bce(disc(imgs).view(-1), ones) + bce(disc(cont.detach().contiguous()).view(-1), zeros))
            d.backward(); opt_d.step()

            g_hist.append(g.item()); d_hist.append(d.item())
            step += 1
            if step % 50 == 0 or step == 1:
                print(f"epoch {epoch} step {step}  g {g.item():.4f} (sec {g_sec.item():.4f} cov {g_cov.item():.4f} "
                      f"adv {g_adv.item():.4f})  d {d.item():.4f}", flush=True)
            if args.max_steps and step >= args.max_steps:
                done = True
                break

        metrics = evaluate() if len(vdl) else {}
        rec = {"epoch": epoch, "steps": step, "sec": round(time.time() - t0, 1), **metrics}
        print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
        if done or epoch % args.save_every == 0 or epoch == args.epochs - 1:
            save(epoch)
        if done:
            break

    if args.push_to_hub:
        from huggingface_hub import create_repo, upload_file
        create_repo(args.push_to_hub, exist_ok=True, private=True)
        upload_file(path_or_fileobj=str(out / "flexmark.pth"), path_in_repo="flexmark.pth", repo_id=args.push_to_hub)
        print(f"uploaded to https://huggingface.co/{args.push_to_hub}")


if __name__ == "__main__":
    main()
