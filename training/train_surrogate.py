"""Train a UNet that imitates a real codec, used as the 'Compression' / 'WebP' /
'JPEG2000' distortion layer in noise_layers.DistortionLayer.

FlexMark.py loaded these from JPEG_model_95.pth, WebP_model_95.pth and
JPEG2000_model_95.pth ({'net_state_dict': ...}). This script recreates them:
the UNet learns to map an image in [-1, 1] to the same image after a real
encode/decode round trip, so gradients can flow through "compression".

  python training/train_surrogate.py --data-dir data/coco --codec JPEG --out surrogates
"""

from __future__ import annotations

import argparse
import io
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from noise_layers import UNet  # noqa: E402

IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
PIL_FORMAT = {"JPEG": "JPEG", "WebP": "WEBP", "JPEG2000": "JPEG2000"}


class CodecPairs(Dataset):
    def __init__(self, files, codec, quality, size):
        self.files, self.codec, self.quality, self.size = files, codec, quality, size

    def __len__(self):
        return len(self.files)

    def _t(self, img):
        a = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
        return torch.from_numpy(a).permute(2, 0, 1)

    def __getitem__(self, i):
        img = Image.open(self.files[i]).convert("RGB").resize((self.size, self.size), Image.BICUBIC)
        buf = io.BytesIO()
        if self.codec == "JPEG2000":
            img.save(buf, format="JPEG2000", quality_mode="dB", quality_layers=[self.quality / 2])
        else:
            img.save(buf, format=PIL_FORMAT[self.codec], quality=self.quality)
        buf.seek(0)
        return self._t(img), self._t(Image.open(buf).convert("RGB"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--codec", choices=list(PIL_FORMAT), default="JPEG")
    ap.add_argument("--quality", type=int, default=80, help="codec quality (paper: JPEG Q80); used in the file name")
    ap.add_argument("--img-size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--out", default="surrogates")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    files = sorted(str(p) for p in Path(args.data_dir).rglob("*") if p.suffix.lower() in IMG_EXT)
    random.Random(0).shuffle(files)
    if args.max_images:
        files = files[:args.max_images]
    dl = DataLoader(CodecPairs(files, args.codec, args.quality, args.img_size), batch_size=args.batch_size,
                    shuffle=True, drop_last=True, num_workers=args.num_workers)
    device = torch.device(args.device)
    net = UNet().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    loss_fn = torch.nn.MSELoss()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    path = Path(args.out) / f"{args.codec}_model_{args.quality}.pth"
    step = 0
    for epoch in range(args.epochs):
        tot = 0.0
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            pred = net([x, x])[0]
            loss = loss_fn(pred, y)
            loss.backward(); opt.step()
            tot += loss.item(); step += 1
            if args.max_steps and step >= args.max_steps:
                break
        print(f"epoch {epoch}  mse {tot / max(1, len(dl)):.6f}", flush=True)
        torch.save({"net_state_dict": net.state_dict(), "epoch": epoch, "codec": args.codec,
                    "quality": args.quality}, path)
        if args.max_steps and step >= args.max_steps:
            break
    print(f"saved {path}")


if __name__ == "__main__":
    main()
