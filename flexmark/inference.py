"""Inference wrapper around the FlexMark encoder/decoder.

How the message is laid out (mirrors ``make_pair`` in the training script):

* The model works on 128x128 RGB images normalised to [-1, 1].
* With ``data_dim=128`` the message is 16 bytes on a 4x4 grid; each byte is
  painted as a constant 32x32 tile of the "secret" image.
* The decoder reads each 32x32 tile back and predicts its 8 bits (MSB first).
* The paper pads each message bit with 7 random bits (1 bit per block, block
  side = alpha); FlexMark.py trained on the top 3 bits of every byte (``MBE``).
  ``bits_per_block`` (1..8) is how many top bits carry payload, i.e.
  ``8 - bit_redundancy``. It defaults to what the checkpoint was trained with.

``full_res=True`` keeps the caller's resolution: the 128x128 watermark
residual is upsampled and added to the original image, and extraction
downsamples back to 128x128.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .model import Decoder2, Generator1

IMG_SIZE = 128


class WeightsNotFoundError(RuntimeError):
    pass


def _grid(data_dim: int) -> int:
    message_bytes = int(math.log2(data_dim)) - 3
    if message_bytes < 0 or message_bytes % 2:
        raise ValueError(f"data_dim must be 8 * 4**n (e.g. 8, 32, 128, 512); got {data_dim}")
    return int(2 ** (message_bytes // 2))


def capacity_bits(bits_per_block: int, data_dim: int = 128) -> int:
    g = _grid(data_dim)
    return g * g * bits_per_block


# --------------------------------------------------------------------------
# message helpers
# --------------------------------------------------------------------------

def text_to_bits(text: str) -> List[int]:
    return [int(b) for byte in text.encode("utf-8") for b in f"{byte:08b}"]


def bits_to_text(bits: Sequence[int]) -> str:
    n = len(bits) - len(bits) % 8
    data = bytes(int("".join(map(str, bits[i:i + 8])), 2) for i in range(0, n, 8))
    return data.rstrip(b"\x00").decode("utf-8", errors="replace")


def bits_to_hex(bits: Sequence[int]) -> str:
    padded = list(bits) + [0] * (-len(bits) % 4)
    return "".join(f"{int(''.join(map(str, padded[i:i + 4])), 2):x}" for i in range(0, len(padded), 4))


def parse_bits(s: str) -> List[int]:
    s = s.strip().replace(" ", "").replace(",", "")
    if not s or any(c not in "01" for c in s):
        raise ValueError("bits must be a string of 0/1 characters")
    return [int(c) for c in s]


def hex_to_bits(s: str) -> List[int]:
    s = s.strip().lower().removeprefix("0x")
    return [int(b) for c in s for b in f"{int(c, 16):04b}"]


# --------------------------------------------------------------------------
# image helpers
# --------------------------------------------------------------------------

def _to_tensor(img: Image.Image, size: Optional[int] = IMG_SIZE) -> torch.Tensor:
    img = img.convert("RGB")
    if size is not None:
        img = img.resize((size, size), Image.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return t * 2.0 - 1.0


def _to_image(t: torch.Tensor) -> Image.Image:
    arr = ((t.squeeze(0).clamp(-1, 1) + 1.0) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(arr)


def psnr(a: Image.Image, b: Image.Image) -> float:
    x = np.asarray(a.convert("RGB"), dtype=np.float64)
    y = np.asarray(b.convert("RGB").resize(a.size), dtype=np.float64)
    mse = np.mean((x - y) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


@dataclass
class ExtractResult:
    bits: List[int]
    confidence: List[float]
    raw_bytes: List[int]

    @property
    def hex(self) -> str:
        return bits_to_hex(self.bits)

    @property
    def text(self) -> str:
        return bits_to_text(self.bits)


class FlexMark:
    """Loads a FlexMark checkpoint and embeds / extracts messages."""

    def __init__(self, weights: Optional[str] = None, data_dim: int = 128,
                 device: Optional[str] = None, allow_random: bool = False):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        weights = weights or os.environ.get("FLEXMARK_WEIGHTS")
        self.weights = weights
        self.random_weights = False
        ckpt = None
        if weights and os.path.exists(weights):
            ckpt = torch.load(weights, map_location="cpu", weights_only=False)
            data_dim = ckpt.get("data_dim", data_dim)
        elif allow_random:
            self.random_weights = True
        else:
            raise WeightsNotFoundError(
                f"FlexMark checkpoint not found at {weights!r}. Set FLEXMARK_WEIGHTS to a "
                ".pth file containing encoder_state_dict and decoder_state_dict."
            )
        self.data_dim = data_dim
        self.grid = _grid(data_dim)
        self.block = IMG_SIZE // self.grid
        # bits per block the model was trained to carry (paper: 1; FlexMark.py: 3)
        self.bits_per_block = int((ckpt or {}).get("train_bits", 1))
        self.encoder = Generator1(in_channel=6, g_conv_dim=64, alpha=0.01)
        self.decoder = Decoder2(in_channel=3, g_conv_dim=64, img_size=self.block)
        if ckpt is not None:
            self.encoder.load_state_dict(ckpt["encoder_state_dict"])
            self.decoder.load_state_dict(ckpt["decoder_state_dict"])
        self.encoder.to(self.device).eval()
        self.decoder.to(self.device).eval()

    # ---------------------------------------------------------------- utils
    def capacity(self, bits_per_block: int) -> int:
        return capacity_bits(bits_per_block, self.data_dim)

    def _check_k(self, k: int) -> None:
        if not 1 <= k <= 8:
            raise ValueError("bits_per_block must be between 1 and 8")

    def _bytes_from_payload(self, bits: Sequence[int], k: int) -> List[int]:
        cap = self.capacity(k)
        if len(bits) > cap:
            raise ValueError(f"message is {len(bits)} bits but capacity at bits_per_block={k} is {cap}")
        bits = list(bits) + [0] * (cap - len(bits))
        # payload in the top k bits; set the next bit so the value sits in the
        # middle of its bin, which gives the decoder the most margin
        mid = (1 << (7 - k)) if k < 8 else 0
        out = []
        for i in range(0, cap, k):
            v = int("".join(map(str, bits[i:i + k])), 2) << (8 - k)
            out.append(v | mid)
        return out

    def _secret(self, byte_values: Iterable[int]) -> torch.Tensor:
        secret = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE)
        b = self.block
        for idx, v in enumerate(byte_values):
            r, c = divmod(idx, self.grid)
            secret[:, :, r * b:(r + 1) * b, c * b:(c + 1) * b] = v / 255.0
        return secret * 2.0 - 1.0  # same as Normalize((0.5,)*3, (0.5,)*3)

    # ---------------------------------------------------------------- API
    @torch.no_grad()
    def embed(self, image: Image.Image, bits: Sequence[int], bits_per_block: Optional[int] = None,
              full_res: bool = True) -> Image.Image:
        bits_per_block = bits_per_block or self.bits_per_block
        self._check_k(bits_per_block)
        values = self._bytes_from_payload(bits, bits_per_block)
        secret = self._secret(values).to(self.device)
        cover = _to_tensor(image).to(self.device)
        container = self.encoder(torch.cat([cover, secret], dim=1), secret)
        if not full_res:
            return _to_image(container)
        residual = container - cover
        orig = _to_tensor(image, size=None).to(self.device)
        residual = F.interpolate(residual, size=orig.shape[-2:], mode="bicubic", align_corners=False)
        return _to_image(orig + residual)

    @torch.no_grad()
    def extract(self, image: Image.Image, bits_per_block: Optional[int] = None,
                n_bits: Optional[int] = None) -> ExtractResult:
        bits_per_block = bits_per_block or self.bits_per_block
        self._check_k(bits_per_block)
        x = _to_tensor(image).to(self.device)
        b = self.block
        tiles = [x[:, :, r * b:(r + 1) * b, c * b:(c + 1) * b]
                 for r in range(self.grid) for c in range(self.grid)]
        probs = self.decoder(torch.cat(tiles, dim=0)).cpu()  # (grid*grid, 8), MSB first
        top = probs[:, :bits_per_block]
        bits = (top >= 0.5).int().flatten().tolist()
        conf = (top - 0.5).abs().mul(2).flatten().tolist()
        raw = [int("".join(str(int(p >= 0.5)) for p in row), 2) for row in probs.tolist()]
        if n_bits is not None:
            bits, conf = bits[:n_bits], conf[:n_bits]
        return ExtractResult(bits=bits, confidence=[round(c, 4) for c in conf], raw_bytes=raw)
