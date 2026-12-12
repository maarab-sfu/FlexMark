import io
import os

os.environ["FLEXMARK_ALLOW_RANDOM"] = "1"
os.environ["FLEXMARK_WEIGHTS"] = "/nonexistent.pth"
os.environ["FLEXMARK_DISABLE_UI"] = "1"

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.main import app
from flexmark import FlexMark, capacity_bits
from flexmark.attacks import ATTACKS, apply_attack
from flexmark.inference import bits_to_text, hex_to_bits, text_to_bits

client = TestClient(app)


def _png(w=320, h=240):
    img = Image.fromarray((np.random.default_rng(1).random((h, w, 3)) * 255).astype("uint8"))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def test_capacity():
    assert [capacity_bits(k) for k in (1, 3, 8)] == [16, 48, 128]


def test_text_roundtrip():
    assert bits_to_text(text_to_bits("FlexMk")) == "FlexMk"
    assert hex_to_bits("a5") == [1, 0, 1, 0, 0, 1, 0, 1]


@pytest.mark.parametrize("k", [1, 3, 8])
def test_payload_packing_puts_bits_in_msbs(k):
    m = FlexMark(allow_random=True, weights="/nonexistent.pth")
    bits = list(np.random.default_rng(k).integers(0, 2, capacity_bits(k)))
    values = m._bytes_from_payload(bits, k)
    assert len(values) == 16
    recovered = [int(b) for v in values for b in f"{v:08b}"[:k]]
    assert recovered == bits


def test_health():
    r = client.get("/api/health")
    body = r.json()
    assert r.status_code == 200 and body["status"] == "ok"
    assert body["default_bits_per_block"] == 1 and body["capacity_bits"]["1"] == 16


def test_embed_extract_shapes():
    r = client.post("/api/embed", files={"image": ("a.png", _png(), "image/png")}, data={"message": "hi"})
    assert r.status_code == 200
    assert Image.open(io.BytesIO(r.content)).size == (320, 240)
    assert r.headers["x-flexmark-bits"] == "".join(map(str, text_to_bits("hi")))
    r = client.post("/api/embed", files={"image": ("a.png", _png(), "image/png")},
                    data={"bits": "1010", "full_res": "false", "bits_per_block": "3"})
    assert Image.open(io.BytesIO(r.content)).size == (128, 128)
    r = client.post("/api/extract", files={"image": ("a.png", r.content, "image/png")},
                    data={"bits_per_block": "1"})
    body = r.json()
    assert len(body["bits"]) == 16 and len(body["confidence"]) == 16


def test_rejects_bad_input():
    r = client.post("/api/embed", files={"image": ("a.png", _png(), "image/png")}, data={"message": "x" * 20})
    assert r.status_code == 422
    r = client.post("/api/embed", files={"image": ("a.png", b"nope", "image/png")}, data={"message": "x"})
    assert r.status_code == 400
    r = client.post("/api/embed", files={"image": ("a.png", _png(), "image/png")},
                    data={"message": "x", "bits": "1"})
    assert r.status_code == 422


@pytest.mark.parametrize("name", ATTACKS)
def test_attacks_keep_size(name):
    img = Image.open(io.BytesIO(_png()))
    assert apply_attack(img, name, 0.7).size == img.size


def test_checkpoint_metadata(tmp_path):
    """A checkpoint from training/train.py sets data_dim and the default bits per block."""
    import torch
    src = FlexMark(allow_random=True, weights="/nonexistent.pth", data_dim=512)
    p = tmp_path / "flexmark.pth"
    torch.save({"encoder_state_dict": src.encoder.state_dict(), "decoder_state_dict": src.decoder.state_dict(),
                "data_dim": 512, "train_bits": 2}, p)
    m = FlexMark(str(p))
    assert (m.block, m.bits_per_block, m.capacity(1)) == (16, 2, 64)
    img = Image.open(io.BytesIO(_png()))
    assert len(m.extract(m.embed(img, [1, 0, 1])).bits) == 128
