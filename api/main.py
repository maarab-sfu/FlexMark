"""FlexMark HTTP API (FastAPI) with the Gradio demo mounted at ``/``.

Endpoints
---------
GET  /api/health    model status and capacity table
POST /api/embed     multipart: image + message -> watermarked PNG
POST /api/extract   multipart: image -> recovered bits / hex / text

Configuration (environment variables)
-------------------------------------
FLEXMARK_WEIGHTS        path to the .pth checkpoint (default /models/flexmark.pth)
FLEXMARK_HF_REPO        optional Hugging Face model repo to download the checkpoint from
FLEXMARK_HF_FILENAME    file name inside that repo (default flexmark.pth)
FLEXMARK_ALLOW_RANDOM   "1" to run with untrained weights (smoke tests only)
FLEXMARK_DISABLE_UI     "1" to serve only the API
FLEXMARK_MAX_PIXELS     reject images larger than this (default 16 MP)
"""

from __future__ import annotations

import io
import logging
import os
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, RedirectResponse, Response
from PIL import Image, UnidentifiedImageError

from flexmark import FlexMark, WeightsNotFoundError
from flexmark.inference import hex_to_bits, parse_bits, psnr, text_to_bits

log = logging.getLogger("flexmark.api")

MAX_PIXELS = int(os.environ.get("FLEXMARK_MAX_PIXELS", 16_000_000))
Image.MAX_IMAGE_PIXELS = MAX_PIXELS * 2

_model: Optional[FlexMark] = None
_model_error: Optional[str] = None


def resolve_weights() -> Optional[str]:
    path = os.environ.get("FLEXMARK_WEIGHTS", "/models/flexmark.pth")
    if os.path.exists(path):
        return path
    repo = os.environ.get("FLEXMARK_HF_REPO")
    if repo:
        from huggingface_hub import hf_hub_download
        return hf_hub_download(repo_id=repo, filename=os.environ.get("FLEXMARK_HF_FILENAME", "flexmark.pth"))
    return path


def get_model() -> FlexMark:
    global _model, _model_error
    if _model is None:
        try:
            _model = FlexMark(weights=resolve_weights(),
                              allow_random=os.environ.get("FLEXMARK_ALLOW_RANDOM") == "1")
            _model_error = None
        except WeightsNotFoundError as e:
            _model_error = str(e)
            raise HTTPException(status_code=503, detail=_model_error)
    return _model


def _read_image(upload: UploadFile) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(upload.file.read()))
        img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(status_code=400, detail="could not read image")
    if img.width * img.height > MAX_PIXELS:
        raise HTTPException(status_code=413, detail=f"image larger than {MAX_PIXELS} pixels")
    return img.convert("RGB")


def _payload(message: Optional[str], bits: Optional[str], hex_: Optional[str]) -> list[int]:
    given = [x for x in (message, bits, hex_) if x]
    if len(given) != 1:
        raise HTTPException(status_code=422, detail="give exactly one of: message, bits, hex")
    try:
        if message:
            return text_to_bits(message)
        if bits:
            return parse_bits(bits)
        return hex_to_bits(hex_)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


app = FastAPI(title="FlexMark API", version="1.0.0",
              description="Adaptive image watermarking (Arab, Ghorbanpour, Hefeeda — MMSys 2024).")


@app.get("/api/health")
def health():
    try:
        m = get_model()
        return {"status": "ok", "device": str(m.device), "random_weights": m.random_weights,
                "block_size": m.block, "default_bits_per_block": m.bits_per_block,
                "capacity_bits": {k: m.capacity(k) for k in range(1, 9)}}
    except HTTPException:
        return {"status": "no_weights", "detail": _model_error}


@app.post("/api/embed", responses={200: {"content": {"image/png": {}}}})
def embed(
    image: UploadFile = File(...),
    message: Optional[str] = Form(None, description="UTF-8 text to embed"),
    bits: Optional[str] = Form(None, description="payload as a 0/1 string"),
    hex: Optional[str] = Form(None, description="payload as hex"),
    bits_per_block: Optional[int] = Form(None, ge=1, le=8,
                                         description="1 = most robust (paper), 8 = most capacity; default: as trained"),
    full_res: bool = Form(True, description="keep input resolution (else return 128x128)"),
):
    model = get_model()
    bits_per_block = bits_per_block or model.bits_per_block
    payload = _payload(message, bits, hex)
    img = _read_image(image)
    try:
        out = model.embed(img, payload, bits_per_block=bits_per_block, full_res=full_res)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    ref = img if full_res else img.resize(out.size, Image.BICUBIC)
    return Response(buf.getvalue(), media_type="image/png", headers={
        "X-FlexMark-Bits": "".join(map(str, payload)),
        "X-FlexMark-Bits-Per-Block": str(bits_per_block),
        "X-FlexMark-PSNR": f"{psnr(ref, out):.2f}",
    })


@app.post("/api/extract")
def extract(
    image: UploadFile = File(...),
    bits_per_block: Optional[int] = Form(None, ge=1, le=8),
    n_bits: Optional[int] = Form(None, ge=1, description="truncate to the payload length"),
):
    model = get_model()
    bits_per_block = bits_per_block or model.bits_per_block
    img = _read_image(image)
    r = model.extract(img, bits_per_block=bits_per_block, n_bits=n_bits)
    return JSONResponse({
        "bits": "".join(map(str, r.bits)),
        "hex": r.hex,
        "text": r.text,
        "confidence": r.confidence,
        "mean_confidence": round(sum(r.confidence) / max(1, len(r.confidence)), 4),
        "bits_per_block": bits_per_block,
    })


if os.environ.get("FLEXMARK_DISABLE_UI") != "1":
    try:
        import gradio as gr

        from space.ui import build_demo

        app = gr.mount_gradio_app(app, build_demo(get_model), path="/")
    except ImportError as e:  # gradio not installed: API only
        log.warning("Gradio UI disabled: %s", e)

        @app.get("/", include_in_schema=False)
        def _root():
            return RedirectResponse("/docs")
