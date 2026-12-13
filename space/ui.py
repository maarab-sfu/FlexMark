"""Gradio demo for FlexMark: embed a message, attack the image, extract it back."""

from __future__ import annotations

from typing import Callable

import gradio as gr
from PIL import Image

from flexmark import capacity_bits
from flexmark.attacks import ATTACKS, apply_attack
from flexmark.inference import bits_to_hex, psnr, text_to_bits

INTRO = """
# FlexMark: adaptive watermarking for images
Demo of *FlexMark* (Arab, Ghorbanpour, Hefeeda — ACM MMSys 2024).
Upload an image, type a short message, then try distortions to see whether the message survives.

**Bits per block** sets the capacity–robustness trade-off: the image is split into a grid of α×α blocks
(α = 32 → 4×4 grid) and each block carries that many bits. 1 bit per block is the paper's setting and the
most robust; more bits per block raise capacity at the cost of robustness.
REST API docs: [`/docs`](/docs).
"""


def build_demo(get_model: Callable) -> gr.Blocks:
    def _model():
        try:
            return get_model()
        except Exception as e:  # HTTPException from the API layer, or missing weights
            raise gr.Error(getattr(e, "detail", str(e)))

    def _cap(k):
        try:
            return get_model().capacity(int(k))
        except Exception:
            return capacity_bits(int(k))

    def cap_label(k):
        n = _cap(k)
        return f"Capacity: **{n} bits** ({n // 8} ASCII characters)"

    def run(image, message, k, full_res, attack, strength):
        if image is None:
            raise gr.Error("Upload an image first.")
        model = _model()
        k = int(k)
        bits = text_to_bits(message or "")
        cap = model.capacity(k)
        if len(bits) > cap:
            raise gr.Error(f"Message is {len(bits)} bits; capacity at {k} bits/block is {cap}. "
                           "Shorten it or raise bits per block.")
        image = image.convert("RGB")
        marked = model.embed(image, bits, bits_per_block=k, full_res=full_res)
        ref = image if full_res else image.resize(marked.size, Image.BICUBIC)
        attacked = apply_attack(marked, attack, strength)
        res = model.extract(attacked, bits_per_block=k)
        padded = bits + [0] * (cap - len(bits))
        acc = sum(a == b for a, b in zip(padded, res.bits)) / cap
        msg_acc = (sum(a == b for a, b in zip(bits, res.bits)) / len(bits)) if bits else 1.0
        report = (
            f"| | |\n|---|---|\n"
            f"| PSNR (original vs watermarked) | {psnr(ref, marked):.2f} dB |\n"
            f"| Distortion | {attack}{'' if attack == 'None' else f' (strength {strength:.2f})'} |\n"
            f"| Bit accuracy, message bits | {msg_acc:.1%} |\n"
            f"| Bit accuracy, all {cap} bits | {acc:.1%} |\n"
            f"| Mean decoder confidence | {sum(res.confidence) / len(res.confidence):.2f} |\n"
            f"| Embedded (hex) | `{bits_to_hex(padded)}` |\n"
            f"| Extracted (hex) | `{res.hex}` |\n"
        )
        if getattr(model, "random_weights", False):
            report = "⚠️ Running with **untrained weights**: results are meaningless.\n\n" + report
        return marked, attacked, res.text, report

    def extract_only(image, k):
        if image is None:
            raise gr.Error("Upload an image first.")
        res = _model().extract(image.convert("RGB"), bits_per_block=int(k))
        return res.text, "".join(map(str, res.bits)), res.hex

    with gr.Blocks(title="FlexMark demo") as demo:
        gr.Markdown(INTRO)
        with gr.Tab("Embed & attack"):
            with gr.Row():
                with gr.Column():
                    inp = gr.Image(type="pil", label="Cover image")
                    msg = gr.Textbox(label="Message", value="Hi", max_lines=1)
                    k = gr.Slider(1, 8, value=1, step=1, label="Bits per block")
                    cap = gr.Markdown(cap_label(1))
                    full = gr.Checkbox(value=True, label="Keep original resolution")
                    attack = gr.Dropdown(ATTACKS, value="JPEG", label="Distortion")
                    strength = gr.Slider(0, 1, value=0.5, step=0.05, label="Distortion strength")
                    btn = gr.Button("Embed → distort → extract", variant="primary")
                with gr.Column():
                    out_marked = gr.Image(type="pil", label="Watermarked", format="png")
                    out_attacked = gr.Image(type="pil", label="After distortion", format="png")
                    out_text = gr.Textbox(label="Extracted message")
                    out_report = gr.Markdown()
            k.change(cap_label, k, cap)
            btn.click(run, [inp, msg, k, full, attack, strength],
                      [out_marked, out_attacked, out_text, out_report])
        with gr.Tab("Extract only"):
            with gr.Row():
                with gr.Column():
                    ex_img = gr.Image(type="pil", label="Watermarked image")
                    ex_k = gr.Slider(1, 8, value=1, step=1, label="Bits per block (must match embedding)")
                    ex_btn = gr.Button("Extract", variant="primary")
                with gr.Column():
                    ex_text = gr.Textbox(label="Message")
                    ex_bits = gr.Textbox(label="Bits")
                    ex_hex = gr.Textbox(label="Hex")
            ex_btn.click(extract_only, [ex_img, ex_k], [ex_text, ex_bits, ex_hex])
    return demo
