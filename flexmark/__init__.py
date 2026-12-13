"""FlexMark: adaptive watermarking for images (MMSys 2024).

Inference-only package used by the API and the Hugging Face demo.
"""

from .inference import FlexMark, WeightsNotFoundError, capacity_bits

__all__ = ["FlexMark", "WeightsNotFoundError", "capacity_bits"]
