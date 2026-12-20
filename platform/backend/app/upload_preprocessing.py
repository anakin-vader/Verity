"""Bounded in-memory upload decoding. No URLs, filesystem writes or persistence."""
from __future__ import annotations

import base64
import binascii
import io
import warnings

import numpy as np
import torch

from .schemas import MAX_IMAGE_BYTES

MAX_UPLOAD_PIXELS = 32_000_000
MAX_UPLOAD_EDGE = 8192
UPLOAD_FORMATS = {"PNG", "JPEG", "WEBP"}


def decode_upload(value: str):
    from PIL import Image, ImageOps

    if not isinstance(value, str):
        raise ValueError("Upload a PNG, JPEG or WebP image.")
    encoded = value.partition(",")[2] if value.startswith("data:") else value
    try:
        payload = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("Image data is not valid base64.") from exc
    if not payload or len(payload) > MAX_IMAGE_BYTES:
        raise ValueError("Image must be nonempty and 4 MiB or smaller.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(payload), formats=sorted(UPLOAD_FORMATS)) as source:
                if source.format not in UPLOAD_FORMATS:
                    raise ValueError("Only PNG, JPEG and WebP are supported.")
                width, height = source.size
                if width * height > MAX_UPLOAD_PIXELS or max(width, height) > MAX_UPLOAD_EDGE:
                    raise ValueError("Image exceeds 32 megapixels or 8192 pixels on one edge.")
                if getattr(source, "n_frames", 1) != 1:
                    raise ValueError("Animated or multi-frame images are not supported.")
                source.verify()
            with Image.open(io.BytesIO(payload), formats=sorted(UPLOAD_FORMATS)) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                image.load()
    except (OSError, SyntaxError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ValueError("Image could not be decoded safely; it may be corrupt.") from exc
    return image, {"image_width": image.width, "image_height": image.height, "image_bytes": len(payload)}


def upload_tensor(image, size: int) -> torch.Tensor:
    """Same deterministic RGB padding/normalization contract as image_data."""
    from PIL import Image, ImageOps

    if not 32 <= size <= 512:
        raise ValueError("Unsupported image preprocessing size.")
    padded = ImageOps.pad(image, (size, size), method=Image.Resampling.BILINEAR, color=(127, 127, 127))
    array = np.asarray(padded, dtype=np.float32).copy() / 127.5 - 1.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()
