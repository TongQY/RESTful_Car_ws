import base64
import binascii
import io
from typing import Tuple

from fastapi import HTTPException, status
from PIL import Image, ImageOps


def strip_data_url(image_base64: str) -> str:
    """Accept either plain base64 or data:image/...;base64,... strings."""

    if "," in image_base64 and image_base64.strip().lower().startswith("data:"):
        return image_base64.split(",", 1)[1]
    return image_base64


def decode_base64_image(image_base64: str, max_image_mb: int) -> Tuple[Image.Image, bytes]:
    """Decode a base64 image into a normalized RGB PIL image and original bytes."""

    try:
        raw = base64.b64decode(strip_data_url(image_base64), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="image_base64 is not valid base64.",
        ) from exc

    max_bytes = max_image_mb * 1024 * 1024
    if len(raw) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Image is too large. Max allowed size is {max_image_mb} MB.",
        )

    try:
        image = Image.open(io.BytesIO(raw))
        image = ImageOps.exif_transpose(image).convert("RGB")
    except Exception as exc:  # Pillow raises several concrete exceptions depending on format
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="image_base64 could not be decoded as an image.",
        ) from exc

    return image, raw


def pil_to_jpeg_bytes(image: Image.Image, quality: int = 90) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()
