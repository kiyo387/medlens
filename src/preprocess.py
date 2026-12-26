"""Stage 02 — OpenCV preprocessing for printed prescriptions & blister strips."""

from __future__ import annotations

from dataclasses import dataclass
import io
from typing import Sequence

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageOps

MAX_IMAGE_BYTES = 15 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


@dataclass
class PreprocessResult:
    original_rgb: np.ndarray
    resized_rgb: np.ndarray
    grayscale: np.ndarray
    enhanced_gray: np.ndarray
    binary: np.ndarray
    scale_factor: float


def edit_image_bytes(
    image_bytes: bytes,
    rotate_deg: int = 0,
    crop_x: tuple[int, int] = (0, 100),
    crop_y: tuple[int, int] = (0, 100),
    brightness: float = 1.0,
    contrast: float = 1.0,
) -> bytes:
    """Apply clockwise rotation, percentage crop, brightness, and contrast using Pillow."""
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Image is too large (max 15 MB). Please upload a smaller photo.")
    try:
        with Image.open(io.BytesIO(image_bytes)) as opened:
            im = ImageOps.exif_transpose(opened).convert("RGB")
    except Image.DecompressionBombError as exc:
        raise ValueError("Image dimensions are too large. Please upload a standard photo.") from exc
    except Exception as exc:
        raise ValueError("Could not decode image bytes. Please upload a valid PNG/JPG/WEBP photo.") from exc

    deg = rotate_deg % 360
    if deg == 90:
        im = im.transpose(Image.Transpose.ROTATE_270)
    elif deg == 180:
        im = im.transpose(Image.Transpose.ROTATE_180)
    elif deg == 270:
        im = im.transpose(Image.Transpose.ROTATE_90)

    w, h = im.size
    left = round(w * max(0, min(95, crop_x[0])) / 100)
    right = round(w * max(5, min(100, crop_x[1])) / 100)
    if right - left < 16:
        left, right = 0, w
    top = round(h * max(0, min(95, crop_y[0])) / 100)
    bottom = round(h * max(5, min(100, crop_y[1])) / 100)
    if bottom - top < 16:
        top, bottom = 0, h
    if (left, top, right, bottom) != (0, 0, w, h):
        im = im.crop((left, top, right, bottom))

    if abs(brightness - 1.0) > 1e-3:
        im = ImageEnhance.Brightness(im).enhance(brightness)
    if abs(contrast - 1.0) > 1e-3:
        im = ImageEnhance.Contrast(im).enhance(contrast)

    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _to_rgb_array(image_input: bytes | np.ndarray | Image.Image) -> np.ndarray:
    """Decode bytes, PIL Image, or numpy array into an RGB uint8 ndarray."""
    if isinstance(image_input, (bytes, bytearray)):
        if len(image_input) > MAX_IMAGE_BYTES:
            raise ValueError("Image is too large (max 15 MB). Please upload a smaller photo.")
        buf = np.frombuffer(image_input, dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Could not decode image bytes. Please upload a valid PNG/JPG/WEBP photo.")
        if bgr.shape[0] * bgr.shape[1] > MAX_IMAGE_PIXELS:
            raise ValueError("Image dimensions are too large. Please upload a standard photo.")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if isinstance(image_input, Image.Image):
        img = ImageOps.exif_transpose(image_input).convert("RGB")
        return np.array(img, dtype=np.uint8)
    if isinstance(image_input, np.ndarray):
        if image_input.ndim == 2:
            return cv2.cvtColor(image_input, cv2.COLOR_GRAY2RGB)
        if image_input.shape[2] == 4:
            return cv2.cvtColor(image_input, cv2.COLOR_RGBA2RGB)
        return image_input.copy()
    raise TypeError(f"Unsupported image input type: {type(image_input)!r}")


def preprocess_image(
    image_input: bytes | np.ndarray | Image.Image,
    min_width: int = 1200,
    max_side: int = 2200,
) -> PreprocessResult:
    """Resize, grayscale, glare-reduce (CLAHE), and binarize a printed Rx/strip image."""
    orig = _to_rgb_array(image_input)
    h, w = orig.shape[:2]
    is_low_res = min(h, w) < 450
    target_min_w = 900 if is_low_res else min_width

    scale = 1.0
    if w < target_min_w:
        scale = target_min_w / max(w, 1)
    if max(h * scale, w * scale) > max_side:
        scale = max_side / max(h, w, 1)

    if abs(scale - 1.0) > 1e-3:
        interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
        resized = cv2.resize(
            orig,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=interp,
        )
    else:
        resized = orig.copy()

    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)

    # Reduce metallic foil glare and uneven lighting while preserving crisp printed text.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    if is_low_res:
        # Skip bilateral smoothing on tiny thumbnails so 7-10px text isn't smeared; gently sharpen instead.
        blur = cv2.GaussianBlur(enhanced, (0, 0), 1.2)
        enhanced = cv2.addWeighted(enhanced, 1.5, blur, -0.5, 0)
    else:
        enhanced = cv2.bilateralFilter(enhanced, d=5, sigmaColor=35, sigmaSpace=35)

    binary = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )

    return PreprocessResult(
        original_rgb=orig,
        resized_rgb=resized,
        grayscale=gray,
        enhanced_gray=enhanced,
        binary=binary,
        scale_factor=scale,
    )


def crop_bbox(
    image_rgb: np.ndarray,
    bbox: Sequence[int] | None,
    pad: int = 14,
) -> np.ndarray | None:
    """Crop a padded RGB strip snippet around an OCR bounding box for human verification."""
    if bbox is None or len(bbox) != 4:
        return None
    h, w = image_rgb.shape[:2]
    x1, y1, x2, y2 = bbox
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(w, x2 + pad)
    y2 = min(h, y2 + pad)
    if x2 <= x1 or y2 <= y1:
        return None
    return image_rgb[y1:y2, x1:x2].copy()


def draw_ocr_overlay(image_rgb: np.ndarray, lines: Sequence[object]) -> np.ndarray:
    """Annotate resized RGB image with color-coded OCR confidence boxes."""
    canvas = image_rgb.copy()
    for line in lines:
        bbox = getattr(line, "bbox", None)
        conf = float(getattr(line, "confidence", 0.0))
        if not bbox or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = bbox
        if conf >= 85.0:
            color = (15, 110, 101)   # Deep teal — verified
        elif conf >= 65.0:
            color = (184, 83, 14)    # Amber — review
        else:
            color = (185, 28, 28)    # Crimson — blocked
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)
        label = f"{conf:.0f}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        badge_y1 = max(0, y1 - th - 8)
        cv2.rectangle(canvas, (x1, badge_y1), (x1 + tw + 10, badge_y1 + th + 8), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 5, badge_y1 + th + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return canvas
