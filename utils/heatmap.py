"""
utils/heatmap.py — Pillow-based heatmap overlay generator.

generate_heatmap(image_bytes, bounding_boxes) -> str

Draws visual manipulation indicators on the image and returns a
base64-encoded JPEG string for direct use in an <img> tag:
    src={`data:image/jpeg;base64,${result.heatmap_base64}`}

No ML models are loaded here — pure image processing only.
"""

import base64
import io
import logging

from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger("veridix.heatmap")

# ---------------------------------------------------------------------------
# Visual constants
# ---------------------------------------------------------------------------
BOX_OUTLINE_COLOR  = (255, 50, 50)      # danger red — RGB
BOX_OUTLINE_WIDTH  = 3                  # px
FILL_ALPHA         = 80                 # 0–255 semi-transparent red fill
TEXT_COLOR         = (255, 255, 255)    # white labels
BORDER_COLOR       = (255, 50, 50)      # full-image border when no boxes
BORDER_WIDTH       = 6                  # px — no-box fallback border
JPEG_QUALITY       = 85


def generate_heatmap(image_bytes: bytes, bounding_boxes: list) -> str:
    """
    Draw manipulation overlay on *image_bytes* and return a base64 JPEG.

    Args:
        image_bytes:    Raw JPEG or PNG bytes.
        bounding_boxes: List of dicts with keys "x", "y", "w", "h"
                        (pixel coordinates from Sightengine).
                        Pass an empty list for the Hive AI fallback path.

    Returns:
        Base64-encoded JPEG string (no data-URI prefix).
        Returns empty string on any processing failure so the caller
        never crashes over a heatmap error.
    """
    if not image_bytes:
        return ""

    try:
        # ------------------------------------------------------------------
        # 1. Open and normalise to RGB
        # ------------------------------------------------------------------
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img_w, img_h = img.size

        # ------------------------------------------------------------------
        # 2. Branch: boxes present vs. no boxes (Hive AI fallback)
        # ------------------------------------------------------------------
        if bounding_boxes:
            img = _draw_boxes(img, bounding_boxes, img_w, img_h)
        else:
            img = _draw_full_border(img, img_w, img_h)

        # ------------------------------------------------------------------
        # 3. Encode to JPEG base64
        # ------------------------------------------------------------------
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=JPEG_QUALITY)
        buffer.seek(0)
        return base64.b64encode(buffer.read()).decode("utf-8")

    except Exception as exc:
        # Never let a heatmap failure crash the detection pipeline
        logger.warning("Heatmap generation failed: %s", exc)
        return ""


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _draw_boxes(img: Image.Image, bounding_boxes: list,
                img_w: int, img_h: int) -> Image.Image:
    """
    Draw a red outline + semi-transparent fill + label for each bounding box.
    """
    # Work in RGBA so we can composite a transparent fill layer
    base_rgba = img.convert("RGBA")

    for box in bounding_boxes:
        try:
            x = int(box.get("x", 0))
            y = int(box.get("y", 0))
            # Support both "w"/"h" (sightengine_service) and "width"/"height"
            w = int(box.get("w", box.get("width",  0)))
            h = int(box.get("h", box.get("height", 0)))

            if w <= 0 or h <= 0:
                continue

            # Clamp to image bounds
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(img_w, x + w)
            y2 = min(img_h, y + h)

            # ---- Semi-transparent fill ----
            fill_layer = Image.new("RGBA", base_rgba.size, (0, 0, 0, 0))
            fill_draw  = ImageDraw.Draw(fill_layer)
            fill_draw.rectangle(
                [x1, y1, x2, y2],
                fill=(*BOX_OUTLINE_COLOR, FILL_ALPHA),   # (255,50,50,80)
            )
            base_rgba = Image.alpha_composite(base_rgba, fill_layer)

            # ---- Red outline ----
            outline_draw = ImageDraw.Draw(base_rgba)
            for i in range(BOX_OUTLINE_WIDTH):
                outline_draw.rectangle(
                    [x1 + i, y1 + i, x2 - i, y2 - i],
                    outline=(*BOX_OUTLINE_COLOR, 255),
                )

            # ---- White label above the box ----
            label     = "Manipulation Detected"
            font      = _default_font()
            label_x   = x1
            label_y   = max(0, y1 - 18)          # above the box, clamped to top

            # Dark background pill for readability
            try:
                bbox = outline_draw.textbbox((label_x, label_y), label, font=font)
                outline_draw.rectangle(
                    [bbox[0] - 2, bbox[1] - 2, bbox[2] + 2, bbox[3] + 2],
                    fill=(30, 30, 30, 200),
                )
            except AttributeError:
                pass   # older Pillow without textbbox

            outline_draw.text(
                (label_x, label_y),
                label,
                fill=TEXT_COLOR,
                font=font,
            )

        except (TypeError, ValueError) as exc:
            logger.warning("Skipped malformed bounding box %s: %s", box, exc)
            continue

    return base_rgba.convert("RGB")


def _draw_full_border(img: Image.Image, img_w: int, img_h: int) -> Image.Image:
    """
    No bounding boxes available (Hive AI fallback).
    Draw a thick red border around the entire image and add a label at the top.
    """
    draw = ImageDraw.Draw(img)

    # Thick red border
    for i in range(BORDER_WIDTH):
        draw.rectangle(
            [i, i, img_w - 1 - i, img_h - 1 - i],
            outline=BORDER_COLOR,
        )

    # Label at top-centre
    label  = "Deepfake Signals Detected — Region Unspecified"
    font   = _default_font()
    label_x = 10
    label_y = BORDER_WIDTH + 4

    # Dark background for readability
    try:
        bbox = draw.textbbox((label_x, label_y), label, font=font)
        draw.rectangle(
            [bbox[0] - 4, bbox[1] - 2, bbox[2] + 4, bbox[3] + 2],
            fill=(30, 30, 30, 200),
        )
    except AttributeError:
        pass   # older Pillow

    draw.text(
        (label_x, label_y),
        label,
        fill=TEXT_COLOR,
        font=font,
    )

    return img


def _default_font() -> ImageFont.ImageFont:
    """
    Return a Pillow font.  Falls back to the built-in bitmap font if no
    system TrueType font is available (guaranteed on Render free tier).
    """
    try:
        return ImageFont.truetype("arial.ttf", size=14)
    except (IOError, OSError):
        pass
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size=14)
    except (IOError, OSError):
        pass
    return ImageFont.load_default()
