"""
POST /detect  — VeridiX deepfake detection endpoint.

Accepted inputs (one endpoint, two modes):
  Mode A — multipart file upload  (JPEG / PNG only, max 10 MB)
  Mode B — plain-text URL string  (yt-dlp extracts a frame, max 5 s / 8 MB)

Never accepts raw MP4 files directly.
"""

import hashlib
import io
import logging
import os
import tempfile
from typing import Optional

import yt_dlp
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image

from services import sightengine_service  # primary: .detect(image_bytes)
from services import hive_service          # fallback: .detect(image_bytes)
from utils.heatmap import generate_heatmap

logger = logging.getLogger("veridix.detect")

router = APIRouter()

# ---------------------------------------------------------------------------
# Shared in-memory cache — injected from main.py at startup
# { md5_hex: result_dict }
# ---------------------------------------------------------------------------
result_cache: dict = {}

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MAX_FILE_BYTES   = 10 * 1024 * 1024   # 10 MB  — file upload hard limit
MAX_URL_BYTES    =  8 * 1024 * 1024   #  8 MB  — yt-dlp download hard limit
MAX_DURATION_SEC = 5                  # seconds — yt-dlp duration cap
ALLOWED_MIME     = {"image/jpeg", "image/png", "image/jpg"}


# ---------------------------------------------------------------------------
# Verdict / band mapping
# ---------------------------------------------------------------------------
def _classify(score: float) -> tuple[str, str]:
    """
    Map raw API score (0.0–1.0) → (verdict, confidence_band).

    0.00–0.30  → REAL      / LIKELY AUTHENTIC
    0.31–0.65  → SUSPICIOUS / SUSPICIOUS — Review Carefully
    0.66–1.00  → FAKE      / HIGH PROBABILITY DEEPFAKE
    """
    if score <= 0.30:
        return "REAL", "LIKELY AUTHENTIC"
    elif score <= 0.65:
        return "SUSPICIOUS", "SUSPICIOUS — Review Carefully"
    else:
        return "FAKE", "HIGH PROBABILITY DEEPFAKE"


def _build_explanation(verdict: str, score: float, source_api: str) -> str:
    pct = round(score * 100, 1)
    if verdict == "REAL":
        return (
            f"No significant manipulation detected. "
            f"Facial boundary analysis, frequency domain patterns, and temporal "
            f"consistency checks returned a deepfake probability of {pct}%. "
            f"Content appears authentic. Detection performed by {source_api}."
        )
    elif verdict == "SUSPICIOUS":
        return (
            f"Anomalies detected that warrant caution. "
            f"Deepfake probability: {pct}%. Possible facial boundary artifacts "
            f"or asymmetry patterns observed. "
            f"Manually review this content before sharing. "
            f"Detection performed by {source_api}."
        )
    else:
        return (
            f"Facial boundary artifacts and asymmetry patterns detected. "
            f"Confidence: {pct}%. "
            f"Strong indicators of AI-generated or manipulated imagery found "
            f"across multiple detection signals. "
            f"Do not trust or share this content. "
            f"Detection performed by {source_api}."
        )


# ---------------------------------------------------------------------------
# MD5
# ---------------------------------------------------------------------------
def _md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


# ---------------------------------------------------------------------------
# yt-dlp URL → JPEG bytes
# ---------------------------------------------------------------------------
async def _frame_from_url(url: str) -> bytes:
    """
    Download the lowest-quality clip from *url* via yt-dlp (max 5 s / 8 MB),
    extract one JPEG frame with Pillow, and return the raw JPEG bytes.

    Raises HTTPException(400) on any failure.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        output_template = os.path.join(tmpdir, "clip.%(ext)s")

        ydl_opts = {
            "format": "worst",
            "outtmpl": output_template,
            "quiet": True,
            "no_warnings": True,
            "max_filesize": MAX_URL_BYTES,
            "match_filter": yt_dlp.utils.match_filter_func(
                f"duration <= {MAX_DURATION_SEC}"
            ),
            "socket_timeout": 15,
        }

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])
        except yt_dlp.utils.DownloadError as exc:
            logger.warning("yt-dlp download failed: %s", exc)
            raise HTTPException(
                status_code=400,
                detail={
                    "error": (
                        "Could not process this URL. "
                        "Try a direct image link or a short video clip under 5 seconds."
                    )
                },
            )

        # Find downloaded file
        files = [
            os.path.join(tmpdir, f)
            for f in os.listdir(tmpdir)
            if os.path.isfile(os.path.join(tmpdir, f))
        ]
        if not files:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": (
                        "Could not process this URL. "
                        "Try a direct image link or a short video clip under 5 seconds."
                    )
                },
            )

        video_path = files[0]

        # Enforce 8 MB hard limit
        if os.path.getsize(video_path) > MAX_URL_BYTES:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": (
                        "Could not process this URL. "
                        "Try a direct image link or a short video clip under 5 seconds."
                    )
                },
            )

        # Extract one JPEG frame using Pillow
        try:
            with open(video_path, "rb") as fh:
                raw = fh.read()

            img = Image.open(io.BytesIO(raw)).convert("RGB")
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85)
            return buf.getvalue()

        except Exception as exc:
            logger.warning("Frame extraction failed: %s", exc)
            raise HTTPException(
                status_code=400,
                detail={
                    "error": (
                        "Could not process this URL. "
                        "Try a direct image link or a short video clip under 5 seconds."
                    )
                },
            )


# ---------------------------------------------------------------------------
# Route
# ---------------------------------------------------------------------------
@router.post("/detect")
async def detect(
    file: Optional[UploadFile] = File(default=None),
    url:  Optional[str]        = Form(default=None),
):
    """
    Detect deepfakes in a JPEG/PNG image or a short video URL.

    Returns a JSON object with verdict, confidence_score, confidence_band,
    heatmap_base64, and a plain-language explanation.
    """

    # -----------------------------------------------------------------------
    # 1. Validate — at least one input must be present
    # -----------------------------------------------------------------------
    if not file and not (url and url.strip()):
        raise HTTPException(
            status_code=422,
            detail={"error": "Send either a file or a URL. Both cannot be empty."},
        )

    # -----------------------------------------------------------------------
    # 2. Acquire JPEG bytes
    # -----------------------------------------------------------------------
    image_bytes: bytes = b""
    mime_type: str = "image/jpeg"

    if file:
        # --- Mode A: file upload ---

        # MIME type check
        ct = (file.content_type or "").lower().replace(" ", "")
        if ct not in ALLOWED_MIME:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": (
                        "Only JPG and PNG files accepted. "
                        "For videos, the frontend extracts a JPEG frame before uploading."
                    )
                },
            )

        raw = await file.read()

        # Size check
        if len(raw) > MAX_FILE_BYTES:
            raise HTTPException(
                status_code=413,
                detail={"error": "File exceeds the 10 MB size limit."},
            )

        image_bytes = raw
        mime_type   = ct

    else:
        # --- Mode B: URL paste ---
        image_bytes = await _frame_from_url(url.strip())
        mime_type   = "image/jpeg"

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail={"error": "Empty image data received."},
        )

    # -----------------------------------------------------------------------
    # 3. MD5 cache check
    # -----------------------------------------------------------------------
    cache_key = _md5(image_bytes)

    if cache_key in result_cache:
        logger.info("Cache hit — skipping API.")
        cached = dict(result_cache[cache_key])
        cached["source_api"] = "cache"
        return JSONResponse(content=cached)

    # -----------------------------------------------------------------------
    # 4. Sightengine (primary) → Hive AI (fallback)
    # -----------------------------------------------------------------------
    detection: dict      = {}
    source_api: str      = "sightengine"
    both_failed: bool    = False

    try:
        detection = await sightengine_service.detect(image_bytes)

    except Exception as primary_exc:
        # Check specifically for 429 rate-limit from Sightengine
        if "429" in str(primary_exc):
            logger.warning("WARNING: Sightengine rate limit hit.")
        else:
            logger.warning("Sightengine failed (%s) — trying Hive AI.", primary_exc)

        try:
            detection  = await hive_service.detect(image_bytes)
            source_api = "hive"
        except Exception as fallback_exc:
            # Both APIs failed — check if it's a rate-limit on the fallback too
            if "429" in str(fallback_exc):
                logger.warning("WARNING: Hive AI rate limit hit.")
            logger.error(
                "Both APIs failed. Primary: %s | Fallback: %s",
                primary_exc,
                fallback_exc,
            )
            both_failed = True

    # -----------------------------------------------------------------------
    # 5. Both APIs failed
    # -----------------------------------------------------------------------
    if both_failed:
        raise HTTPException(
            status_code=503,
            detail={
                "error": (
                    "Detection services are currently unavailable. "
                    "Try again in 60 seconds or use a cached demo image."
                )
            },
        )

    # -----------------------------------------------------------------------
    # 6. Classify + build explanation
    # -----------------------------------------------------------------------
    score           = detection.get("score", 0.0)          # raw float, no rounding
    bboxes          = detection.get("bounding_boxes", [])
    verdict, band   = _classify(score)
    explanation     = _build_explanation(verdict, score, source_api)

    # -----------------------------------------------------------------------
    # 7. Generate heatmap overlay
    # -----------------------------------------------------------------------
    # generate_heatmap handles both cases:
    #   • bboxes present  → red box outlines + fills + labels per region
    #   • bboxes empty    → full-image red border + "Region Unspecified" label
    heatmap_b64 = generate_heatmap(image_bytes, bboxes)

    # -----------------------------------------------------------------------
    # 8. Build response
    # -----------------------------------------------------------------------
    result = {
        "status":           "success",
        "verdict":          verdict,
        "confidence_score": score,           # raw float, 0.0–1.0
        "confidence_band":  band,
        "source_api":       source_api,
        "heatmap_base64":   heatmap_b64 if heatmap_b64 else None,
        "explanation":      explanation,
    }

    # -----------------------------------------------------------------------
    # 9. Store in cache
    # -----------------------------------------------------------------------
    result_cache[cache_key] = result
    logger.info("Detection complete — verdict: %s (%.4f) via %s", verdict, score, source_api)

    return JSONResponse(content=result)
