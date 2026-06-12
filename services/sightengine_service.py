"""
Sightengine deepfake detection service — PRIMARY API.

Async function: detect(image_bytes: bytes) -> dict

Never catches exceptions silently.  All failures re-raise so the
/detect route can automatically fall back to Hive AI.
"""

import os
import logging

import httpx
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("veridix.sightengine")

SIGHTENGINE_URL = "https://api.sightengine.com/1.0/check.json"
REQUEST_TIMEOUT = 10.0   # seconds


async def detect(image_bytes: bytes) -> dict:
    """
    Send *image_bytes* to Sightengine for deepfake detection.

    Returns:
        {
            "score":          float,   # 0.0–1.0 deepfake probability
            "bounding_boxes": [        # may be empty list
                {"x": int, "y": int, "w": int, "h": int},
                ...
            ]
        }

    Raises:
        ValueError              — API keys not configured in environment.
        Exception               — Sightengine returned a non-success status
                                  or an unexpected response shape.
        httpx.TimeoutException  — Request timed out (10 s).
        httpx.ConnectError      — Network/connection failure.

    All exceptions propagate to the caller (/detect route) so it can
    automatically fall back to Hive AI.  Nothing is swallowed here.
    """
    api_user   = os.getenv("SIGHTENGINE_API_USER",   "")
    api_secret = os.getenv("SIGHTENGINE_API_SECRET", "")

    if not api_user or not api_secret:
        raise ValueError(
            "SIGHTENGINE_API_USER and SIGHTENGINE_API_SECRET must be set "
            "in environment variables."
        )

    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
        response = await client.post(
            SIGHTENGINE_URL,
            data={
                "api_user":   api_user,
                "api_secret": api_secret,
                "models":     "deepfake",
            },
            files={
                "media": ("image.jpg", image_bytes, "image/jpeg"),
            },
        )

    # -----------------------------------------------------------------------
    # HTTP-level errors (4xx / 5xx) — re-raise so caller falls back
    # -----------------------------------------------------------------------
    response.raise_for_status()

    data = response.json()

    # -----------------------------------------------------------------------
    # Application-level success check
    # Sightengine returns {"status": "success", ...} on success,
    # or {"status": "failure", "error": {...}} on API-level errors.
    # -----------------------------------------------------------------------
    if data.get("status") != "success":
        raise Exception(
            f"Sightengine returned non-success status. Raw response: {response.text}"
        )

    # -----------------------------------------------------------------------
    # Extract deepfake score — response["type"]["deepfake"]
    # -----------------------------------------------------------------------
    try:
        score = float(data["type"]["deepfake"])
    except (KeyError, TypeError, ValueError) as exc:
        raise Exception(
            f"Sightengine response missing 'type.deepfake' field. "
            f"Raw response: {response.text}"
        ) from exc

    # -----------------------------------------------------------------------
    # Extract bounding boxes — response["faces"] (may be absent or empty)
    # Each face object may contain x, y, width, height.
    # -----------------------------------------------------------------------
    bounding_boxes: list[dict] = []

    for face in data.get("faces", []):
        try:
            bounding_boxes.append({
                "x": int(face["x"]),
                "y": int(face["y"]),
                "w": int(face["width"]),
                "h": int(face["height"]),
            })
        except (KeyError, TypeError, ValueError):
            # Skip malformed face entries — still return what we have
            logger.warning("Skipped malformed face bounding box: %s", face)
            continue

    logger.info(
        "Sightengine result — score: %.4f, faces: %d",
        score,
        len(bounding_boxes),
    )

    return {
        "score":          score,
        "bounding_boxes": bounding_boxes,
    }
