"""
Hive AI deepfake detection service — FALLBACK API.

Async function: detect(image_bytes: bytes) -> dict

Automatically called by the /detect route when Sightengine fails
for any reason.  Returns the same dict shape as sightengine_service
so the calling code needs no branching.

Never catches exceptions silently.  All failures re-raise so the
/detect route can return HTTP 503 to the frontend.
"""

import os
import logging

import httpx
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("veridix.hive")

HIVE_API_URL    = "https://api.thehive.ai/api/v2/task/sync"
REQUEST_TIMEOUT = 12.0   # slightly longer than Sightengine's 10 s

# Class names Hive AI uses for deepfake / AI-generated content
DEEPFAKE_CLASS_NAMES = {"deepfake", "ai_generated"}


async def detect(image_bytes: bytes) -> dict:
    """
    Send *image_bytes* to Hive AI for deepfake detection.

    Returns:
        {
            "score":          float,   # 0.0–1.0 deepfake probability
            "bounding_boxes": []       # Hive AI does not return bounding boxes
        }

    Raises:
        ValueError              — HIVE_API_KEY not set in environment.
        Exception               — Non-200 response, unexpected response shape,
                                  or missing score field.
        httpx.TimeoutException  — Request timed out (12 s).
        httpx.ConnectError      — Network / connection failure.

    All exceptions propagate to the /detect route, which will return
    HTTP 503 if both APIs have failed.  Nothing is swallowed here.
    """
    api_key = os.getenv("HIVE_API_KEY", "")

    if not api_key:
        raise ValueError(
            "HIVE_API_KEY must be set in environment variables."
        )

    headers = {
        "Authorization": f"Token {api_key}",
        "Accept":        "application/json",
    }

    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
        response = await client.post(
            HIVE_API_URL,
            headers=headers,
            files={
                "media": ("image.jpg", image_bytes, "image/jpeg"),
            },
        )

    # -----------------------------------------------------------------------
    # HTTP-level errors — re-raise so caller returns 503
    # -----------------------------------------------------------------------
    response.raise_for_status()

    data = response.json()

    # -----------------------------------------------------------------------
    # Navigate the Hive AI response structure:
    #
    # {
    #   "status": [
    #     {
    #       "response": {
    #         "output": [
    #           {
    #             "classes": [
    #               {"class": "deepfake",      "score": 0.97},
    #               {"class": "not_deepfake",  "score": 0.03}
    #             ]
    #           }
    #         ]
    #       }
    #     }
    #   ]
    # }
    # -----------------------------------------------------------------------
    try:
        classes: list = (
            data["status"][0]
                ["response"]
                ["output"][0]
                ["classes"]
        )
    except (KeyError, IndexError, TypeError) as exc:
        raise Exception(
            f"Hive AI response has unexpected structure. "
            f"Raw response: {response.text}"
        ) from exc

    # -----------------------------------------------------------------------
    # Find deepfake / ai_generated class score
    # -----------------------------------------------------------------------
    score: float | None = None

    for cls in classes:
        class_name = str(cls.get("class", "")).lower()
        if class_name in DEEPFAKE_CLASS_NAMES:
            try:
                score = float(cls["score"])
            except (KeyError, TypeError, ValueError) as exc:
                raise Exception(
                    f"Hive AI '{class_name}' class has no valid score. "
                    f"Raw response: {response.text}"
                ) from exc
            break

    if score is None:
        raise Exception(
            f"Hive AI response contains no 'deepfake' or 'ai_generated' class. "
            f"Classes returned: {[c.get('class') for c in classes]}. "
            f"Raw response: {response.text}"
        )

    logger.info("Hive AI result — score: %.4f", score)

    return {
        "score":          score,
        "bounding_boxes": [],   # Hive AI does not return spatial bounding boxes
    }
