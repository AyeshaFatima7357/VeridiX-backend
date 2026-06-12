"""
VeridiX — DeepFake Detector  |  FastAPI Backend Entry Point
============================================================

Render free-tier hard constraints (strictly enforced):
  • 512 MB RAM  — no local AI/ML models, ever
  • 10 MB upload — frontend always sends a JPEG frame, never raw video
  • Sleeps after 15 min idle — GET /health keeps it alive

In-memory cache
  result_cache: dict = {}
  key   → MD5 hex digest of the image bytes
  value → complete response dict from last successful detection

  • Resets on Render restart — intentional, no Redis/DB/cost needed
  • Survives repeated demo uploads during judging (same image = 1 API call)
  • Injected into routes/detect.py so both modules share the same object
"""

import logging
import os

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from models.schemas import HealthResponse
from routes import detect as detect_module

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
)
logger = logging.getLogger("veridix.main")

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
load_dotenv()

# ---------------------------------------------------------------------------
# In-memory MD5 result cache
# ---------------------------------------------------------------------------
result_cache: dict = {}

# Inject the shared cache into the detect router module so both share
# the same dict object (no import cycles, no Redis, zero cost).
detect_module.result_cache = result_cache

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="VeridiX API",
    description=(
        "AI-powered deepfake detection backend. "
        "Accepts JPEG/PNG images and returns a verdict, confidence score, "
        "and heatmap overlay. Powered by Sightengine + Hive AI."
    ),
    version="1.0.0",
)

# ---------------------------------------------------------------------------
# CORS — allow all origins for hackathon demo
# ---------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Global exception handler
# Ensures raw tracebacks NEVER reach the frontend.
# HTTPExceptions still propagate with their own status/detail.
# ---------------------------------------------------------------------------
from fastapi.exceptions import HTTPException as FastAPIHTTPException
from starlette.exceptions import HTTPException as StarletteHTTPException


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    """Catch-all: convert any unhandled Python exception to a clean 500."""
    logger.exception("Unhandled exception on %s", request.url.path)
    return JSONResponse(
        status_code=500,
        content={
            "status":  "error",
            "message": "An unexpected server error occurred. Please try again.",
        },
    )


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    """
    Normalise HTTPException responses.

    Preserves the exact error dict that routes/detect.py builds
    (e.g. {"error": "..."}) while also handling 429 rate-limit
    responses with the VeridiX-standard message shape.
    """
    # 429 — rate limit (from either Sightengine or Hive AI propagation)
    if exc.status_code == 429:
        logger.warning("WARNING: Sightengine rate limit hit.")
        return JSONResponse(
            status_code=503,
            content={
                "status":  "error",
                "message": (
                    "Hackathon API limits reached. "
                    "Use a cached demo image or try again in 60 seconds."
                ),
            },
        )

    # All other HTTP errors — pass through the detail as-is
    detail = exc.detail
    if isinstance(detail, str):
        detail = {"error": detail}

    return JSONResponse(status_code=exc.status_code, content=detail)


# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------
app.include_router(detect_module.router, tags=["Detection"])


# ---------------------------------------------------------------------------
# Health check
# Keeps Render free tier alive; frontend pings on load to detect cold starts.
# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health():
    """Returns {"status": "online"}."""
    return {"status": "online"}


# ---------------------------------------------------------------------------
# Root
# ---------------------------------------------------------------------------
@app.get("/", tags=["Health"])
async def root():
    return {
        "app":     "VeridiX",
        "version": "1.0.0",
        "docs":    "/docs",
        "health":  "/health",
        "cache_size": len(result_cache),   # handy debug info
    }
