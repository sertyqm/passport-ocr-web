"""
Passport OCR API — FastAPI application entry point.

Run with::

    uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

Or simply::

    python -m backend.main
"""

from __future__ import annotations

import io
import logging
import os
import sys

# ── Fix Windows console encoding (EasyOCR progress bar uses Unicode) ──
if sys.platform == "win32":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.config import FRONTEND_DIR
from backend.routers.scan import router as scan_router

# ──────────────────────────────────────────────
# Logging setup
# ──────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# FastAPI app
# ──────────────────────────────────────────────
app = FastAPI(
    title="Passport OCR API",
    version="1.0.0",
    description=(
        "Upload a passport scan and receive structured MRZ data, "
        "a cropped portrait photo, and confidence scores."
    ),
)

# ── CORS (wide open for local development) ────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── API router ────────────────────────────────
app.include_router(scan_router)

# ── Frontend static files ─────────────────────
if FRONTEND_DIR.is_dir():
    app.mount(
        "/",
        StaticFiles(directory=str(FRONTEND_DIR), html=True),
        name="frontend",
    )
    logger.info("Serving frontend from %s", FRONTEND_DIR)
else:
    logger.warning(
        "Frontend directory not found at %s — static files will not be served",
        FRONTEND_DIR,
    )


# ──────────────────────────────────────────────
# Direct execution
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
