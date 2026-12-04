from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from vision_app.api import router

PROJECT_ROOT = Path(__file__).resolve().parent
PUBLIC_DIR = PROJECT_ROOT / "public"

app = FastAPI(
    title="금속 표면 검사 교육 앱",
    description="KolektorSDD 기반 교육용 분류 모델 시연 서비스",
)
app.include_router(router)

if not os.environ.get("VERCEL"):
    app.mount("/", StaticFiles(directory=PUBLIC_DIR, html=True), name="frontend")
