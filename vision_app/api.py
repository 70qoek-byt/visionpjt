from __future__ import annotations

import json
import os
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Any, Literal

import joblib
import httpx
from docx import Document
from fastapi import APIRouter, File, Header, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from vision_app.preprocessing import RUNTIME_VERSIONS, extract_features

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.environ.get("MODEL_PATH", PROJECT_ROOT / "models" / "model.joblib"))
SAMPLES_PATH = Path(__file__).with_name("demo_samples.json")
MAX_UPLOAD_BYTES = 4 * 1024 * 1024
GEMINI_MODEL = "gemini-3.5-flash-lite"
router = APIRouter(prefix="/api")


class ModelUnavailableError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def load_model() -> dict[str, Any]:
    if not MODEL_PATH.is_file():
        raise ModelUnavailableError(f"학습 모델을 찾을 수 없습니다: {MODEL_PATH}")
    payload = joblib.load(MODEL_PATH)
    if not isinstance(payload, dict) or not {"pipeline", "threshold"} <= payload.keys():
        raise ValueError("모델 파일의 구조가 올바르지 않습니다.")
    if payload.get("runtime_versions") != RUNTIME_VERSIONS:
        raise ModelUnavailableError("학습 시 런타임과 현재 런타임 패키지 버전이 다릅니다.")
    return payload


def _model_score(image_bytes: bytes) -> tuple[dict[str, Any], float]:
    try:
        payload = load_model()
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail="학습 모델 또는 런타임 버전이 준비되지 않았습니다.") from exc
    features = extract_features(image_bytes).reshape(1, -1)
    score = float(payload["pipeline"].predict_proba(features)[0, 1])
    return payload, score


@router.get("/health")
def health() -> dict[str, bool]:
    try:
        load_model()
    except ModelUnavailableError:
        return {"ok": True, "model_ready": False}
    return {"ok": True, "model_ready": True}


@router.get("/samples")
def samples() -> dict:
    if not SAMPLES_PATH.is_file():
        raise HTTPException(status_code=503, detail="사전 선정 시험 샘플이 준비되지 않았습니다.")
    return {"samples": json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))}


@router.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict[str, str | float]:
    try:
        image_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    finally:
        await file.close()
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="이미지는 4 MiB 이하로 업로드해 주세요.")
    try:
        payload, score = _model_score(image_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc

    threshold = float(payload["threshold"])
    label = "defect" if score >= threshold else "normal"
    return {
        "label": label,
        "defect_score": round(score, 6),
        "threshold": round(threshold, 6),
        "score_type": "uncalibrated_model_score",
    }


class DraftRequest(BaseModel):
    result: Literal["normal", "defect"]
    defect_score: float = Field(ge=0, le=1)
    product_name: str = Field(default="", max_length=120)
    memo: str = Field(default="", max_length=1000)


class ReportRequest(BaseModel):
    product_name: str = Field(default="", max_length=120)
    memo: str = Field(default="", max_length=1000)
    result: Literal["normal", "defect"]
    defect_score: float = Field(ge=0, le=1)
    draft_text: str = Field(min_length=1, max_length=8000)
    draft_source: Literal["practice", "gemini"]
    review_confirmed: bool


def _create_gemini_draft(api_key: str, prompt: str) -> str:
    client = genai.Client(api_key=api_key)
    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=genai_types.GenerateContentConfig(
                system_instruction=(
                    "한국어 제조 검사 보고서의 교육용 초안을 작성합니다. "
                    "전달된 검사 결과를 바꾸거나 근거 없는 원인·조치·품질 보증을 추가하지 마세요. "
                    "불확실성을 분명히 하고 실제 판정은 사람이 검토해야 한다고 표시하세요."
                ),
                max_output_tokens=500,
            ),
        )
        return (response.text or "").strip()
    finally:
        client.close()


@router.post("/gemini/draft")
async def gemini_draft(
    request: DraftRequest,
    x_gemini_api_key: str | None = Header(default=None, alias="X-Gemini-API-Key"),
) -> dict[str, str]:
    if not x_gemini_api_key or not x_gemini_api_key.strip():
        raise HTTPException(status_code=401, detail="Gemini API 키를 입력해 주세요.")
    label_text = "불량" if request.result == "defect" else "정상"
    prompt = (
        "다음 검사 정보를 바탕으로 사람이 수정할 간결한 보고서 초안을 작성하세요.\n"
        f"판정: {label_text}\n"
        f"보정되지 않은 불량 모델 점수: {request.defect_score:.4f}\n"
        f"제품명: {request.product_name or '(미입력)'}\n"
        f"사용자 메모: {request.memo or '(미입력)'}\n"
        "이 결과는 KolektorSDD 금속 표면 데이터 기반 교육 모델의 추정이며 "
        "임의 제품의 품질을 보증하지 않습니다."
    )
    try:
        draft = await run_in_threadpool(_create_gemini_draft, x_gemini_api_key.strip(), prompt)
    except (TimeoutError, httpx.TimeoutException) as exc:
        raise HTTPException(
            status_code=504,
            detail="Gemini 응답 시간이 초과되었습니다. 잠시 후 다시 시도해 주세요.",
        ) from exc
    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=502,
            detail="Gemini 서비스에 연결하지 못했습니다.",
        ) from exc
    except genai_errors.APIError as exc:
        if exc.code == 429:
            raise HTTPException(
                status_code=429,
                detail="Gemini 요청 한도에 도달했습니다. AI Studio에서 프로젝트 한도를 확인해 주세요.",
            ) from exc
        if exc.code in (401, 403):
            raise HTTPException(
                status_code=401,
                detail="Gemini API 키가 거부되었습니다. 키와 프로젝트 설정을 확인해 주세요.",
            ) from exc
        raise HTTPException(
            status_code=502,
            detail=f"Gemini API 요청이 실패했습니다 (상태 코드 {exc.code}).",
        ) from exc
    if not draft:
        raise HTTPException(status_code=502, detail="Gemini가 빈 초안을 반환했습니다.")
    return {"draft": draft, "source": "gemini", "model": GEMINI_MODEL}


@router.post("/report.docx")
def download_report(request: ReportRequest) -> StreamingResponse:
    if not request.review_confirmed:
        raise HTTPException(status_code=400, detail="초안을 검토한 뒤 확인란을 선택해 주세요.")
    document = Document()
    document.add_heading("금속 표면 검사 보고서", 0)
    document.add_paragraph("교육용 모델 초안 — 임의 제품의 품질을 보증하지 않습니다.")
    document.add_paragraph(f"제품명: {request.product_name or '미입력'}")
    document.add_paragraph(
        f"모델 판정: {'불량' if request.result == 'defect' else '정상'}"
    )
    document.add_paragraph(
        f"불량 모델 점수: {request.defect_score:.1%} (보정된 실제 불량 확률이 아님)"
    )
    document.add_paragraph(f"초안 유형: {'Gemini 생성' if request.draft_source == 'gemini' else '연습용'}")
    if request.memo:
        document.add_heading("사용자 메모", level=1)
        document.add_paragraph(request.memo)
    document.add_heading("검토한 보고서 초안", level=1)
    for paragraph in request.draft_text.splitlines():
        document.add_paragraph(paragraph)
    buffer = BytesIO()
    document.save(buffer)
    buffer.seek(0)
    return StreamingResponse(
        buffer,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={
            "Content-Disposition": 'attachment; filename="inspection-report.docx"',
            "Cache-Control": "no-store",
        },
    )
