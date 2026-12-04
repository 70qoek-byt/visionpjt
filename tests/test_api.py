import asyncio
from io import BytesIO
from types import SimpleNamespace

import httpx
import numpy as np
from docx import Document
from PIL import Image

import vision_app.api as api
from main import app


def request(method: str, url: str, **kwargs) -> httpx.Response:
    async def send() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            return await client.request(method, url, **kwargs)

    return asyncio.run(send())


class FixedPipeline:
    def predict_proba(self, features):
        assert features.shape[0] == 1
        return np.asarray([[0.2, 0.8]])


def jpeg_bytes() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (100, 240), (120, 140, 160)).save(buffer, format="JPEG")
    return buffer.getvalue()


def test_prediction_uses_model_score_and_threshold(monkeypatch) -> None:
    monkeypatch.setattr(
        api,
        "load_model",
        lambda: {"pipeline": FixedPipeline(), "threshold": 0.6},
    )
    response = request(
        "POST",
        "/api/predict",
        files={"file": ("sample.jpg", jpeg_bytes(), "image/jpeg")},
    )

    assert response.status_code == 200
    assert response.json() == {
        "label": "defect",
        "defect_score": 0.8,
        "threshold": 0.6,
        "score_type": "uncalibrated_model_score",
    }


def test_upload_limit_is_enforced_before_decoding(monkeypatch) -> None:
    monkeypatch.setattr(api, "load_model", lambda: {"pipeline": FixedPipeline(), "threshold": 0.6})
    response = request(
        "POST",
        "/api/predict",
        files={"file": ("large.jpg", b"x" * (api.MAX_UPLOAD_BYTES + 1), "image/jpeg")},
    )

    assert response.status_code == 413


def test_gemini_receives_only_report_fields_and_key_header(monkeypatch) -> None:
    received = {}

    def fake_generate(api_key: str, prompt: str) -> str:
        received["key"] = api_key
        received["prompt"] = prompt
        return "검토가 필요한 교육용 초안"

    monkeypatch.setattr(api, "_create_gemini_draft", fake_generate)
    response = request(
        "POST",
        "/api/gemini/draft",
        headers={"X-Gemini-API-Key": "test-key-not-a-secret"},
        json={
            "result": "defect",
            "defect_score": 0.72,
            "product_name": "시험 부품",
            "memo": "관찰 메모",
        },
    )

    assert response.status_code == 200
    assert received["key"] == "test-key-not-a-secret"
    assert "시험 부품" in received["prompt"]
    assert "관찰 메모" in received["prompt"]
    assert "test-key-not-a-secret" not in response.text
    assert "image" not in received["prompt"].lower()


def test_gemini_gateway_uses_text_only_generation_and_closes_client(monkeypatch) -> None:
    captured = {}

    class FakeModels:
        def generate_content(self, **kwargs):
            captured["request"] = kwargs
            return SimpleNamespace(text="Gemini 초안")

    class FakeClient:
        def __init__(self, *, api_key):
            captured["api_key"] = api_key
            self.models = FakeModels()

        def close(self):
            captured["closed"] = True

    monkeypatch.setattr(api.genai, "Client", FakeClient)
    result = api._create_gemini_draft("test-key-not-a-secret", "검사 정보만 포함된 프롬프트")

    assert result == "Gemini 초안"
    assert captured["api_key"] == "test-key-not-a-secret"
    assert captured["request"]["model"] == api.GEMINI_MODEL
    assert captured["request"]["contents"] == "검사 정보만 포함된 프롬프트"
    assert not isinstance(captured["request"]["contents"], (bytes, bytearray))
    assert captured["closed"] is True


def test_word_download_requires_review_and_contains_education_notice() -> None:
    payload = {
        "product_name": "검사용 샘플",
        "memo": "표면 확인",
        "result": "normal",
        "defect_score": 0.12,
        "draft_text": "사람이 검토한 초안입니다.",
        "draft_source": "practice",
        "review_confirmed": False,
    }
    rejected = request("POST", "/api/report.docx", json=payload)
    assert rejected.status_code == 400

    payload["review_confirmed"] = True
    response = request("POST", "/api/report.docx", json=payload)
    document = Document(BytesIO(response.content))
    content = "\n".join(paragraph.text for paragraph in document.paragraphs)
    assert response.status_code == 200
    assert "교육용 모델 초안" in content
    assert "사람이 검토한 초안입니다." in content
