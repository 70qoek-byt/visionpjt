import asyncio
from pathlib import Path

import httpx

from main import app

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def request(method: str, url: str, **kwargs) -> httpx.Response:
    async def send() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            return await client.request(method, url, **kwargs)

    return asyncio.run(send())


def test_trained_model_and_fixed_samples_are_available_end_to_end() -> None:
    home = request("GET", "/")
    health = request("GET", "/api/health")
    sample_response = request("GET", "/api/samples")

    assert home.status_code == 200
    assert "표면 검사" in home.text
    assert health.json()["model_ready"] is True
    assert sample_response.status_code == 200

    samples = sample_response.json()["samples"]
    assert [sample["expected_label"] for sample in samples] == [
        "normal",
        "normal",
        "defect",
        "defect",
    ]
    for sample in samples:
        assert "mask" not in sample
        image_response = request("GET", sample["image_url"])
        assert image_response.status_code == 200

    prediction = request(
        "POST",
        "/api/predict",
        files={
            "file": (
                "fixed-sample.jpg",
                request("GET", samples[0]["image_url"]).content,
                "image/jpeg",
            )
        },
    )
    result = prediction.json()
    assert prediction.status_code == 200
    assert result["label"] in {"normal", "defect"}
    assert 0 <= result["defect_score"] <= 1
    assert result["score_type"] == "uncalibrated_model_score"
    assert 0 <= result["threshold"] <= 1
