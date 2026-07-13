from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app as textmetric_app


@pytest.fixture(autouse=True)
def clear_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RAPIDAPI_PROXY_SECRET", raising=False)


@pytest.fixture
def client() -> TestClient:
    return TestClient(textmetric_app.app)


def analyze(client: TestClient, text: str) -> dict[str, Any]:
    response = client.get("/v1/analyze", params={"text": text})
    assert response.status_code == 200
    return response.json()


def codes(body: dict[str, Any]) -> set[str]:
    return {finding["code"] for finding in body["findings"]}


def test_root(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["service"] == textmetric_app.SERVICE_NAME


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": textmetric_app.VERSION}


def test_empty_text(client: TestClient) -> None:
    response = client.get("/v1/analyze", params={"text": ""})
    assert response.status_code == 400
    assert "secret words" not in response.text


def test_short_text(client: TestClient) -> None:
    body = analyze(client, "Short text.")
    assert body["document"]["word_count"] == 2
    assert "TEXT_TOO_SHORT" in codes(body)
    assert body["readability"]["sample_too_short"] is True


def test_text_at_10000_characters(client: TestClient) -> None:
    body = analyze(client, "a" * 10_000)
    assert body["document"]["character_count"] == 10_000


def test_text_too_long(client: TestClient) -> None:
    response = client.get("/v1/analyze", params={"text": "a" * 10_001})
    assert response.status_code == 413
    assert "a" * 100 not in response.text


def test_unicode_and_emoji(client: TestClient) -> None:
    body = analyze(client, "Café mañana 😊. Texto útil.")
    assert body["document"]["emoji_count"] == 1
    assert body["document"]["character_count"] >= 20


def test_spanish_language_and_readability(client: TestClient) -> None:
    text = (
        "Este texto tiene palabras claras para evaluar la lectura. "
        "La estructura es sencilla y mantiene oraciones breves para el lector. "
        "También incluye conectores comunes que ayudan a estimar el idioma español. "
        "El contenido busca ser directo, comprensible y estable para las métricas. "
        "Por eso usamos suficientes palabras y varias oraciones completas."
    )
    body = analyze(client, text)
    assert body["language_estimate"]["estimated_language"] == "Spanish"
    assert body["readability"]["formula_used"].startswith("Fernandez-Huerta")
    assert body["readability"]["sample_too_short"] is False


def test_english_language_and_readability(client: TestClient) -> None:
    text = (
        "This sample text uses clear words for a simple quality check. "
        "The sentences are short enough for most readers to follow with ease. "
        "It includes common English function words that support the language estimate. "
        "The content is direct, practical, and stable for deterministic metrics. "
        "Readers can understand the message without extra context or special tools."
    )
    body = analyze(client, text)
    assert body["language_estimate"]["estimated_language"] == "English"
    assert body["readability"]["formula_used"].startswith("Flesch")
    assert body["readability"]["grade_level_estimated"] is not None


def test_mixed_language(client: TestClient) -> None:
    text = "This text has English words and also tiene palabras en español para mezclar señales."
    body = analyze(client, text)
    assert body["language_estimate"]["estimated_language"] in {"Mixed", "English", "Spanish"}
    if body["language_estimate"]["estimated_language"] == "Mixed":
        assert "MIXED_LANGUAGE" in codes(body)


def test_unknown_language(client: TestClient) -> None:
    body = analyze(client, "ZXQ vrrt blonk krmzz. QPX wrrl zzt.")
    assert body["language_estimate"]["estimated_language"] == "Unknown"
    assert "LANGUAGE_UNCERTAIN" in codes(body)


def test_sentence_and_paragraph_counts(client: TestClient) -> None:
    text = "First sentence. Second sentence!\n\nNew paragraph?"
    body = analyze(client, text)
    assert body["document"]["sentence_count"] == 3
    assert body["document"]["paragraph_count"] == 2


def test_repeated_words_bigrams_and_trigrams(client: TestClient) -> None:
    text = "alpha beta gamma alpha beta gamma alpha beta gamma. clear text follows."
    body = analyze(client, text)
    assert any(item["word"] == "alpha" for item in body["patterns"]["repeated_words"])
    assert any(item["ngram"] == "alpha beta" for item in body["patterns"]["repeated_bigrams"])
    assert any(item["ngram"] == "alpha beta gamma" for item in body["patterns"]["repeated_trigrams"])


def test_uppercase_numbers_and_punctuation(client: TestClient) -> None:
    text = "THIS IS LOUD!!! NUMBERS 1234567890 appear???"
    body = analyze(client, text)
    finding_codes = codes(body)
    assert body["structure"]["uppercase_word_count"] >= 3
    assert body["document"]["digit_count"] == 10
    assert "UPPERCASE_EXCESSIVE" in finding_codes
    assert "PUNCTUATION_EXCESSIVE" in finding_codes


def test_urls_and_emails_are_redacted(client: TestClient) -> None:
    text = "Contact diana.private@example.com or visit https://example.com/path?token=secret&x=1 for details."
    body = analyze(client, text)
    serialized = str(body)
    assert "diana.private@example.com" not in serialized
    assert "token=secret" not in serialized
    assert body["patterns"]["redacted_emails"][0] == "d***@example.com"
    assert body["patterns"]["redacted_urls"][0] == "https://example.com/..."
    assert "EMAIL_DETECTED" in codes(body)


def test_control_character_blocked_and_not_echoed(client: TestClient) -> None:
    response = client.get("/v1/analyze", params={"text": "safe\u0001hidden"})
    assert response.status_code == 400
    assert "safe" not in response.text
    assert "hidden" not in response.text


def test_text_never_returned_complete(client: TestClient) -> None:
    text = "This exact confidential sentence should not be returned anywhere."
    body = analyze(client, text)
    assert text not in str(body)


def test_rapidapi_secret_correct(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAPIDAPI_PROXY_SECRET", "expected")
    response = client.get(
        "/v1/analyze",
        params={"text": "This is a short text."},
        headers={"X-RapidAPI-Proxy-Secret": "expected"},
    )
    assert response.status_code == 200


def test_rapidapi_secret_missing(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAPIDAPI_PROXY_SECRET", "expected")
    response = client.get("/v1/analyze", params={"text": "This is a short text."})
    assert response.status_code == 403


def test_rapidapi_secret_incorrect(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAPIDAPI_PROXY_SECRET", "expected")
    response = client.get(
        "/v1/analyze",
        params={"text": "This is a short text."},
        headers={"X-RapidAPI-Proxy-Secret": "wrong"},
    )
    assert response.status_code == 403
