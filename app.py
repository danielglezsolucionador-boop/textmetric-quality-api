from __future__ import annotations

import hmac
import math
import os
import re
import time
import unicodedata
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated, Any
from urllib.parse import urlsplit

from fastapi import FastAPI, Header, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse


SERVICE_NAME = "TextMetric Quality API"
ENGINE_NAME = "textmetric-quality"
VERSION = "1.0.0"
MAX_TEXT_CHARS = 10_000
MAX_FREQUENT_WORDS = 20
MAX_REPEATED_NGRAMS = 10
READING_WORDS_PER_MINUTE = 200
SPEAKING_WORDS_PER_MINUTE = 130

LONG_SENTENCE_WORDS = 30
VERY_SHORT_SENTENCE_WORDS = 3
LONG_PARAGRAPH_WORDS = 120
LONG_LINE_CHARS = 160
UPPERCASE_WORD_RATIO_HIGH = 0.18
UPPERCASE_CHAR_RATIO_HIGH = 0.30
PUNCTUATION_LOW_RATIO = 0.015
PUNCTUATION_HIGH_RATIO = 0.18
REPETITION_DENSITY_HIGH = 0.18
LEXICAL_DIVERSITY_LOW = 0.42
NUMBER_DENSITY_HIGH = 0.18
URL_DENSITY_HIGH = 0.08
LONG_WORD_DENSITY_HIGH = 0.18
EXCESSIVE_MARK_SEQUENCE = 3

URL_RE = re.compile(r"\bhttps?://[^\s<>\"]+|\bwww\.[^\s<>\"]+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
WORD_RE = re.compile(r"[^\W\d_]+(?:['’\-][^\W\d_]+)*|\d+(?:[.,]\d+)?", re.UNICODE)
LETTER_WORD_RE = re.compile(r"^[^\W\d_]+(?:['’\-][^\W\d_]+)*$", re.UNICODE)
EXCESSIVE_PUNCT_RE = re.compile(r"([!?¿¡.])\1{2,}")

ABBREVIATIONS = {
    "mr",
    "mrs",
    "ms",
    "dr",
    "prof",
    "sr",
    "jr",
    "st",
    "vs",
    "etc",
    "e.g",
    "i.e",
    "p.ej",
    "ej",
    "sr",
    "sra",
    "srta",
    "dra",
    "ing",
    "lic",
    "av",
    "no",
}

ENGLISH_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "but",
    "by",
    "for",
    "from",
    "has",
    "have",
    "he",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "this",
    "to",
    "was",
    "we",
    "were",
    "will",
    "with",
    "you",
    "your",
}
SPANISH_STOPWORDS = {
    "a",
    "al",
    "como",
    "con",
    "de",
    "del",
    "el",
    "en",
    "es",
    "esta",
    "este",
    "la",
    "las",
    "lo",
    "los",
    "mas",
    "más",
    "para",
    "por",
    "que",
    "se",
    "si",
    "sin",
    "su",
    "sus",
    "un",
    "una",
    "y",
}


class TextValidationError(ValueError):
    def __init__(self, message: str, status_code: int = status.HTTP_400_BAD_REQUEST) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class TextArtifacts:
    normalized_text: str
    analysis_text: str
    lines: list[str]
    non_empty_lines: list[str]
    paragraphs: list[str]
    sentences: list[str]
    words: list[str]
    lexical_words: list[str]
    urls: list[str]
    emails: list[str]


app = FastAPI(
    title=SERVICE_NAME,
    version=VERSION,
    description=(
        "Deterministic local text quality metrics API. Text is submitted through GET, "
        "which can expose it in URLs, logs, and browser history. Do not submit confidential text."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_tags=[
        {"name": "service", "description": "Public service metadata."},
        {"name": "analysis", "description": "Commercial deterministic text quality analysis endpoint."},
    ],
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET"],
    allow_headers=["*"],
)


@app.get("/", tags=["service"], summary="Service metadata")
async def root() -> dict[str, str]:
    return {
        "service": SERVICE_NAME,
        "status": "ok",
        "version": VERSION,
        "documentation": "/docs",
        "commercial_endpoint": "/v1/analyze?text=Your%20text",
    }


@app.get("/health", tags=["service"], summary="Health check")
async def health() -> dict[str, str]:
    return {"status": "ok", "version": VERSION}


@app.get(
    "/v1/analyze",
    tags=["analysis"],
    summary="Analyze deterministic text quality metrics",
    description=(
        "Analyzes text locally with deterministic heuristics. Privacy warning: because this is a GET endpoint, "
        "the submitted text can appear in URLs, logs, browser history, and intermediary systems. Do not submit "
        "confidential or regulated content. The API does not store the text and does not return the full text."
    ),
)
async def analyze_endpoint(
    text: Annotated[
        str,
        Query(
            description=(
                "Text to analyze, 1 to 10,000 characters. Do not send confidential content because GET query "
                "strings may be logged or stored by clients and intermediaries."
            ),
        ),
    ],
    x_rapidapi_proxy_secret: Annotated[
        str | None,
        Header(alias="X-RapidAPI-Proxy-Secret"),
    ] = None,
) -> JSONResponse:
    validate_rapidapi_proxy_secret(x_rapidapi_proxy_secret)
    try:
        report = build_analysis_report(text)
    except TextValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    return JSONResponse(status_code=status.HTTP_200_OK, content=report)


def validate_rapidapi_proxy_secret(received_secret: str | None) -> None:
    configured_secret = os.getenv("RAPIDAPI_PROXY_SECRET")
    if not configured_secret:
        return
    if received_secret is None:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="RapidAPI proxy secret is required.")
    if not hmac.compare_digest(received_secret, configured_secret):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid RapidAPI proxy secret.")


def build_analysis_report(raw_text: str) -> dict[str, Any]:
    started = time.perf_counter()
    analyzed_at = datetime.now(UTC)
    validate_text(raw_text)
    artifacts = prepare_text(raw_text)
    findings: list[dict[str, Any]] = []

    document = build_document_metrics(raw_text, artifacts)
    vocabulary = analyze_vocabulary(artifacts, document)
    language = estimate_language(artifacts.lexical_words)
    readability = analyze_readability(artifacts, language, document, findings)
    structure = analyze_structure(artifacts, document, findings)
    patterns = analyze_patterns(artifacts, document, findings)
    add_language_findings(language, findings)
    recommendations = build_recommendations(document, vocabulary, readability, structure, patterns)
    summary = build_summary(document, vocabulary, readability, structure, patterns, findings)
    elapsed_ms = round((time.perf_counter() - started) * 1000)

    return {
        "analysis": {
            "id": str(uuid.uuid4()),
            "engine": ENGINE_NAME,
            "engine_version": VERSION,
            "analyzed_at": analyzed_at.isoformat(),
            "total_analysis_time_ms": elapsed_ms,
            "processing_type": "deterministic_local_analysis",
        },
        "summary": {
            **summary,
            "total_findings": len(findings),
        },
        "document": document,
        "language_estimate": language,
        "readability": readability,
        "vocabulary": vocabulary,
        "structure": structure,
        "patterns": patterns,
        "timing_estimates": build_timing_estimates(document["word_count"]),
        "findings": findings,
        "recommendations": recommendations,
        "limits": build_limits(),
        "privacy_notice": (
            "Text is submitted through a GET query string and may appear in URLs, browser history, access logs, "
            "or intermediary systems. Do not send confidential text. This API does not store the text, does not "
            "send it to external services, and does not return the full text."
        ),
        "disclaimer": (
            "All metrics are deterministic heuristics, not an objective universal judgment of quality. "
            "Language detection, sentence segmentation, syllable counts, readability formulas, and scores are approximate."
        ),
    }


def validate_text(text: str) -> None:
    if len(text) == 0:
        raise TextValidationError("Text must contain at least one character.")
    if len(text) > MAX_TEXT_CHARS:
        raise TextValidationError("Text exceeds the 10,000 character limit.", status.HTTP_413_CONTENT_TOO_LARGE)
    for char in text:
        if char in {"\t", "\n", "\r"}:
            continue
        if unicodedata.category(char) == "Cc":
            raise TextValidationError("Text contains a blocked control character.")


def prepare_text(raw_text: str) -> TextArtifacts:
    normalized = unicodedata.normalize("NFC", raw_text).replace("\r\n", "\n").replace("\r", "\n")
    urls = URL_RE.findall(normalized)
    emails = EMAIL_RE.findall(normalized)
    analysis_text = EMAIL_RE.sub(" EMAILTOKEN ", URL_RE.sub(" URLTOKEN ", normalized))
    analysis_text = re.sub(r"[ \t]+", " ", analysis_text)
    lines = normalized.split("\n")
    non_empty_lines = [line for line in lines if line.strip()]
    paragraphs = [collapse_spaces(part) for part in re.split(r"\n\s*\n+", normalized) if part.strip()]
    sentences = detect_sentences(analysis_text)
    words = [match.group(0) for match in WORD_RE.finditer(analysis_text)]
    lexical_words = [normalize_word(word) for word in words if is_lexical_word(word)]
    return TextArtifacts(normalized, analysis_text, lines, non_empty_lines, paragraphs, sentences, words, lexical_words, urls, emails)


def build_document_metrics(raw_text: str, artifacts: TextArtifacts) -> dict[str, Any]:
    char_count = len(raw_text)
    whitespace_count = sum(1 for char in raw_text if char.isspace())
    sentence_word_counts = [len([word for word in WORD_RE.findall(sentence) if is_lexical_word(word)]) for sentence in artifacts.sentences]
    paragraph_word_counts = [len([word for word in WORD_RE.findall(paragraph) if is_lexical_word(word)]) for paragraph in artifacts.paragraphs]
    punctuation_count = sum(1 for char in raw_text if unicodedata.category(char).startswith("P"))
    digit_count = sum(1 for char in raw_text if char.isdigit())
    uppercase_count = sum(1 for char in raw_text if char.isupper())
    lowercase_count = sum(1 for char in raw_text if char.islower())
    word_lengths = [len(word) for word in artifacts.lexical_words]
    unique_words = set(artifacts.lexical_words)
    word_count = len(artifacts.lexical_words)
    return {
        "character_count": char_count,
        "character_count_without_spaces": char_count - whitespace_count,
        "whitespace_count": whitespace_count,
        "line_count": len(artifacts.lines),
        "non_empty_line_count": len(artifacts.non_empty_lines),
        "paragraph_count": len(artifacts.paragraphs) if artifacts.paragraphs else 1,
        "sentence_count": len(artifacts.sentences),
        "word_count": word_count,
        "unique_word_count": len(unique_words),
        "lexical_diversity": safe_round(len(unique_words) / word_count) if word_count else 0.0,
        "average_word_length": safe_round(sum(word_lengths) / word_count) if word_count else 0.0,
        "average_sentence_length": safe_round(word_count / len(artifacts.sentences)) if artifacts.sentences else 0.0,
        "average_paragraph_length": safe_round(word_count / max(1, len(artifacts.paragraphs))),
        "longest_word_length": max(word_lengths, default=0),
        "longest_sentence_word_count": max(sentence_word_counts, default=0),
        "shortest_sentence_word_count": min(sentence_word_counts, default=0),
        "punctuation_count": punctuation_count,
        "digit_count": digit_count,
        "uppercase_count": uppercase_count,
        "lowercase_count": lowercase_count,
        "emoji_count": count_emoji(raw_text),
        "url_count": len(artifacts.urls),
        "email_count": len(artifacts.emails),
    }


def analyze_vocabulary(artifacts: TextArtifacts, document: dict[str, Any]) -> dict[str, Any]:
    words = artifacts.lexical_words
    content_words = [word for word in words if word not in ENGLISH_STOPWORDS and word not in SPANISH_STOPWORDS]
    counts = Counter(content_words)
    repeated = [{"word": word, "count": count} for word, count in counts.most_common() if count > 1]
    word_count = document["word_count"]
    long_words = [word for word in words if len(word) >= 12]
    very_short_words = [word for word in words if len(word) <= 2]
    bigrams = build_repeated_ngrams(words, 2, MAX_REPEATED_NGRAMS)
    trigrams = build_repeated_ngrams(words, 3, MAX_REPEATED_NGRAMS)
    return {
        "frequent_words": [{"word": word, "count": count} for word, count in counts.most_common(MAX_FREQUENT_WORDS)],
        "unique_words": document["unique_word_count"],
        "repeated_words": repeated[:MAX_FREQUENT_WORDS],
        "lexical_diversity": document["lexical_diversity"],
        "hapax_legomena_count": sum(1 for count in Counter(words).values() if count == 1),
        "long_words_count": len(long_words),
        "very_short_words_count": len(very_short_words),
        "long_word_density": safe_round(len(long_words) / word_count) if word_count else 0.0,
        "repetition_density": safe_round(sum(count - 1 for count in counts.values() if count > 1) / word_count) if word_count else 0.0,
        "repeated_bigrams": bigrams,
        "repeated_trigrams": trigrams,
        "stopword_note": "Small internal English and Spanish stopword lists are used; they are not exhaustive corpora.",
    }


def estimate_language(words: list[str]) -> dict[str, Any]:
    if not words:
        return {
            "estimated_language": "Unknown",
            "confidence": "low",
            "spanish_signal_count": 0,
            "english_signal_count": 0,
            "explanation": "No lexical words were available for language estimation.",
            "heuristic": True,
        }
    spanish_stop = sum(1 for word in words if word in SPANISH_STOPWORDS)
    english_stop = sum(1 for word in words if word in ENGLISH_STOPWORDS)
    spanish_chars = sum(1 for word in words for char in word if char in "áéíóúüñ¿¡")
    english_markers = sum(1 for word in words if word in {"the", "and", "with", "this", "that", "you", "your"})
    spanish_markers = sum(1 for word in words if word in {"que", "para", "con", "los", "las", "una", "esta", "este"})
    spanish = spanish_stop + spanish_chars + spanish_markers
    english = english_stop + english_markers
    total = max(1, len(words))
    if spanish < 2 and english < 2:
        language = "Unknown"
        confidence = "low"
    elif abs(spanish - english) <= max(2, math.ceil(total * 0.04)) and spanish >= 2 and english >= 2:
        language = "Mixed"
        confidence = "medium" if spanish + english >= 6 else "low"
    elif spanish > english:
        language = "Spanish"
        confidence = "high" if spanish >= max(5, english * 2) else "medium"
    else:
        language = "English"
        confidence = "high" if english >= max(5, spanish * 2) else "medium"
    return {
        "estimated_language": language,
        "confidence": confidence,
        "spanish_signal_count": spanish,
        "english_signal_count": english,
        "explanation": "Heuristic estimate based on small stopword lists and basic orthographic signals.",
        "heuristic": True,
    }


def analyze_readability(
    artifacts: TextArtifacts,
    language: dict[str, Any],
    document: dict[str, Any],
    findings: list[dict[str, Any]],
) -> dict[str, Any]:
    word_count = document["word_count"]
    sentence_count = document["sentence_count"]
    estimated_language = language["estimated_language"]
    sample_too_short = sentence_count < 3 or word_count < 50
    syllables = count_syllables_for_text(artifacts.lexical_words, estimated_language)
    base = {
        "syllable_count_estimated": syllables,
        "readability_score": None,
        "readability_label": None,
        "grade_level_estimated": None,
        "formula_used": None,
        "confidence": "low" if sample_too_short else language["confidence"],
        "limitations": [
            "Sentence segmentation and syllable counts are heuristic.",
            "Readability formulas are approximations and may not fit all genres or audiences.",
        ],
        "sample_too_short": sample_too_short,
        "readability_formula_status": "sample_too_short" if sample_too_short else "not_applied",
    }
    if sample_too_short:
        add_finding(
            findings,
            "info",
            "SAMPLE_TOO_SHORT_FOR_READABILITY",
            "Sample is too short for stable readability formulas",
            "The text has fewer than 3 sentences or fewer than 50 words.",
            "Use a longer sample when readability formulas are important.",
            {"word_count": word_count, "sentence_count": sentence_count},
        )
        return base
    if estimated_language == "English":
        words_per_sentence = word_count / sentence_count
        syllables_per_word = syllables / max(1, word_count)
        flesch = 206.835 - (1.015 * words_per_sentence) - (84.6 * syllables_per_word)
        grade = (0.39 * words_per_sentence) + (11.8 * syllables_per_word) - 15.59
        base.update(
            {
                "readability_score": safe_round(flesch),
                "readability_label": english_readability_label(flesch),
                "grade_level_estimated": safe_round(grade),
                "formula_used": "Flesch Reading Ease and Flesch-Kincaid Grade Level",
                "readability_formula_status": "applied",
            }
        )
        return base
    if estimated_language == "Spanish":
        words_per_sentence = word_count / sentence_count
        syllables_per_100_words = syllables * 100 / max(1, word_count)
        sentences_per_100_words = sentence_count * 100 / max(1, word_count)
        fernandez_huerta = 206.84 - (0.60 * syllables_per_100_words) - (1.02 * words_per_sentence)
        szigriszt = 206.835 - (62.3 * syllables / max(1, word_count)) - (word_count / sentence_count)
        base.update(
            {
                "readability_score": safe_round(fernandez_huerta),
                "readability_label": spanish_readability_label(fernandez_huerta),
                "grade_level_estimated": None,
                "formula_used": "Fernandez-Huerta; Szigriszt-Pazos provided as auxiliary",
                "readability_formula_status": "applied",
                "auxiliary_scores": {
                    "szigriszt_pazos": safe_round(szigriszt),
                    "sentences_per_100_words": safe_round(sentences_per_100_words),
                },
            }
        )
        return base
    base["readability_formula_status"] = "not_applied_language_uncertain"
    base["limitations"].append("Language estimate is Mixed or Unknown, so language-specific formulas were not applied.")
    return base


def analyze_structure(
    artifacts: TextArtifacts,
    document: dict[str, Any],
    findings: list[dict[str, Any]],
) -> dict[str, Any]:
    sentence_word_counts = [len([word for word in WORD_RE.findall(sentence) if is_lexical_word(word)]) for sentence in artifacts.sentences]
    paragraph_sentence_counts = [len(detect_sentences(paragraph)) for paragraph in artifacts.paragraphs]
    paragraph_word_counts = [len([word for word in WORD_RE.findall(paragraph) if is_lexical_word(word)]) for paragraph in artifacts.paragraphs]
    long_sentences = sum(1 for count in sentence_word_counts if count > LONG_SENTENCE_WORDS)
    repeated_short_sentences = count_repeated_short_sentence_lengths(sentence_word_counts)
    long_paragraphs = sum(1 for count in paragraph_word_counts if count > LONG_PARAGRAPH_WORDS)
    one_sentence_paragraphs = sum(1 for count in paragraph_sentence_counts if count == 1)
    uppercase_word_count = sum(1 for word in WORD_RE.findall(artifacts.analysis_text) if is_uppercase_word(word))
    long_lines = sum(1 for line in artifacts.lines if len(line) > LONG_LINE_CHARS)
    empty_blocks = sum(1 for block in re.findall(r"\n\s*\n\s*\n+", artifacts.normalized_text))
    word_count = document["word_count"]
    uppercase_word_ratio = safe_round(uppercase_word_count / word_count) if word_count else 0.0
    punctuation_ratio = safe_round(document["punctuation_count"] / max(1, document["character_count"]))
    digit_ratio = safe_round(document["digit_count"] / max(1, document["character_count_without_spaces"]))
    url_density = safe_round(document["url_count"] / max(1, word_count))
    email_density = safe_round(document["email_count"] / max(1, word_count))
    exclamations = artifacts.normalized_text.count("!") + artifacts.normalized_text.count("¡")
    questions = artifacts.normalized_text.count("?") + artifacts.normalized_text.count("¿")
    ellipses = artifacts.normalized_text.count("...")
    structure = {
        "long_sentence_count": long_sentences,
        "repeated_very_short_sentence_patterns": repeated_short_sentences,
        "long_paragraph_count": long_paragraphs,
        "one_sentence_paragraph_count": one_sentence_paragraphs,
        "uppercase_word_count": uppercase_word_count,
        "uppercase_word_ratio": uppercase_word_ratio,
        "punctuation_ratio": punctuation_ratio,
        "number_density": digit_ratio,
        "url_density": url_density,
        "email_density": email_density,
        "long_line_count": long_lines,
        "empty_block_count": empty_blocks,
        "exclamation_mark_count": exclamations,
        "question_mark_count": questions,
        "ellipsis_count": ellipses,
        "thresholds": {
            "long_sentence_words": LONG_SENTENCE_WORDS,
            "long_paragraph_words": LONG_PARAGRAPH_WORDS,
            "long_line_characters": LONG_LINE_CHARS,
        },
    }
    add_structure_findings(structure, document, findings)
    return structure


def analyze_patterns(
    artifacts: TextArtifacts,
    document: dict[str, Any],
    findings: list[dict[str, Any]],
) -> dict[str, Any]:
    words = artifacts.lexical_words
    counts = Counter(words)
    repeated_words = [{"word": word, "count": count} for word, count in counts.most_common(20) if count > 1]
    consecutive = []
    for previous, current in zip(words, words[1:]):
        if previous == current and previous not in {item["word"] for item in consecutive}:
            consecutive.append({"word": previous, "count": 2})
    excessive_sequences = [
        {"sequence": match.group(0)[:12], "length": len(match.group(0))}
        for match in EXCESSIVE_PUNCT_RE.finditer(artifacts.normalized_text)
    ][:10]
    uppercase_words = [word for word in WORD_RE.findall(artifacts.normalized_text) if is_uppercase_word(word)][:20]
    patterns = {
        "repeated_words": repeated_words[:20],
        "repeated_bigrams": build_repeated_ngrams(words, 2, MAX_REPEATED_NGRAMS),
        "repeated_trigrams": build_repeated_ngrams(words, 3, MAX_REPEATED_NGRAMS),
        "consecutive_duplicate_words": consecutive[:10],
        "excessive_punctuation_sequences": excessive_sequences,
        "uppercase_words": uppercase_words,
        "number_density": safe_round(document["digit_count"] / max(1, document["character_count_without_spaces"])),
        "url_density": safe_round(document["url_count"] / max(1, document["word_count"])),
        "email_density": safe_round(document["email_count"] / max(1, document["word_count"])),
        "redacted_urls": [redact_url(url) for url in artifacts.urls[:10]],
        "redacted_emails": [redact_email(email) for email in artifacts.emails[:10]],
    }
    add_pattern_findings(patterns, document, findings)
    return patterns


def build_timing_estimates(word_count: int) -> dict[str, Any]:
    reading_seconds = math.ceil((word_count / READING_WORDS_PER_MINUTE) * 60) if word_count else 0
    speaking_seconds = math.ceil((word_count / SPEAKING_WORDS_PER_MINUTE) * 60) if word_count else 0
    return {
        "reading_time": {
            "seconds": reading_seconds,
            "minutes": safe_round(reading_seconds / 60),
            "words_per_minute": READING_WORDS_PER_MINUTE,
        },
        "speaking_time": {
            "seconds": speaking_seconds,
            "minutes": safe_round(speaking_seconds / 60),
            "words_per_minute": SPEAKING_WORDS_PER_MINUTE,
        },
        "estimate_note": "Times are approximate and depend on reader, speaker, topic, and context.",
    }


def build_summary(
    document: dict[str, Any],
    vocabulary: dict[str, Any],
    readability: dict[str, Any],
    structure: dict[str, Any],
    patterns: dict[str, Any],
    findings: list[dict[str, Any]],
) -> dict[str, Any]:
    clarity_penalty = 0
    clarity_penalty += min(24, structure["long_sentence_count"] * 8)
    clarity_penalty += 12 if structure["punctuation_ratio"] < PUNCTUATION_LOW_RATIO and document["sentence_count"] <= 1 and document["word_count"] > 25 else 0
    clarity_penalty += 10 if structure["uppercase_word_ratio"] > UPPERCASE_WORD_RATIO_HIGH else 0
    clarity_penalty += min(15, len(patterns["excessive_punctuation_sequences"]) * 5)
    clarity_score = clamp_score(100 - clarity_penalty)

    readability_score_normalized = None
    if readability["readability_score"] is not None:
        readability_score_normalized = clamp_score(readability["readability_score"])

    structure_penalty = min(28, structure["long_paragraph_count"] * 7 + structure["long_line_count"] * 4)
    structure_penalty += min(16, structure["one_sentence_paragraph_count"] * 2)
    structure_score = clamp_score(100 - structure_penalty)

    vocabulary_penalty = 0
    if vocabulary["lexical_diversity"] < LEXICAL_DIVERSITY_LOW and document["word_count"] >= 30:
        vocabulary_penalty += 20
    if vocabulary["repetition_density"] > REPETITION_DENSITY_HIGH:
        vocabulary_penalty += 18
    if vocabulary["long_word_density"] > LONG_WORD_DENSITY_HIGH:
        vocabulary_penalty += 8
    vocabulary_score = clamp_score(100 - vocabulary_penalty)

    components = [clarity_score, structure_score, vocabulary_score]
    if readability_score_normalized is not None:
        components.append(readability_score_normalized)
    overall = clamp_score(round(sum(components) / len(components)))
    return {
        "clarity_score": clarity_score,
        "readability_score_normalized": readability_score_normalized,
        "structure_score": structure_score,
        "vocabulary_score": vocabulary_score,
        "overall_score": overall,
        "grade": grade_from_score(overall),
        "quality_level": quality_level_from_score(overall),
        "score_note": "Scores are deterministic heuristics and should not be treated as universal objective quality judgments.",
    }


def build_recommendations(
    document: dict[str, Any],
    vocabulary: dict[str, Any],
    readability: dict[str, Any],
    structure: dict[str, Any],
    patterns: dict[str, Any],
) -> list[dict[str, Any]]:
    recommendations: list[dict[str, Any]] = []
    if document["word_count"] < 50:
        recommendations.append(recommendation("TEXT_TOO_SHORT", "medium", "Use a larger sample", "Short samples make readability and style metrics less stable.", "word_count", document["word_count"], 50))
    if structure["long_sentence_count"]:
        recommendations.append(recommendation("SPLIT_LONG_SENTENCES", "high", "Split long sentences", "Long sentences can reduce clarity and reader stamina.", "long_sentence_count", structure["long_sentence_count"], 0))
    if structure["long_paragraph_count"]:
        recommendations.append(recommendation("REDUCE_LONG_PARAGRAPHS", "medium", "Break up long paragraphs", "Long paragraphs are harder to scan.", "long_paragraph_count", structure["long_paragraph_count"], 0))
    if vocabulary["repetition_density"] > REPETITION_DENSITY_HIGH:
        recommendations.append(recommendation("REDUCE_REPETITION", "high", "Reduce repeated wording", "Repeated words or phrases can make the text feel less precise.", "repetition_density", vocabulary["repetition_density"], REPETITION_DENSITY_HIGH))
    if vocabulary["lexical_diversity"] < LEXICAL_DIVERSITY_LOW and document["word_count"] >= 30:
        recommendations.append(recommendation("INCREASE_LEXICAL_VARIETY", "medium", "Increase lexical variety", "Low diversity may indicate repetitive wording.", "lexical_diversity", vocabulary["lexical_diversity"], LEXICAL_DIVERSITY_LOW))
    if structure["uppercase_word_ratio"] > UPPERCASE_WORD_RATIO_HIGH:
        recommendations.append(recommendation("REDUCE_UPPERCASE", "medium", "Reduce uppercase emphasis", "Frequent uppercase words can feel loud or harder to read.", "uppercase_word_ratio", structure["uppercase_word_ratio"], UPPERCASE_WORD_RATIO_HIGH))
    if structure["punctuation_ratio"] < PUNCTUATION_LOW_RATIO and document["word_count"] > 25:
        recommendations.append(recommendation("IMPROVE_PUNCTUATION", "medium", "Add punctuation where needed", "Very low punctuation can make sentence boundaries unclear.", "punctuation_ratio", structure["punctuation_ratio"], PUNCTUATION_LOW_RATIO))
    if patterns["url_density"] > URL_DENSITY_HIGH:
        recommendations.append(recommendation("REDUCE_URLS", "low", "Reduce unnecessary URLs", "Many URLs can distract from the main text.", "url_density", patterns["url_density"], URL_DENSITY_HIGH))
    if readability["sample_too_short"]:
        recommendations.append(recommendation("READABILITY_SAMPLE", "low", "Use a longer text for readability", "Formula-based readability is unstable on short samples.", "word_count", document["word_count"], 50))
    return recommendations


def add_structure_findings(structure: dict[str, Any], document: dict[str, Any], findings: list[dict[str, Any]]) -> None:
    if document["word_count"] < 50:
        add_finding(findings, "info", "TEXT_TOO_SHORT", "Text is short", "Short text limits the stability of several metrics.", "Use a longer sample for more stable metrics.", {"word_count": document["word_count"]})
    if structure["long_sentence_count"]:
        add_finding(findings, "medium", "SENTENCE_TOO_LONG", "Long sentences detected", "One or more sentences exceed the long-sentence threshold.", "Split long sentences into smaller units.", {"count": structure["long_sentence_count"], "threshold_words": LONG_SENTENCE_WORDS})
    if structure["long_paragraph_count"]:
        add_finding(findings, "low", "PARAGRAPH_TOO_LONG", "Long paragraphs detected", "One or more paragraphs exceed the long-paragraph threshold.", "Break long paragraphs into smaller paragraphs.", {"count": structure["long_paragraph_count"], "threshold_words": LONG_PARAGRAPH_WORDS})
    if structure["uppercase_word_ratio"] > UPPERCASE_WORD_RATIO_HIGH:
        add_finding(findings, "low", "UPPERCASE_EXCESSIVE", "Uppercase usage is high", "A high share of words are uppercase.", "Use uppercase emphasis sparingly.", {"uppercase_word_ratio": structure["uppercase_word_ratio"]})
    if structure["punctuation_ratio"] > PUNCTUATION_HIGH_RATIO:
        add_finding(findings, "low", "PUNCTUATION_EXCESSIVE", "Punctuation density is high", "The text contains a high punctuation-to-character ratio.", "Reduce repeated or unnecessary punctuation.", {"punctuation_ratio": structure["punctuation_ratio"]})
    if structure["punctuation_ratio"] < PUNCTUATION_LOW_RATIO and document["word_count"] > 25:
        add_finding(findings, "low", "PUNCTUATION_INSUFFICIENT", "Punctuation density is low", "The text has little punctuation relative to its length.", "Add punctuation to clarify sentence boundaries.", {"punctuation_ratio": structure["punctuation_ratio"]})
    if structure["number_density"] > NUMBER_DENSITY_HIGH:
        add_finding(findings, "info", "NUMBER_DENSITY_HIGH", "Number density is high", "A high share of non-space characters are digits.", "Check whether numeric-heavy text needs formatting or explanation.", {"number_density": structure["number_density"]})
    if structure["url_density"] > URL_DENSITY_HIGH:
        add_finding(findings, "low", "URL_DENSITY_HIGH", "URL density is high", "The text contains many URLs relative to word count.", "Keep only URLs that add value to the reader.", {"url_density": structure["url_density"]})
    if document["email_count"]:
        add_finding(findings, "info", "EMAIL_DETECTED", "Email address pattern detected", "The text contains email-like patterns. Returned samples are redacted.", "Avoid sending personal or confidential contact data through GET URLs.", {"email_count": document["email_count"]})


def add_pattern_findings(patterns: dict[str, Any], document: dict[str, Any], findings: list[dict[str, Any]]) -> None:
    if patterns["consecutive_duplicate_words"]:
        add_finding(findings, "low", "CONSECUTIVE_DUPLICATE_WORD", "Consecutive duplicate words detected", "One or more words appear twice in a row.", "Review duplicate wording.", {"count": len(patterns["consecutive_duplicate_words"])})
    repeated_total = sum(max(0, item["count"] - 1) for item in patterns["repeated_words"])
    if document["word_count"] and repeated_total / document["word_count"] > REPETITION_DENSITY_HIGH:
        add_finding(findings, "medium", "REPETITION_HIGH", "Repetition density is high", "Repeated words or phrases make up a high share of the text.", "Vary wording or remove repeated phrasing where appropriate.", {"repeated_extra_words": repeated_total})
    if document["lexical_diversity"] < LEXICAL_DIVERSITY_LOW and document["word_count"] >= 30:
        add_finding(findings, "low", "LEXICAL_DIVERSITY_LOW", "Lexical diversity is low", "The text uses a relatively small set of unique words.", "Increase vocabulary variety if the repetition is not intentional.", {"lexical_diversity": document["lexical_diversity"]})
    if patterns["number_density"] > NUMBER_DENSITY_HIGH:
        add_finding(findings, "info", "NUMBER_DENSITY_HIGH", "Number density is high", "The text contains a high ratio of digits.", "Review numeric formatting for readability.", {"number_density": patterns["number_density"]})
    if patterns["excessive_punctuation_sequences"]:
        add_finding(findings, "low", "PUNCTUATION_EXCESSIVE", "Repeated punctuation sequences detected", "The text contains repeated punctuation marks.", "Use repeated punctuation sparingly.", {"sequence_count": len(patterns["excessive_punctuation_sequences"])})


def add_language_findings(language: dict[str, Any], findings: list[dict[str, Any]]) -> None:
    if language["estimated_language"] == "Mixed":
        add_finding(findings, "info", "MIXED_LANGUAGE", "Mixed language signals detected", "English and Spanish heuristic signals are both present.", "Review whether mixed-language content is intentional.", {"confidence": language["confidence"]})
    if language["estimated_language"] == "Unknown":
        add_finding(findings, "info", "LANGUAGE_UNCERTAIN", "Language estimate is uncertain", "The text does not contain enough English or Spanish heuristic signals.", "Use longer natural-language text for better language estimation.", {"confidence": language["confidence"]})


def add_finding(findings: list[dict[str, Any]], severity: str, code: str, title: str, description: str, recommendation_text: str, evidence: dict[str, Any]) -> None:
    findings.append(
        {
            "severity": severity,
            "code": code,
            "title": title,
            "description": description,
            "recommendation": recommendation_text,
            "evidence": evidence,
        }
    )


def recommendation(code: str, priority: str, title: str, explanation: str, metric: str, current_value: Any, suggested_threshold: Any) -> dict[str, Any]:
    return {
        "code": code,
        "priority": priority,
        "title": title,
        "explanation": explanation,
        "metric": metric,
        "current_value": current_value,
        "suggested_threshold": suggested_threshold,
    }


def detect_sentences(text: str) -> list[str]:
    collapsed = collapse_spaces(text)
    if not collapsed:
        return []
    sentences: list[str] = []
    start = 0
    i = 0
    while i < len(collapsed):
        char = collapsed[i]
        if char in ".!?…":
            if char == "." and is_abbreviation_or_decimal(collapsed, i):
                i += 1
                continue
            end = i + 1
            while end < len(collapsed) and collapsed[end] in ".!?…":
                end += 1
            if end == len(collapsed) or collapsed[end].isspace() or collapsed[end] in "\"')]}":
                sentence = collapsed[start:end].strip()
                if sentence:
                    sentences.append(sentence)
                while end < len(collapsed) and (collapsed[end].isspace() or collapsed[end] in "\"')]}"):
                    end += 1
                start = end
                i = end
                continue
        i += 1
    tail = collapsed[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences or [collapsed]


def is_abbreviation_or_decimal(text: str, dot_index: int) -> bool:
    if 0 < dot_index < len(text) - 1 and text[dot_index - 1].isdigit() and text[dot_index + 1].isdigit():
        return True
    prefix = text[:dot_index].split()[-1].lower().strip("()[]{}\"'")
    return prefix in ABBREVIATIONS or len(prefix) == 1


def build_repeated_ngrams(words: list[str], size: int, limit: int) -> list[dict[str, Any]]:
    if len(words) < size:
        return []
    ngrams = [" ".join(words[index : index + size]) for index in range(len(words) - size + 1)]
    return [{"ngram": ngram, "count": count} for ngram, count in Counter(ngrams).most_common(limit) if count > 1]


def count_repeated_short_sentence_lengths(counts: list[int]) -> int:
    repeated = 0
    streak = 0
    previous_short = False
    for count in counts:
        current_short = 0 < count <= VERY_SHORT_SENTENCE_WORDS
        if current_short and previous_short:
            streak += 1
        elif current_short:
            streak = 1
        else:
            streak = 0
        if streak >= 3:
            repeated += 1
        previous_short = current_short
    return repeated


def normalize_word(word: str) -> str:
    return word.casefold().strip("'’-.")


def is_lexical_word(word: str) -> bool:
    normalized = normalize_word(word)
    if not normalized:
        return False
    if normalized in {"urltoken", "emailtoken"}:
        return False
    return bool(LETTER_WORD_RE.match(normalized))


def is_uppercase_word(word: str) -> bool:
    letters = [char for char in word if char.isalpha()]
    return len(letters) >= 2 and all(char.isupper() for char in letters)


def collapse_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def count_emoji(text: str) -> int:
    count = 0
    for char in text:
        codepoint = ord(char)
        if (
            0x1F300 <= codepoint <= 0x1FAFF
            or 0x2600 <= codepoint <= 0x27BF
            or 0x2300 <= codepoint <= 0x23FF
        ):
            count += 1
    return count


def count_syllables_for_text(words: list[str], language: str) -> int:
    return sum(count_syllables(word, language) for word in words)


def count_syllables(word: str, language: str) -> int:
    clean = re.sub(r"[^A-Za-zÁÉÍÓÚÜÑáéíóúüñ]", "", word).lower()
    if not clean:
        return 0
    vowels = "aeiouáéíóúü"
    groups = 0
    in_vowel = False
    for char in clean:
        current = char in vowels or (language == "English" and char == "y")
        if current and not in_vowel:
            groups += 1
        in_vowel = current
    if language == "English" and clean.endswith("e") and groups > 1 and not clean.endswith(("le", "ye")):
        groups -= 1
    return max(1, groups)


def english_readability_label(score: float) -> str:
    if score >= 90:
        return "very easy"
    if score >= 80:
        return "easy"
    if score >= 70:
        return "fairly easy"
    if score >= 60:
        return "standard"
    if score >= 50:
        return "fairly difficult"
    if score >= 30:
        return "difficult"
    return "very difficult"


def spanish_readability_label(score: float) -> str:
    if score >= 90:
        return "muy facil"
    if score >= 70:
        return "facil"
    if score >= 50:
        return "normal"
    if score >= 30:
        return "dificil"
    return "muy dificil"


def redact_url(url: str) -> str:
    value = url if re.match(r"^https?://", url, re.IGNORECASE) else f"https://{url}"
    parsed = urlsplit(value)
    if not parsed.netloc:
        return "https://…"
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}/..."


def redact_email(email: str) -> str:
    local, _, domain = email.partition("@")
    first = local[:1] if local else "*"
    return f"{first}***@{domain.lower()}"


def clamp_score(value: float | int) -> int:
    return int(max(0, min(100, round(value))))


def grade_from_score(score: int) -> str:
    if score >= 95:
        return "A+"
    if score >= 85:
        return "A"
    if score >= 75:
        return "B"
    if score >= 60:
        return "C"
    if score >= 40:
        return "D"
    return "F"


def quality_level_from_score(score: int) -> str:
    if score >= 90:
        return "excellent"
    if score >= 75:
        return "good"
    if score >= 60:
        return "fair"
    if score >= 40:
        return "poor"
    return "critical"


def safe_round(value: float, digits: int = 3) -> float:
    return round(value, digits)


def build_limits() -> dict[str, Any]:
    return {
        "max_text_characters": MAX_TEXT_CHARS,
        "min_text_characters": 1,
        "max_frequent_words": MAX_FREQUENT_WORDS,
        "max_repeated_bigrams": MAX_REPEATED_NGRAMS,
        "max_repeated_trigrams": MAX_REPEATED_NGRAMS,
        "reading_words_per_minute": READING_WORDS_PER_MINUTE,
        "speaking_words_per_minute": SPEAKING_WORDS_PER_MINUTE,
        "external_services_used": False,
        "ai_models_used": False,
        "stores_text": False,
    }
