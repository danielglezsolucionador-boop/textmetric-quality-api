# TextMetric Quality API

TextMetric Quality API is a production-ready FastAPI service for deterministic local text quality analysis. It reports document length, words, sentences, paragraphs, vocabulary, repetition, readability, language estimate, timing estimates, structure patterns, findings, recommendations, and quality scores.

It does not use AI models, external services, databases, paid APIs, telemetry, or heavy NLP libraries.

## Privacy Warning for GET

The commercial endpoint receives text through a `GET` query string:

```text
GET /v1/analyze?text=Your%20text
```

Because of that, submitted text may appear in browser history, access logs, reverse proxy logs, analytics tooling, bookmarks, screenshots, or intermediary systems. Do not submit confidential, regulated, personal, secret, or sensitive text.

The API does not store the text, does not send it to external services, does not hash it, and does not return the full text in the JSON response.

## Endpoints

### `GET /`

Service metadata.

### `GET /health`

Health and version.

### `GET /v1/analyze`

Commercial endpoint.

Query parameter:

| Name | Required | Description |
| --- | --- | --- |
| `text` | Yes | Text to analyze, 1 to 10,000 characters. |

Example:

```bash
curl "http://127.0.0.1:8000/v1/analyze?text=This%20is%20a%20sample%20text."
```

## Metrics

The API returns deterministic metrics for:

- character count
- whitespace
- lines and non-empty lines
- paragraphs
- sentences
- words and unique words
- lexical diversity
- word and sentence averages
- punctuation
- digits
- uppercase and lowercase characters
- approximate emoji count
- URL and email counts

URLs and emails are redacted in returned samples. Query strings are not exposed.

## Vocabulary

TextMetric analyzes:

- frequent words
- repeated words
- lexical diversity
- hapax legomena
- long words
- very short words
- repetition density
- repeated bigrams
- repeated trigrams

It uses small internal English and Spanish stopword lists. They are intentionally lightweight and are not exhaustive corpora.

## Language Estimate

The language estimate is heuristic and supports:

- `Spanish`
- `English`
- `Mixed`
- `Unknown`

Signals include small stopword lists, common function words, and basic orthographic markers. The API returns confidence and an explanation. It does not claim exact language detection.

## Readability

For English, when the sample is large enough, the API computes:

- Flesch Reading Ease
- Flesch-Kincaid Grade Level

For Spanish, when the sample is large enough, the API computes:

- Fernandez-Huerta
- Szigriszt-Pazos auxiliary score

Syllable counts are heuristic. If the text has fewer than 3 sentences or fewer than 50 words, readability formulas are marked as sample-limited.

## Timing Estimates

Reading time uses 200 words per minute by default.

Speaking time uses 130 words per minute by default.

These are estimates, not exact predictions.

## Scores

The response includes:

- `clarity_score`
- `readability_score_normalized`
- `structure_score`
- `vocabulary_score`
- `overall_score`
- `grade`: `A+`, `A`, `B`, `C`, `D`, or `F`
- `quality_level`
- `total_findings`

Scores are deterministic heuristics and should not be treated as universal objective judgments.

## JSON Structure

```json
{
  "analysis": {},
  "summary": {},
  "document": {},
  "language_estimate": {},
  "readability": {},
  "vocabulary": {},
  "structure": {},
  "patterns": {},
  "timing_estimates": {},
  "findings": [],
  "recommendations": [],
  "limits": {},
  "privacy_notice": "",
  "disclaimer": ""
}
```

## Recommendations

Recommendations are deterministic rule outputs. They may suggest:

- splitting long sentences
- reducing long paragraphs
- avoiding repetition
- reducing uppercase emphasis
- improving punctuation
- reviewing readability
- reducing unnecessary URLs
- increasing lexical variety
- using a longer sample

## Limits

- Minimum text length: 1 character
- Maximum text length: 10,000 characters
- Maximum frequent words returned: 20
- Maximum repeated bigrams returned: 10
- Maximum repeated trigrams returned: 10
- No external network calls
- No persistence
- No AI models

## RapidAPI

Set:

```text
RAPIDAPI_PROXY_SECRET=your-secret
```

Send:

```http
X-RapidAPI-Proxy-Secret: your-secret
```

Behavior:

- No environment variable: local access is allowed
- Variable configured and header missing: `403`
- Header incorrect: `403`
- `/` and `/health` remain public

## HTTP Status Codes

- `200`: Analysis completed
- `400`: Invalid text or blocked control character
- `403`: RapidAPI proxy secret missing or invalid
- `413`: Text exceeds 10,000 characters
- `422`: Missing query parameter

Errors do not include the submitted text.

## Local Development

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --reload
```

Run tests:

```bash
python -m pytest -q
```

## Vercel

The project exposes `app = FastAPI(...)` in `app.py`, which is suitable for Python deployments on Vercel. Add `RAPIDAPI_PROXY_SECRET` as an environment variable for protected commercial usage. A `vercel.json` file is not required unless your routing setup needs custom behavior.

## Responsible Use

TextMetric is useful for deterministic quality signals, editorial triage, and lightweight text diagnostics. It is not a substitute for human editing, accessibility review, language expertise, legal review, or privacy controls.

Version: `1.0.0`
