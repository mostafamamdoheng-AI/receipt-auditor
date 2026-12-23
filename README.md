# AuditFlow — Expense & Receipt Auditor

Automated receipt ingestion, OCR verification, arithmetic auditing, and Human-in-the-Loop ledger storage.

## Architecture
- `src/preprocess.py`: OpenCV quality gate (blur variance, brightness, glare ratio), 4-point perspective unwarping with safe fallback, and LAB-space CLAHE illumination enhancement.
- `src/extractor.py`: PaddleOCR (`use_textline_orientation` / `use_angle_cls`) with spatial line reconstruction and Pydantic v2 structured parsing (`ReceiptData`) via an OpenAI-compatible SDK.
- `src/auditor.py`: Validates OCR confidence (`>= 0.85`), positive totals, non-future dates, and line-item arithmetic (`sum(items) + tax - discount == total_amount`), routing failures to `NEEDS_REVIEW`.
- `src/database.py`: SQLite ledger persistence (`data/audit.db`) with `human_corrected` audit tracking.
- `src/data_loader.py`: CORD-v2 sample downloader and OpenCV smartphone capture distortion simulator.
- `app.py`: Commercial Streamlit UI with **Upload Photo** / **Smartphone Camera** capture modes, split-screen bounding-box inspector, editable review form, and CSV ledger export.

## Setup
```bash
python -m venv venv
venv\Scripts\activate  # or source venv/bin/activate on Linux/macOS
pip install -r requirements.txt
cp .env.example .env
```

Configure `.env` for local Ollama (`qwen2.5:7b`) or any OpenAI-compatible cloud endpoint (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`).

## Run
```bash
streamlit run app.py
```

## Tests
```bash
pytest -v
```
