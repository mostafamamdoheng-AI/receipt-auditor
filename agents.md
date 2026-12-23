# Project Rules: Expense & Receipt Auditor

## Architecture & Tech Stack
- Language: Python 3.10+ inside a local `venv`.
- Computer Vision: OpenCV (`cv2`) + NumPy for quality gate (blur/brightness/glare) and 4-point perspective unwarping.
- OCR: PaddleOCR (`use_angle_cls=True`) with spatial line reconstruction.
- Structured Parsing: Pydantic v2 models + OpenAI-compatible SDK pointing to local Ollama (`http://localhost:11434/v1`, model `qwen2.5:7b`) via environment variables `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`.
- UI & Storage: Streamlit (`app.py`) for scanner + Human-in-the-Loop review; SQLite (`data/audit.db`) for ledger storage.

## Coding & Verification Standards
- Keep preprocessing (`src/preprocess.py`), extraction (`src/extractor.py`), auditing (`src/auditor.py`), and database (`src/database.py`) strictly decoupled.
- Never apply harsh binary thresholding before PaddleOCR; use LAB-space CLAHE for lighting normalization.
- Every receipt audit must verify line-item math (`sum(items) + tax - discount == total_amount` within tolerance) and route failures or confidence < 0.85 to `NEEDS_REVIEW`.
- After creating or modifying any module, run a verification script or unit test in the terminal before finishing.
