"""OCR extraction, spatial line reconstruction, and structured receipt parsing."""

from __future__ import annotations

import inspect
import json
import os
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field

load_dotenv()

DEFAULT_LLM_BASE_URL = "http://localhost:11434/v1"
DEFAULT_LLM_API_KEY = "ollama"
DEFAULT_LLM_MODEL = "qwen2.5:7b"

_SYSTEM_PROMPT = """You are a precise financial receipt parser.
Convert raw OCR text lines from a receipt into valid JSON matching this schema:
{
  "merchant_name": string or null,
  "transaction_date": "YYYY-MM-DD" string or null,
  "currency": 3-letter currency code or symbol string (default "USD"),
  "items": [
    {
      "name": string,
      "quantity": number (default 1.0),
      "unit_price": number or null,
      "total_price": number
    }
  ],
  "subtotal": number or null,
  "tax": number (default 0.0),
  "discount": number (default 0.0, positive magnitude of discount subtracted from total),
  "total_amount": number
}
Rules:
- Extract every purchased line item and its total_price.
- Keep numeric amounts as plain numbers (no currency symbols or thousands separators).
- If tax or discount are not present on the receipt, set them to 0.0.
- Return ONLY valid JSON."""


class ReceiptItem(BaseModel):
    """Single purchased item extracted from a receipt."""

    name: str
    quantity: float = 1.0
    unit_price: float | None = None
    total_price: float


class ReceiptData(BaseModel):
    """Structured receipt fields parsed from OCR text."""

    merchant_name: str | None = None
    transaction_date: str | None = None
    currency: str = "USD"
    items: list[ReceiptItem] = Field(default_factory=list)
    subtotal: float | None = None
    tax: float = 0.0
    discount: float = 0.0
    total_amount: float


class OCRToken(BaseModel):
    """Recognized text token with quadrilateral bounding box and confidence."""

    text: str
    confidence: float
    bbox: list[list[float]]


class ExtractionResult(BaseModel):
    """Complete OCR and structured parsing output for a single receipt."""

    receipt: ReceiptData
    raw_text: str
    ocr_lines: list[str]
    mean_confidence: float
    tokens: list[OCRToken] = Field(default_factory=list)


def _ensure_paddlex_writable_cache() -> None:
    """Point PaddleX cache to a local directory if the home cache is not writable."""
    if os.environ.get("PADDLE_PDX_CACHE_HOME"):
        return
    default_dir = Path.home() / ".paddlex"
    try:
        (default_dir / "temp").mkdir(parents=True, exist_ok=True)
    except OSError:
        local_cache = Path(__file__).resolve().parent.parent / ".cache" / "paddlex"
        local_cache.mkdir(parents=True, exist_ok=True)
        os.environ["PADDLE_PDX_CACHE_HOME"] = str(local_cache)


def _create_paddle_ocr(lang: str = "en") -> Any:
    """Instantiate PaddleOCR with angle/textline orientation classification enabled."""
    _ensure_paddlex_writable_cache()
    # Disable oneDNN/MKLDNN by default on Windows CPU to avoid PIR attribute errors in Paddle 3.3.
    os.environ.setdefault("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", "False")
    from paddleocr import PaddleOCR

    sig = inspect.signature(PaddleOCR.__init__)
    params = sig.parameters
    kwargs: dict[str, Any] = {"lang": lang}
    if "use_textline_orientation" in params:
        kwargs["use_textline_orientation"] = True
        kwargs["enable_mkldnn"] = False
    elif "use_angle_cls" in params:
        kwargs["use_angle_cls"] = True
    if "use_doc_orientation_classify" in params:
        kwargs["use_doc_orientation_classify"] = False
    if "use_doc_unwarping" in params:
        kwargs["use_doc_unwarping"] = False
    if "show_log" in params:
        kwargs["show_log"] = False
    return PaddleOCR(**kwargs)


_OCR_ENGINE_CACHE: dict[str, Any] = {}


def _get_ocr_engine(lang: str = "en") -> Any:
    if lang not in _OCR_ENGINE_CACHE:
        _OCR_ENGINE_CACHE[lang] = _create_paddle_ocr(lang=lang)
    return _OCR_ENGINE_CACHE[lang]


def _box_metrics(bbox: Sequence[Sequence[float]]) -> tuple[float, float, float]:
    """Return ``(y_center, height, x_min)`` for a 4-point bounding box."""
    xs = [float(pt[0]) for pt in bbox]
    ys = [float(pt[1]) for pt in bbox]
    y_min, y_max = min(ys), max(ys)
    return (y_min + y_max) / 2.0, max(1.0, y_max - y_min), min(xs)


def reconstruct_spatial_lines(
    tokens: Sequence[OCRToken],
    y_tolerance_ratio: float = 0.55,
) -> list[str]:
    """Group OCR bounding boxes into top-to-bottom, left-to-right visual lines."""
    if not tokens:
        return []

    enriched = []
    for tok in tokens:
        text = tok.text.strip()
        if not text:
            continue
        y_center, height, x_min = _box_metrics(tok.bbox)
        enriched.append((y_center, height, x_min, text))

    if not enriched:
        return []

    enriched.sort(key=lambda item: item[0])

    lines: list[list[tuple[float, float, float, str]]] = []
    line_y_anchors: list[float] = []
    line_heights: list[float] = []

    for item in enriched:
        y_center, height, _, _ = item
        if not lines:
            lines.append([item])
            line_y_anchors.append(y_center)
            line_heights.append(height)
            continue

        ref_height = max(line_heights[-1], height)
        tolerance = max(8.0, ref_height * y_tolerance_ratio)
        if abs(y_center - line_y_anchors[-1]) <= tolerance:
            current = lines[-1]
            current.append(item)
            line_y_anchors[-1] = sum(t[0] for t in current) / len(current)
            line_heights[-1] = sum(t[1] for t in current) / len(current)
        else:
            lines.append([item])
            line_y_anchors.append(y_center)
            line_heights.append(height)

    reconstructed: list[str] = []
    for line_tokens in lines:
        line_tokens.sort(key=lambda item: item[2])
        reconstructed.append("  ".join(item[3] for item in line_tokens))

    return reconstructed


def _extract_tokens_from_paddle_result(raw_result: Any) -> list[OCRToken]:
    """Normalize PaddleOCR 2.x and 3.x output structures into ``OCRToken`` items."""
    if not raw_result:
        return []

    tokens: list[OCRToken] = []

    # PaddleOCR 3.x returns a list of dict-like OCRResult objects.
    first = raw_result[0] if isinstance(raw_result, list) else raw_result
    if hasattr(first, "keys") and "rec_texts" in first:
        for page in raw_result if isinstance(raw_result, list) else [raw_result]:
            texts = page.get("rec_texts") or []
            scores = page.get("rec_scores") or []
            polys = page.get("rec_polys")
            if polys is None:
                polys = page.get("dt_polys") or []

            for idx, text in enumerate(texts):
                conf = float(scores[idx]) if idx < len(scores) else 0.0
                poly = polys[idx] if idx < len(polys) else [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
                bbox = [[float(pt[0]), float(pt[1])] for pt in poly]
                tokens.append(OCRToken(text=str(text), confidence=conf, bbox=bbox))
        return tokens

    # PaddleOCR 2.x returns [[[box, (text, conf)], ...]] per page.
    pages = raw_result if isinstance(raw_result, list) else [raw_result]
    for page in pages:
        if not page:
            continue
        for entry in page:
            if not isinstance(entry, (list, tuple)) or len(entry) < 2:
                continue
            box, rec = entry[0], entry[1]
            if not isinstance(rec, (list, tuple)) or len(rec) < 2:
                continue
            text, conf = rec[0], rec[1]
            bbox = [[float(pt[0]), float(pt[1])] for pt in box]
            tokens.append(OCRToken(text=str(text), confidence=float(conf), bbox=bbox))

    return tokens


def run_ocr(
    image: np.ndarray | str | Path,
    ocr_engine: Any | None = None,
    lang: str = "en",
) -> tuple[list[OCRToken], list[str], float]:
    """Execute PaddleOCR and reconstruct horizontal visual lines."""
    engine = ocr_engine if ocr_engine is not None else _get_ocr_engine(lang=lang)
    ocr_input = str(image) if isinstance(image, Path) else image

    if hasattr(engine, "predict"):
        raw_result = engine.predict(ocr_input)
    else:
        raw_result = engine.ocr(ocr_input, cls=True)

    tokens = _extract_tokens_from_paddle_result(raw_result)
    lines = reconstruct_spatial_lines(tokens)
    non_empty_confs = [t.confidence for t in tokens if t.text.strip()]
    mean_conf = float(sum(non_empty_confs) / len(non_empty_confs)) if non_empty_confs else 0.0
    return tokens, lines, mean_conf


def _strip_json_fences(content: str) -> str:
    """Extract raw JSON from optional Markdown code fences."""
    cleaned = content.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return cleaned


def _get_llm_config() -> tuple[str, str, str]:
    base_url = os.getenv("LLM_BASE_URL", DEFAULT_LLM_BASE_URL).strip() or DEFAULT_LLM_BASE_URL
    api_key = os.getenv("LLM_API_KEY", DEFAULT_LLM_API_KEY).strip() or DEFAULT_LLM_API_KEY
    model = os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL).strip() or DEFAULT_LLM_MODEL
    return base_url, api_key, model


def parse_receipt_text(
    ocr_text: str,
    client: OpenAI | None = None,
    model: str | None = None,
) -> ReceiptData:
    """Parse OCR receipt lines into ``ReceiptData`` using an OpenAI-compatible LLM."""
    if not ocr_text.strip():
        raise ValueError("Cannot parse empty OCR text.")

    base_url, api_key, default_model = _get_llm_config()
    active_client = client if client is not None else OpenAI(base_url=base_url, api_key=api_key)
    active_model = model or default_model

    response = active_client.chat.completions.create(
        model=active_model,
        temperature=0.0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": f"Parse this receipt OCR text:\n\n{ocr_text}"},
        ],
    )
    raw_content = response.choices[0].message.content or "{}"
    payload = json.loads(_strip_json_fences(raw_content))
    return ReceiptData.model_validate(payload)


def extract_receipt(
    image: np.ndarray | str | Path,
    ocr_engine: Any | None = None,
    llm_client: OpenAI | None = None,
    model: str | None = None,
) -> ExtractionResult:
    """Run OCR, reconstruct spatial lines, and parse structured ``ReceiptData``."""
    tokens, ocr_lines, mean_conf = run_ocr(image, ocr_engine=ocr_engine)
    raw_text = "\n".join(ocr_lines)
    receipt = parse_receipt_text(raw_text, client=llm_client, model=model)
    return ExtractionResult(
        receipt=receipt,
        raw_text=raw_text,
        ocr_lines=ocr_lines,
        mean_confidence=mean_conf,
        tokens=tokens,
    )
