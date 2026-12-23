"""Unit tests for UI helper functions in app.py."""

from __future__ import annotations

import cv2
import numpy as np

from app import (
    _dataframe_to_items,
    _items_to_dataframe,
    _receipt_changed,
    decode_uploaded_image,
    draw_ocr_boxes,
)
from src.extractor import OCRToken


def test_decode_and_draw_ocr_boxes() -> None:
    img = np.full((120, 200, 3), 240, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", img)
    assert ok is True

    decoded = decode_uploaded_image(encoded.tobytes())
    assert decoded.shape == img.shape

    tokens = [
        OCRToken(text="HIGH", confidence=0.95, bbox=[[10, 10], [60, 10], [60, 30], [10, 30]]),
        OCRToken(text="LOW", confidence=0.60, bbox=[[10, 50], [60, 50], [60, 70], [10, 70]]),
    ]
    annotated = draw_ocr_boxes(decoded, tokens)
    assert annotated.shape == decoded.shape
    # Green box pixel (0, 190, 0) for >= 0.85 and Red box pixel (0, 0, 225) for < 0.85
    assert tuple(int(c) for c in annotated[10, 15]) == (0, 190, 0)
    assert tuple(int(c) for c in annotated[50, 15]) == (0, 0, 225)


def test_items_roundtrip_and_change_detection() -> None:
    original = {
        "merchant_name": "Cafe",
        "transaction_date": "2026-12-19",
        "currency": "USD",
        "items": [{"name": "Tea", "quantity": 1.0, "unit_price": 3.0, "total_price": 3.0}],
        "subtotal": 3.0,
        "tax": 0.0,
        "discount": 0.0,
        "total_amount": 3.0,
    }
    df = _items_to_dataframe(original["items"])
    items_back = _dataframe_to_items(df)
    assert items_back == original["items"]

    same = dict(original)
    assert _receipt_changed(original, same) is False

    modified = dict(original, total_amount=4.0)
    assert _receipt_changed(original, modified) is True
