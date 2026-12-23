"""Unit tests for src/extractor.py (mocked OCR/LLM) and src/database.py."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.auditor import audit_receipt
from src.database import get_receipt, init_db, list_receipts, save_receipt, update_receipt_review
from src.extractor import OCRToken, extract_receipt, reconstruct_spatial_lines


def test_reconstruct_spatial_lines_orders_top_to_bottom_and_left_to_right() -> None:
    # Shuffled tokens across two visual lines
    tokens = [
        OCRToken(text="12.50", confidence=0.95, bbox=[[200, 52], [260, 52], [260, 72], [200, 72]]),
        OCRToken(text="TOTAL", confidence=0.98, bbox=[[20, 100], [90, 100], [90, 120], [20, 120]]),
        OCRToken(text="Latte", confidence=0.94, bbox=[[20, 50], [80, 50], [80, 70], [20, 70]]),
        OCRToken(text="12.50", confidence=0.97, bbox=[[200, 102], [260, 102], [260, 122], [200, 122]]),
    ]
    lines = reconstruct_spatial_lines(tokens)
    assert lines == ["Latte  12.50", "TOTAL  12.50"]


def test_extract_receipt_with_mock_ocr_and_llm() -> None:
    class MockOCR:
        def predict(self, _img: np.ndarray) -> list[dict]:
            return [
                {
                    "rec_texts": ["Coffee", "5.00", "TOTAL", "5.00"],
                    "rec_scores": [0.95, 0.91, 0.96, 0.94],
                    "rec_polys": [
                        [[10, 10], [80, 10], [80, 30], [10, 30]],
                        [[150, 11], [200, 11], [200, 31], [150, 31]],
                        [[10, 50], [80, 50], [80, 70], [10, 70]],
                        [[150, 51], [200, 51], [200, 71], [150, 71]],
                    ],
                }
            ]

    payload = {
        "merchant_name": "Roastery",
        "transaction_date": "2026-12-18",
        "currency": "USD",
        "items": [{"name": "Coffee", "quantity": 1, "unit_price": 5.0, "total_price": 5.0}],
        "subtotal": 5.0,
        "tax": 0.0,
        "discount": 0.0,
        "total_amount": 5.0,
    }

    class MockCompletions:
        def create(self, **_kwargs):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))]
            )

    mock_client = SimpleNamespace(chat=SimpleNamespace(completions=MockCompletions()))
    dummy_img = np.zeros((100, 220, 3), dtype=np.uint8)

    extracted = extract_receipt(dummy_img, ocr_engine=MockOCR(), llm_client=mock_client)
    assert extracted.ocr_lines == ["Coffee  5.00", "TOTAL  5.00"]
    assert abs(extracted.mean_confidence - 0.94) < 1e-6
    assert extracted.receipt.merchant_name == "Roastery"
    assert extracted.receipt.total_amount == 5.0

    audit = audit_receipt(extracted.receipt, ocr_confidence=extracted.mean_confidence)
    assert audit.status == "APPROVED"


def test_database_init_save_list_and_update(tmp_path: Path) -> None:
    db_path = tmp_path / "audit.db"
    init_db(db_path)
    assert db_path.exists()

    receipt = {
        "merchant_name": "Bakery",
        "transaction_date": "2026-12-18",
        "currency": "USD",
        "items": [{"name": "Croissant", "quantity": 1, "unit_price": 4.0, "total_price": 4.0}],
        "subtotal": 4.0,
        "tax": 0.0,
        "discount": 0.0,
        "total_amount": 5.0,
    }
    receipt_id = save_receipt(
        receipt=receipt,
        status="NEEDS_REVIEW",
        ocr_confidence=0.80,
        flags=["LOW_CONFIDENCE", "MATH_MISMATCH"],
        image_path="receipt_000.png",
        raw_ocr_text="Croissant 4.00\nTOTAL 5.00",
        db_path=db_path,
    )
    saved = get_receipt(receipt_id, db_path=db_path)
    assert saved is not None
    assert saved["status"] == "NEEDS_REVIEW"
    assert saved["flags"] == ["LOW_CONFIDENCE", "MATH_MISMATCH"]
    assert len(saved["items"]) == 1
    assert saved["human_corrected"] is False

    # Human correction fixes total_amount and approves
    receipt["total_amount"] = 4.0
    updated = update_receipt_review(
        receipt_id=receipt_id,
        receipt=receipt,
        status="APPROVED",
        flags=[],
        human_corrected=True,
        db_path=db_path,
    )
    assert updated is True

    approved_rows = list_receipts(status="APPROVED", db_path=db_path)
    assert len(approved_rows) == 1
    assert approved_rows[0]["total_amount"] == 4.0
    assert approved_rows[0]["human_corrected"] is True
