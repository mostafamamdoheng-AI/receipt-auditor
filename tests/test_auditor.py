"""Unit tests for src/auditor.py."""

from __future__ import annotations

from datetime import date, timedelta

from src.auditor import audit_receipt


def _valid_receipt(tx_date: str = "2026-12-19") -> dict:
    return {
        "merchant_name": "Cafe Mocha",
        "transaction_date": tx_date,
        "currency": "USD",
        "items": [
            {"name": "Latte", "quantity": 2, "unit_price": 4.50, "total_price": 9.00},
            {"name": "Bagel", "quantity": 1, "unit_price": 3.50, "total_price": 3.50},
        ],
        "subtotal": 12.50,
        "tax": 1.25,
        "discount": 1.00,
        "total_amount": 12.75,
    }


def test_audit_valid_receipt_approved() -> None:
    ref_today = date(2026, 12, 20)
    result = audit_receipt(_valid_receipt("2026-12-19"), ocr_confidence=0.92, reference_date=ref_today)
    assert result.status == "APPROVED"
    assert result.flags == []
    assert result.items_sum == 12.50
    assert result.expected_total == 12.75
    assert result.math_delta == 0.0


def test_audit_confidence_boundary_at_085() -> None:
    ref_today = date(2026, 12, 20)
    at_threshold = audit_receipt(_valid_receipt("2026-12-20"), ocr_confidence=0.85, reference_date=ref_today)
    assert at_threshold.status == "APPROVED"

    below_threshold = audit_receipt(_valid_receipt("2026-12-20"), ocr_confidence=0.849, reference_date=ref_today)
    assert below_threshold.status == "NEEDS_REVIEW"
    assert any(flag.startswith("LOW_CONFIDENCE") for flag in below_threshold.flags)


def test_audit_math_mismatch_flagged() -> None:
    receipt = _valid_receipt()
    receipt["total_amount"] = 15.00  # Expected 12.75
    result = audit_receipt(receipt, ocr_confidence=0.95, reference_date=date(2026, 12, 20))
    assert result.status == "NEEDS_REVIEW"
    assert any(flag.startswith("MATH_MISMATCH") for flag in result.flags)
    assert result.math_delta == 2.25


def test_audit_low_confidence_flagged() -> None:
    result = audit_receipt(_valid_receipt(), ocr_confidence=0.62, reference_date=date(2026, 12, 20))
    assert result.status == "NEEDS_REVIEW"
    assert any(flag.startswith("LOW_CONFIDENCE") for flag in result.flags)


def test_audit_future_date_flagged() -> None:
    ref_today = date(2026, 12, 20)
    tomorrow = (ref_today + timedelta(days=1)).isoformat()
    result = audit_receipt(_valid_receipt(tx_date=tomorrow), ocr_confidence=0.96, reference_date=ref_today)
    assert result.status == "NEEDS_REVIEW"
    assert any(flag.startswith("FUTURE_DATE") for flag in result.flags)


def test_audit_non_positive_total_flagged() -> None:
    receipt = {
        "merchant_name": "Freebie",
        "transaction_date": "2026-12-19",
        "items": [],
        "tax": 0.0,
        "discount": 0.0,
        "total_amount": 0.0,
    }
    result = audit_receipt(receipt, ocr_confidence=0.95, reference_date=date(2026, 12, 20))
    assert result.status == "NEEDS_REVIEW"
    assert any(flag.startswith("NON_POSITIVE_TOTAL") for flag in result.flags)


def test_audit_invalid_date_flagged() -> None:
    result = audit_receipt(
        _valid_receipt(tx_date="99/99/9999"),
        ocr_confidence=0.95,
        reference_date=date(2026, 12, 20),
    )
    assert result.status == "NEEDS_REVIEW"
    assert any(flag.startswith("INVALID_DATE") for flag in result.flags)
