"""Receipt auditing rules: confidence gate, arithmetic verification, and date checks."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal, Mapping

from pydantic import BaseModel, Field

DEFAULT_MIN_CONFIDENCE = 0.85
DEFAULT_MATH_TOLERANCE = 0.02

_DATE_FORMATS = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%d-%m-%Y",
    "%d/%m/%Y",
    "%m-%d-%Y",
    "%m/%d/%Y",
    "%d %b %Y",
    "%b %d, %Y",
)


class AuditResult(BaseModel):
    """Outcome of auditing an extracted receipt."""

    status: Literal["APPROVED", "NEEDS_REVIEW"]
    flags: list[str] = Field(default_factory=list)
    ocr_confidence: float
    items_sum: float
    expected_total: float
    reported_total: float
    math_delta: float


def _to_mapping(receipt: Mapping[str, Any] | Any) -> dict[str, Any]:
    """Convert a dict or Pydantic-like object into a plain dictionary."""
    if isinstance(receipt, Mapping):
        return dict(receipt)
    if hasattr(receipt, "model_dump"):
        return dict(receipt.model_dump())
    if hasattr(receipt, "dict"):
        return dict(receipt.dict())
    raise TypeError(f"Unsupported receipt object type: {type(receipt).__name__}")


def _parse_receipt_date(value: Any) -> date | None:
    """Parse common receipt date representations; return ``None`` if empty."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value

    text = str(value).strip()
    if not text:
        return None

    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        pass

    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue

    raise ValueError(f"Unrecognized date format: {text!r}")


def _item_amount(item: Mapping[str, Any] | Any) -> float:
    """Extract the line total from a receipt item mapping or model."""
    data = _to_mapping(item)
    if data.get("total_price") is not None:
        return float(data["total_price"])
    if data.get("price") is not None:
        return float(data["price"])
    qty = float(data.get("quantity") or 1.0)
    unit = float(data.get("unit_price") or 0.0)
    return qty * unit


def audit_receipt(
    receipt: Mapping[str, Any] | Any,
    ocr_confidence: float,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    math_tolerance: float = DEFAULT_MATH_TOLERANCE,
    reference_date: date | None = None,
) -> AuditResult:
    """Validate receipt confidence, line-item arithmetic, positive total, and date.

    Routes any receipt failing a rule or having ``ocr_confidence < 0.85`` to
    ``NEEDS_REVIEW`` with descriptive flags.
    """
    data = _to_mapping(receipt)
    flags: list[str] = []

    if ocr_confidence < min_confidence:
        flags.append(
            f"LOW_CONFIDENCE: OCR confidence {ocr_confidence:.2f} is below {min_confidence:.2f}"
        )

    items = data.get("items") or []
    items_sum = round(sum(_item_amount(item) for item in items), 4)
    tax = float(data.get("tax") or 0.0)
    discount = float(data.get("discount") or 0.0)
    reported_total = float(data.get("total_amount") or 0.0)

    if reported_total <= 0:
        flags.append(f"NON_POSITIVE_TOTAL: Total amount ({reported_total:.2f}) must be positive")

    expected_total = round(items_sum + tax - discount, 4)
    math_delta = round(abs(expected_total - reported_total), 4)
    if math_delta > math_tolerance:
        flags.append(
            f"MATH_MISMATCH: items ({items_sum:.2f}) + tax ({tax:.2f}) - "
            f"discount ({discount:.2f}) = {expected_total:.2f}, "
            f"but receipt total is {reported_total:.2f} (delta {math_delta:.2f})"
        )

    today = reference_date or date.today()
    raw_date = data.get("transaction_date")
    try:
        parsed_date = _parse_receipt_date(raw_date)
    except ValueError as exc:
        flags.append(f"INVALID_DATE: {exc}")
    else:
        if parsed_date is not None and parsed_date > today:
            flags.append(
                f"FUTURE_DATE: Transaction date {parsed_date.isoformat()} "
                f"is after {today.isoformat()}"
            )

    status: Literal["APPROVED", "NEEDS_REVIEW"] = "APPROVED" if not flags else "NEEDS_REVIEW"
    return AuditResult(
        status=status,
        flags=flags,
        ocr_confidence=float(ocr_confidence),
        items_sum=items_sum,
        expected_total=expected_total,
        reported_total=reported_total,
        math_delta=math_delta,
    )
