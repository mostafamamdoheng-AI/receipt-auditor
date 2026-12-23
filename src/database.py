"""SQLite ledger storage for audited and human-corrected receipts."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "audit.db"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _to_mapping(obj: Mapping[str, Any] | Any) -> dict[str, Any]:
    if isinstance(obj, Mapping):
        return dict(obj)
    if hasattr(obj, "model_dump"):
        return dict(obj.model_dump())
    if hasattr(obj, "dict"):
        return dict(obj.dict())
    raise TypeError(f"Unsupported object type: {type(obj).__name__}")


def _connect(db_path: Path | str) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> Path:
    """Create the SQLite database directory and ledger tables if missing."""
    resolved = Path(db_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)

    with _connect(resolved) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS receipts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_path TEXT,
                merchant_name TEXT,
                transaction_date TEXT,
                currency TEXT NOT NULL DEFAULT 'USD',
                subtotal REAL,
                tax REAL NOT NULL DEFAULT 0.0,
                discount REAL NOT NULL DEFAULT 0.0,
                total_amount REAL NOT NULL,
                ocr_confidence REAL NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('APPROVED', 'NEEDS_REVIEW')),
                flags_json TEXT NOT NULL DEFAULT '[]',
                raw_ocr_text TEXT,
                human_corrected INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS receipt_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                receipt_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                quantity REAL NOT NULL DEFAULT 1.0,
                unit_price REAL,
                total_price REAL NOT NULL,
                FOREIGN KEY (receipt_id) REFERENCES receipts(id) ON DELETE CASCADE
            );
            """
        )
    return resolved


def save_receipt(
    receipt: Mapping[str, Any] | Any,
    status: str,
    ocr_confidence: float,
    flags: Sequence[str] | None = None,
    image_path: str | None = None,
    raw_ocr_text: str | None = None,
    human_corrected: bool = False,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Persist a receipt and its line items to ``audit.db`` and return its ID."""
    resolved = init_db(db_path)
    data = _to_mapping(receipt)
    items = [_to_mapping(item) for item in (data.get("items") or [])]
    now = _utc_now_iso()
    flags_payload = json.dumps(list(flags or []), ensure_ascii=False)

    with _connect(resolved) as conn:
        cursor = conn.execute(
            """
            INSERT INTO receipts (
                image_path, merchant_name, transaction_date, currency,
                subtotal, tax, discount, total_amount, ocr_confidence,
                status, flags_json, raw_ocr_text, human_corrected,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                image_path,
                data.get("merchant_name"),
                data.get("transaction_date"),
                data.get("currency") or "USD",
                data.get("subtotal"),
                float(data.get("tax") or 0.0),
                float(data.get("discount") or 0.0),
                float(data.get("total_amount") or 0.0),
                float(ocr_confidence),
                status,
                flags_payload,
                raw_ocr_text,
                1 if human_corrected else 0,
                now,
                now,
            ),
        )
        receipt_id = int(cursor.lastrowid)
        _insert_items(conn, receipt_id, items)

    return receipt_id


def _insert_items(
    conn: sqlite3.Connection,
    receipt_id: int,
    items: Sequence[Mapping[str, Any]],
) -> None:
    conn.executemany(
        """
        INSERT INTO receipt_items (receipt_id, name, quantity, unit_price, total_price)
        VALUES (?, ?, ?, ?, ?);
        """,
        [
            (
                receipt_id,
                str(item.get("name") or ""),
                float(item.get("quantity") if item.get("quantity") is not None else 1.0),
                item.get("unit_price"),
                float(item.get("total_price") or 0.0),
            )
            for item in items
        ],
    )


def get_receipt(
    receipt_id: int,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """Fetch a single receipt with its line items by ID."""
    resolved = init_db(db_path)
    with _connect(resolved) as conn:
        row = conn.execute("SELECT * FROM receipts WHERE id = ?;", (receipt_id,)).fetchone()
        if row is None:
            return None
        item_rows = conn.execute(
            "SELECT id, name, quantity, unit_price, total_price FROM receipt_items WHERE receipt_id = ? ORDER BY id;",
            (receipt_id,),
        ).fetchall()

    record = dict(row)
    record["flags"] = json.loads(record.pop("flags_json", "[]"))
    record["human_corrected"] = bool(record["human_corrected"])
    record["items"] = [dict(item) for item in item_rows]
    return record


def list_receipts(
    status: str | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """List saved receipts ordered newest-first, optionally filtered by status."""
    resolved = init_db(db_path)
    query = "SELECT * FROM receipts"
    params: tuple[Any, ...] = ()
    if status is not None:
        query += " WHERE status = ?"
        params = (status,)
    query += " ORDER BY id DESC;"

    with _connect(resolved) as conn:
        rows = conn.execute(query, params).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            record = dict(row)
            record["flags"] = json.loads(record.pop("flags_json", "[]"))
            record["human_corrected"] = bool(record["human_corrected"])
            item_rows = conn.execute(
                "SELECT id, name, quantity, unit_price, total_price FROM receipt_items WHERE receipt_id = ? ORDER BY id;",
                (record["id"],),
            ).fetchall()
            record["items"] = [dict(item) for item in item_rows]
            results.append(record)
    return results


def update_receipt_review(
    receipt_id: int,
    receipt: Mapping[str, Any] | Any,
    status: str,
    flags: Sequence[str] | None = None,
    human_corrected: bool = True,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> bool:
    """Update a receipt and replace its line items after human-in-the-loop review."""
    resolved = init_db(db_path)
    data = _to_mapping(receipt)
    items = [_to_mapping(item) for item in (data.get("items") or [])]
    now = _utc_now_iso()
    flags_payload = json.dumps(list(flags or []), ensure_ascii=False)

    with _connect(resolved) as conn:
        cursor = conn.execute(
            """
            UPDATE receipts
            SET merchant_name = ?,
                transaction_date = ?,
                currency = ?,
                subtotal = ?,
                tax = ?,
                discount = ?,
                total_amount = ?,
                status = ?,
                flags_json = ?,
                human_corrected = ?,
                updated_at = ?
            WHERE id = ?;
            """,
            (
                data.get("merchant_name"),
                data.get("transaction_date"),
                data.get("currency") or "USD",
                data.get("subtotal"),
                float(data.get("tax") or 0.0),
                float(data.get("discount") or 0.0),
                float(data.get("total_amount") or 0.0),
                status,
                flags_payload,
                1 if human_corrected else 0,
                now,
                receipt_id,
            ),
        )
        if cursor.rowcount == 0:
            return False
        conn.execute("DELETE FROM receipt_items WHERE receipt_id = ?;", (receipt_id,))
        _insert_items(conn, receipt_id, items)
    return True
