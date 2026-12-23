"""Streamlit UI for the Expense & Receipt Auditor with Human-in-the-Loop review."""

from __future__ import annotations

import hashlib
import html
import os
from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.auditor import AuditResult, audit_receipt
from src.database import init_db, list_receipts, save_receipt, update_receipt_review
from src.extractor import OCRToken, ReceiptData, parse_receipt_text, run_ocr
from src.preprocess import QualityReport, check_image_quality, preprocess_receipt

CONFIDENCE_THRESHOLD = 0.85

_CUSTOM_CSS = """
<style>
/* Tighten page spacing and polish commercial typography */
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1380px;
}
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }

/* Hero header banner */
.hero-banner {
    background: linear-gradient(135deg, #0B1F3A 0%, #103778 55%, #0F62FE 100%);
    color: #FFFFFF;
    padding: 1.5rem 1.85rem;
    border-radius: 14px;
    margin-bottom: 1.25rem;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 1rem;
}
.hero-title {
    font-size: 1.65rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    margin: 0 0 0.25rem 0;
    color: #FFFFFF;
}
.hero-subtitle {
    font-size: 0.92rem;
    color: rgba(255, 255, 255, 0.84);
    margin: 0;
}
.hero-badges {
    display: flex;
    gap: 0.5rem;
    flex-wrap: wrap;
}
.hero-badge {
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.24);
    color: #FFFFFF;
    padding: 0.35rem 0.75rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
}

/* KPI summary cards */
.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 0.95rem 1.15rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}
.kpi-label {
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #64748B;
    margin-bottom: 0.25rem;
}
.kpi-value {
    font-size: 1.45rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.2;
}
.kpi-sub {
    font-size: 0.78rem;
    color: #475569;
    margin-top: 0.2rem;
}

/* Status verdict cards */
.verdict-card {
    border-radius: 10px;
    padding: 0.9rem 1.1rem;
    margin-bottom: 0.9rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
}
.verdict-approved {
    background: #ECFDF5;
    border: 1px solid #A7F3D0;
    color: #065F46;
}
.verdict-review {
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    color: #92400E;
}
.verdict-title {
    font-weight: 700;
    font-size: 1.02rem;
}
.verdict-pill {
    font-size: 0.75rem;
    font-weight: 700;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}
.pill-approved { background: #10B981; color: #FFFFFF; }
.pill-review { background: #F59E0B; color: #FFFFFF; }

/* Flag chips */
.flag-item {
    background: #FEF2F2;
    border-left: 3px solid #EF4444;
    color: #991B1B;
    padding: 0.45rem 0.75rem;
    border-radius: 6px;
    font-size: 0.84rem;
    margin-bottom: 0.4rem;
}

/* OCR legend pills */
.legend-row {
    display: flex;
    gap: 0.75rem;
    align-items: center;
    margin-bottom: 0.65rem;
    flex-wrap: wrap;
}
.legend-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    font-size: 0.78rem;
    font-weight: 600;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    color: #334155;
}
.dot-green { width: 9px; height: 9px; border-radius: 50%; background: #16A34A; display: inline-block; }
.dot-red { width: 9px; height: 9px; border-radius: 50%; background: #DC2626; display: inline-block; }

/* Onboarding step cards */
.step-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1rem 1.15rem;
    height: 100%;
}
.step-num {
    display: inline-block;
    background: #EFF6FF;
    color: #0F62FE;
    font-weight: 700;
    font-size: 0.75rem;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
    margin-bottom: 0.45rem;
}
.step-heading {
    font-weight: 700;
    font-size: 0.95rem;
    color: #0F172A;
    margin-bottom: 0.25rem;
}
.step-desc {
    font-size: 0.83rem;
    color: #475569;
    margin: 0;
}
</style>
"""


def decode_uploaded_image(raw_bytes: bytes) -> np.ndarray:
    """Decode uploaded image bytes into an OpenCV BGR array."""
    buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Unable to decode image bytes. Please upload a valid PNG/JPG/WEBP image.")
    return image


def draw_ocr_boxes(
    image: np.ndarray,
    tokens: list[OCRToken],
    threshold: float = CONFIDENCE_THRESHOLD,
) -> np.ndarray:
    """Draw green (>= threshold) and red (< threshold) PaddleOCR bounding boxes."""
    canvas = image.copy()
    for token in tokens:
        if not token.bbox:
            continue
        pts = np.array(token.bbox, dtype=np.int32).reshape((-1, 1, 2))
        color = (0, 190, 0) if token.confidence >= threshold else (0, 0, 225)
        cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=2)
    return canvas


def _items_to_dataframe(items: list[dict[str, Any]]) -> pd.DataFrame:
    if not items:
        return pd.DataFrame(columns=["name", "quantity", "unit_price", "total_price"])
    rows = [
        {
            "name": str(item.get("name") or ""),
            "quantity": float(item.get("quantity") if item.get("quantity") is not None else 1.0),
            "unit_price": float(item["unit_price"]) if item.get("unit_price") is not None else 0.0,
            "total_price": float(item.get("total_price") or 0.0),
        }
        for item in items
    ]
    return pd.DataFrame(rows)


def _dataframe_to_items(df: pd.DataFrame) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if df is None or df.empty:
        return items
    for row in df.to_dict(orient="records"):
        name = str(row.get("name") or "").strip()
        if not name:
            continue
        qty_raw = row.get("quantity")
        unit_raw = row.get("unit_price")
        total_raw = row.get("total_price")
        quantity = float(qty_raw) if pd.notna(qty_raw) else 1.0
        unit_price = float(unit_raw) if pd.notna(unit_raw) else None
        total_price = float(total_raw) if pd.notna(total_raw) else 0.0
        items.append(
            {
                "name": name,
                "quantity": quantity,
                "unit_price": unit_price,
                "total_price": total_price,
            }
        )
    return items


def _receipt_changed(original: dict[str, Any], edited: dict[str, Any]) -> bool:
    """Detect whether the human reviewer modified any extracted receipt field."""
    scalar_keys = (
        "merchant_name",
        "transaction_date",
        "currency",
        "subtotal",
        "tax",
        "discount",
        "total_amount",
    )
    for key in scalar_keys:
        if (original.get(key) or "") != (edited.get(key) or ""):
            return True

    orig_items = original.get("items") or []
    edit_items = edited.get("items") or []
    if len(orig_items) != len(edit_items):
        return True
    for o_item, e_item in zip(orig_items, edit_items):
        if str(o_item.get("name") or "") != str(e_item.get("name") or ""):
            return True
        if float(o_item.get("quantity") or 1.0) != float(e_item.get("quantity") or 1.0):
            return True
        if float(o_item.get("total_price") or 0.0) != float(e_item.get("total_price") or 0.0):
            return True
    return False


def _process_image(raw_bytes: bytes) -> dict[str, Any]:
    """Run quality gate, preprocessing, PaddleOCR, LLM parsing, and audit."""
    raw_bgr = decode_uploaded_image(raw_bytes)
    quality: QualityReport = check_image_quality(raw_bgr)
    preprocessed = preprocess_receipt(raw_bgr)
    tokens, ocr_lines, mean_conf = run_ocr(preprocessed)
    raw_text = "\n".join(ocr_lines)
    annotated_bgr = draw_ocr_boxes(preprocessed, tokens)

    parse_error: str | None = None
    if raw_text.strip():
        try:
            receipt = parse_receipt_text(raw_text)
        except Exception as exc:  # noqa: BLE001
            parse_error = str(exc)
            receipt = ReceiptData(total_amount=0.0)
    else:
        parse_error = "No text was detected by PaddleOCR."
        receipt = ReceiptData(total_amount=0.0)

    audit: AuditResult = audit_receipt(receipt, ocr_confidence=mean_conf)
    return {
        "quality": quality,
        "annotated_rgb": cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB),
        "tokens": tokens,
        "ocr_lines": ocr_lines,
        "raw_text": raw_text,
        "mean_conf": mean_conf,
        "original_receipt": receipt.model_dump(),
        "current_receipt": receipt.model_dump(),
        "audit": audit,
        "parse_error": parse_error,
        "db_receipt_id": None,
        "human_corrected": False,
    }


def _sync_secrets_to_env() -> None:
    """Populate LLM_* env vars from Streamlit Secrets when deployed on Streamlit Cloud."""
    try:
        for key in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
            if key in st.secrets and not os.environ.get(key):
                os.environ[key] = str(st.secrets[key])
    except Exception:  # noqa: BLE001
        return


def _render_header(records: list[dict[str, Any]]) -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <div>
                <h1 class="hero-title">AuditFlow — Expense &amp; Receipt Auditor</h1>
                <p class="hero-subtitle">
                    Automated document unwarping, spatial OCR verification, arithmetic auditing, and human-in-the-loop ledger control
                </p>
            </div>
            <div class="hero-badges">
                <span class="hero-badge">OpenCV + CLAHE</span>
                <span class="hero-badge">PaddleOCR ≥ 85% Gate</span>
                <span class="hero-badge">AI Line-Item Audit</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    total_count = len(records)
    approved_count = sum(1 for r in records if r["status"] == "APPROVED")
    review_count = sum(1 for r in records if r["status"] == "NEEDS_REVIEW")
    approval_rate = (approved_count / total_count * 100.0) if total_count else 0.0
    total_amount = sum(float(r.get("total_amount") or 0.0) for r in records)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Receipts Logged</div>
                <div class="kpi-value">{total_count}</div>
                <div class="kpi-sub">Stored in SQLite ledger</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Approved</div>
                <div class="kpi-value">{approved_count}</div>
                <div class="kpi-sub">{approval_rate:.0f}% approval rate</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Needs Review</div>
                <div class="kpi-value">{review_count}</div>
                <div class="kpi-sub">Flagged for verification</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Audited Spend</div>
                <div class="kpi-value">{total_amount:,.2f}</div>
                <div class="kpi-sub">Cumulative receipt totals</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_onboarding() -> None:
    st.markdown("<div style='height: 0.5rem'></div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="step-card">
                <span class="step-num">STEP 1</span>
                <div class="step-heading">Capture or Upload Receipt</div>
                <p class="step-desc">Upload a photo or snap directly with your smartphone camera. OpenCV runs blur, brightness, glare, and 4-point unwarping checks.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="step-card">
                <span class="step-num">STEP 2</span>
                <div class="step-heading">OCR Confidence &amp; Math Audit</div>
                <p class="step-desc">PaddleOCR highlights high-confidence (green) and low-confidence (red) regions while verifying line-item arithmetic and dates.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="step-card">
                <span class="step-num">STEP 3</span>
                <div class="step-heading">Review &amp; Commit to Ledger</div>
                <p class="step-desc">Adjust any flagged fields or line items inline with full <code>human_corrected</code> audit trail tracking in SQLite.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_ledger_section(records: list[dict[str, Any]]) -> None:
    st.subheader("Audit Ledger & Export")
    if not records:
        st.info("No receipts saved in `data/audit.db` yet. Process and save a receipt in the Scanner tab.")
        return

    f1, f2, f3 = st.columns([1.2, 2.0, 1.0])
    status_filter = f1.selectbox("Filter by Status", options=["All", "APPROVED", "NEEDS_REVIEW"])
    merchant_query = f2.text_input("Search Merchant", placeholder="Filter by merchant name...")

    filtered = records
    if status_filter != "All":
        filtered = [r for r in filtered if r["status"] == status_filter]
    if merchant_query.strip():
        q = merchant_query.strip().lower()
        filtered = [r for r in filtered if q in (r.get("merchant_name") or "").lower()]

    table_rows = [
        {
            "ID": rec["id"],
            "Merchant": rec.get("merchant_name") or "—",
            "Date": rec.get("transaction_date") or "—",
            "Currency": rec.get("currency") or "USD",
            "Tax": round(float(rec.get("tax") or 0.0), 2),
            "Discount": round(float(rec.get("discount") or 0.0), 2),
            "Total": round(float(rec.get("total_amount") or 0.0), 2),
            "OCR Conf": round(float(rec.get("ocr_confidence") or 0.0), 3),
            "Status": rec["status"],
            "Human Corrected": bool(rec["human_corrected"]),
            "Flags": ", ".join(rec.get("flags") or []) or "None",
            "Updated": rec.get("updated_at"),
        }
        for rec in filtered
    ]
    df = pd.DataFrame(table_rows)

    with f3:
        st.markdown("<div style='height: 1.7rem'></div>", unsafe_allow_html=True)
        st.download_button(
            "Export CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="audit_ledger.csv",
            mime="text/csv",
            width="stretch",
        )

    if df.empty:
        st.warning("No matching records found for the active filters.")
        return

    st.dataframe(
        df,
        width="stretch",
        hide_index=True,
        column_config={
            "Total": st.column_config.NumberColumn("Total", format="%.2f"),
            "Tax": st.column_config.NumberColumn("Tax", format="%.2f"),
            "Discount": st.column_config.NumberColumn("Discount", format="%.2f"),
            "OCR Conf": st.column_config.ProgressColumn(
                "OCR Conf", min_value=0.0, max_value=1.0, format="%.0%%"
            ),
        },
    )


def main() -> None:
    st.set_page_config(
        page_title="AuditFlow | Expense & Receipt Auditor",
        page_icon="🧾",
        layout="wide",
    )
    _sync_secrets_to_env()
    init_db()
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)

    records = list_receipts()
    _render_header(records)

    scanner_tab, ledger_tab = st.tabs(["Receipt Scanner & Review", "Audit Ledger & Export"])

    with scanner_tab:
        with st.container(border=True):
            c_mode, c_input = st.columns([1.1, 2.4], gap="large")
            with c_mode:
                capture_mode = st.radio(
                    "Capture Mode",
                    options=["Upload Photo", "Smartphone Camera"],
                    horizontal=True,
                )
                st.caption("Accepted formats: PNG, JPG, JPEG, WEBP")
            with c_input:
                uploaded_file = (
                    st.file_uploader("Upload Receipt Image", type=["png", "jpg", "jpeg", "webp"])
                    if capture_mode == "Upload Photo"
                    else st.camera_input("Capture Receipt with Smartphone Camera")
                )

        if uploaded_file is None:
            _render_onboarding()
        else:
            raw_bytes = uploaded_file.getvalue()
            image_hash = hashlib.sha256(raw_bytes).hexdigest()

            if st.session_state.get("active_image_hash") != image_hash:
                with st.spinner("Running quality gate, unwarping, PaddleOCR, and AI audit..."):
                    st.session_state["active_image_hash"] = image_hash
                    st.session_state["active_image_name"] = getattr(
                        uploaded_file, "name", "camera_capture.png"
                    )
                    st.session_state["pipeline_state"] = _process_image(raw_bytes)

            state = st.session_state["pipeline_state"]
            quality: QualityReport = state["quality"]
            audit: AuditResult = state["audit"]
            current_receipt: dict[str, Any] = state["current_receipt"]

            if not quality.passed:
                st.warning("Quality gate advisories: " + " | ".join(quality.issues))
            if state["parse_error"]:
                st.error(f"Structured parsing error: {state['parse_error']}")

            left_col, right_col = st.columns([1.0, 1.15], gap="large")

            with left_col:
                with st.container(border=True):
                    st.subheader("Document Inspection & OCR")
                    st.markdown(
                        """
                        <div class="legend-row">
                            <span class="legend-pill"><span class="dot-green"></span>Confidence ≥ 85%</span>
                            <span class="legend-pill"><span class="dot-red"></span>Confidence &lt; 85%</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.image(
                        state["annotated_rgb"],
                        caption=(
                            f"Mean OCR confidence: {state['mean_conf']:.2%} "
                            f"({len(state['tokens'])} detected tokens)"
                        ),
                        width="stretch",
                    )

                    q1, q2, q3 = st.columns(3)
                    q1.metric("Blur Variance", f"{quality.blur_variance:.1f}")
                    q2.metric("Brightness", f"{quality.mean_brightness:.1f}")
                    q3.metric("Glare Ratio", f"{quality.glare_ratio:.2%}")

                    with st.expander("Reconstructed Spatial OCR Lines", expanded=False):
                        st.code(state["raw_text"] or "(no OCR text)", language="text")

            with right_col:
                with st.container(border=True):
                    st.subheader("Audit Verdict & Human Review")
                    is_approved = audit.status == "APPROVED"
                    verdict_cls = "verdict-approved" if is_approved else "verdict-review"
                    pill_cls = "pill-approved" if is_approved else "pill-review"
                    verdict_label = "APPROVED" if is_approved else "NEEDS REVIEW"
                    verdict_summary = (
                        "All confidence, arithmetic, and date checks passed."
                        if is_approved
                        else f"{len(audit.flags)} audit check(s) require reviewer confirmation."
                    )
                    st.markdown(
                        f"""
                        <div class="verdict-card {verdict_cls}">
                            <div>
                                <div class="verdict-title">{verdict_summary}</div>
                            </div>
                            <span class="verdict-pill {pill_cls}">{verdict_label}</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("OCR Conf", f"{audit.ocr_confidence:.2%}")
                    m2.metric("Items Sum", f"{audit.items_sum:,.2f}")
                    m3.metric("Expected", f"{audit.expected_total:,.2f}")
                    m4.metric("Reported", f"{audit.reported_total:,.2f}")

                    if audit.flags:
                        st.markdown("**Audit Flags**")
                        for flag in audit.flags:
                            st.markdown(
                                f'<div class="flag-item">{html.escape(flag)}</div>',
                                unsafe_allow_html=True,
                            )

                    with st.form(key=f"review_form_{image_hash}"):
                        st.markdown("#### Receipt Details & Line Items")
                        f1, f2 = st.columns(2)
                        merchant_name = f1.text_input(
                            "Merchant Name",
                            value=current_receipt.get("merchant_name") or "",
                        )
                        transaction_date = f2.text_input(
                            "Transaction Date (YYYY-MM-DD)",
                            value=current_receipt.get("transaction_date") or "",
                        )

                        f3, f4, f5 = st.columns(3)
                        currency = f3.text_input(
                            "Currency", value=current_receipt.get("currency") or "USD"
                        )
                        tax = f4.number_input(
                            "Tax", value=float(current_receipt.get("tax") or 0.0), step=0.01
                        )
                        discount = f5.number_input(
                            "Discount",
                            value=float(current_receipt.get("discount") or 0.0),
                            step=0.01,
                        )

                        f6, f7 = st.columns(2)
                        subtotal = f6.number_input(
                            "Subtotal",
                            value=float(current_receipt.get("subtotal") or 0.0),
                            step=0.01,
                        )
                        total_amount = f7.number_input(
                            "Total Amount",
                            value=float(current_receipt.get("total_amount") or 0.0),
                            step=0.01,
                        )

                        st.markdown("**Line Items**")
                        edited_df = st.data_editor(
                            _items_to_dataframe(current_receipt.get("items") or []),
                            width="stretch",
                            num_rows="dynamic",
                            key=f"items_editor_{image_hash}",
                            column_config={
                                "name": st.column_config.TextColumn("Item Name", required=True),
                                "quantity": st.column_config.NumberColumn("Qty", min_value=0.0, step=1.0),
                                "unit_price": st.column_config.NumberColumn("Unit Price", format="%.2f"),
                                "total_price": st.column_config.NumberColumn("Line Total", format="%.2f"),
                            },
                        )

                        force_approve = st.checkbox(
                            "Human-verified override (approve even if OCR confidence < 85%)",
                            value=False,
                        )

                        submitted = st.form_submit_button(
                            "Approve & Save to Ledger",
                            type="primary",
                            width="stretch",
                        )
                        if submitted:
                            edited_payload = {
                                "merchant_name": merchant_name.strip() or None,
                                "transaction_date": transaction_date.strip() or None,
                                "currency": currency.strip() or "USD",
                                "items": _dataframe_to_items(edited_df),
                                "subtotal": float(subtotal),
                                "tax": float(tax),
                                "discount": float(discount),
                                "total_amount": float(total_amount),
                            }
                            new_audit = audit_receipt(
                                edited_payload, ocr_confidence=state["mean_conf"]
                            )
                            human_corrected = state["human_corrected"] or _receipt_changed(
                                state["original_receipt"], edited_payload
                            )

                            final_status = new_audit.status
                            final_flags = list(new_audit.flags)
                            if force_approve:
                                final_status = "APPROVED"
                                human_corrected = True
                                new_audit = new_audit.model_copy(update={"status": "APPROVED"})

                            if state["db_receipt_id"] is None:
                                receipt_id = save_receipt(
                                    receipt=edited_payload,
                                    status=final_status,
                                    ocr_confidence=state["mean_conf"],
                                    flags=final_flags,
                                    image_path=st.session_state.get("active_image_name"),
                                    raw_ocr_text=state["raw_text"],
                                    human_corrected=human_corrected,
                                )
                                state["db_receipt_id"] = receipt_id
                            else:
                                update_receipt_review(
                                    receipt_id=state["db_receipt_id"],
                                    receipt=edited_payload,
                                    status=final_status,
                                    flags=final_flags,
                                    human_corrected=human_corrected,
                                )

                            state["current_receipt"] = edited_payload
                            state["audit"] = new_audit
                            state["human_corrected"] = human_corrected
                            st.rerun()

                    if state["db_receipt_id"] is not None:
                        st.success(
                            f"Saved to ledger as Receipt #{state['db_receipt_id']} • "
                            f"Status: {state['audit'].status} • "
                            f"Human Corrected: {state['human_corrected']}"
                        )

    with ledger_tab:
        _render_ledger_section(records)


if __name__ == "__main__":
    main()
