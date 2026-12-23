"""Streamlit AppTest verification for app.py."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_app_renders_both_capture_modes_without_error() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()

    assert not at.exception
    assert len(at.radio) == 1
    assert at.radio[0].options == ["Upload Photo", "Smartphone Camera"]
    assert at.radio[0].value == "Upload Photo"

    # Switch to Smartphone Camera mode and confirm clean re-render
    at.radio[0].set_value("Smartphone Camera").run()
    assert not at.exception
    assert at.radio[0].value == "Smartphone Camera"

    # Switch back to Upload Photo mode
    at.radio[0].set_value("Upload Photo").run()
    assert not at.exception
    assert at.radio[0].value == "Upload Photo"
