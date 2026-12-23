"""Tests and visual debug comparison generator for src/preprocess.py."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.data_loader import simulate_smartphone_capture
from src.preprocess import QualityReport, check_image_quality, preprocess_receipt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORD_TEST_DIR = PROJECT_ROOT / "data" / "cord_samples" / "test"
DEBUG_DIR = PROJECT_ROOT / "data" / "debug"


def _make_side_by_side(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Create a side-by-side comparison image with matching height and labels."""
    target_h = max(before.shape[0], after.shape[0])

    def _resize_to_height(img: np.ndarray, height: int) -> np.ndarray:
        if img.shape[0] == height:
            return img
        scale = height / img.shape[0]
        new_w = max(1, int(round(img.shape[1] * scale)))
        return cv2.resize(img, (new_w, height), interpolation=cv2.INTER_AREA)

    left = _resize_to_height(before, target_h)
    right = _resize_to_height(after, target_h)

    divider = np.full((target_h, 8, 3), 200, dtype=np.uint8)
    combined = np.hstack([left, divider, right])

    banner_h = 36
    banner = np.full((banner_h, combined.shape[1], 3), 30, dtype=np.uint8)
    cv2.putText(banner, "BEFORE (Distorted)", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(
        banner,
        "AFTER (Unwarped + LAB CLAHE)",
        (left.shape[1] + 20, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (120, 255, 160),
        2,
    )
    return np.vstack([banner, combined])


def test_check_image_quality_flags_defects() -> None:
    # Sharp high-contrast synthetic receipt
    sharp = np.full((300, 220, 3), 210, dtype=np.uint8)
    for y in range(40, 260, 24):
        cv2.putText(sharp, "ITEM $12.50", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 2)

    good_report = check_image_quality(sharp)
    assert isinstance(good_report, QualityReport)
    assert good_report.passed is True

    # Blurry image
    blurry = cv2.GaussianBlur(sharp, (21, 21), sigmaX=8.0)
    blur_report = check_image_quality(blurry)
    assert blur_report.passed is False
    assert any("blurry" in issue.lower() for issue in blur_report.issues)

    # Dark image
    dark = np.full((300, 220, 3), 15, dtype=np.uint8)
    dark_report = check_image_quality(dark)
    assert dark_report.passed is False
    assert any("dark" in issue.lower() for issue in dark_report.issues)

    # Glare-clipped image
    glare = np.full((300, 220, 3), 255, dtype=np.uint8)
    glare_report = check_image_quality(glare)
    assert glare_report.passed is False
    assert any("glare" in issue.lower() for issue in glare_report.issues)


def test_preprocess_receipt_fallback_on_contourless_image() -> None:
    flat = np.full((240, 180, 3), 128, dtype=np.uint8)
    result = preprocess_receipt(flat)
    assert result.shape == flat.shape
    assert result.dtype == np.uint8


def test_preprocess_five_distorted_cord_samples_and_save_debug() -> None:
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    sample_paths = [CORD_TEST_DIR / f"receipt_{idx:03d}.png" for idx in range(5)]

    for idx, sample_path in enumerate(sample_paths):
        assert sample_path.exists(), f"Missing sample image: {sample_path}"
        original = cv2.imread(str(sample_path))
        assert original is not None

        distorted = simulate_smartphone_capture(original, seed=100 + idx)
        quality = check_image_quality(distorted)
        assert isinstance(quality.blur_variance, float)
        assert isinstance(quality.mean_brightness, float)
        assert 0.0 <= quality.glare_ratio <= 1.0

        processed = preprocess_receipt(distorted)
        assert processed.size > 0
        assert processed.dtype == np.uint8
        assert processed.ndim == 3

        comparison = _make_side_by_side(distorted, processed)
        out_path = DEBUG_DIR / f"compare_{idx:03d}.png"
        ok = cv2.imwrite(str(out_path), comparison)
        assert ok is True
        assert out_path.exists() and out_path.stat().st_size > 0
        print(
            f"[{sample_path.name}] blur={quality.blur_variance:.1f}, "
            f"bright={quality.mean_brightness:.1f}, glare={quality.glare_ratio:.2%}, "
            f"in={distorted.shape}, out={processed.shape}"
        )
