"""Image quality assessment and receipt preprocessing pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass(frozen=True)
class QualityReport:
    """Result of the receipt image quality gate."""

    passed: bool
    blur_variance: float
    mean_brightness: float
    glare_ratio: float
    issues: list[str] = field(default_factory=list)


def check_image_quality(
    image: np.ndarray,
    min_blur_variance: float = 50.0,
    min_brightness: float = 40.0,
    max_brightness: float = 235.0,
    glare_pixel_threshold: int = 253,
    max_glare_ratio: float = 0.25,
) -> QualityReport:
    """Evaluate blur, brightness, and clipped glare on a receipt image.

    Args:
        image: Input BGR or grayscale image.
        min_blur_variance: Minimum Laplacian variance before flagging blur.
        min_brightness: Minimum acceptable mean grayscale brightness (0-255).
        max_brightness: Maximum acceptable mean grayscale brightness (0-255).
        glare_pixel_threshold: Grayscale intensity at or above which a pixel
            is considered glare-clipped.
        max_glare_ratio: Maximum allowable fraction of glare-clipped pixels.

    Returns:
        A ``QualityReport`` with computed metrics and any failure reasons.
    """
    if image is None or image.size == 0:
        raise ValueError("Input image must be a non-empty NumPy array.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image

    blur_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_brightness = float(np.mean(gray))
    glare_ratio = float(np.mean(gray >= glare_pixel_threshold))

    issues: list[str] = []
    if blur_variance < min_blur_variance:
        issues.append(f"Image too blurry (Laplacian variance {blur_variance:.1f} < {min_blur_variance:.1f})")
    if mean_brightness < min_brightness:
        issues.append(f"Image too dark (mean brightness {mean_brightness:.1f} < {min_brightness:.1f})")
    elif mean_brightness > max_brightness:
        issues.append(f"Image overexposed (mean brightness {mean_brightness:.1f} > {max_brightness:.1f})")
    if glare_ratio > max_glare_ratio:
        issues.append(f"Excessive glare (clipped ratio {glare_ratio:.2%} > {max_glare_ratio:.2%})")

    return QualityReport(
        passed=len(issues) == 0,
        blur_variance=blur_variance,
        mean_brightness=mean_brightness,
        glare_ratio=glare_ratio,
        issues=issues,
    )


def _order_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)

    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _four_point_transform(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Warp the quadrilateral defined by ``pts`` into a top-down rectangle."""
    rect = _order_points(pts.astype(np.float32))
    tl, tr, br, bl = rect

    width_a = float(np.linalg.norm(br - bl))
    width_b = float(np.linalg.norm(tr - tl))
    max_width = max(int(round(width_a)), int(round(width_b)))

    height_a = float(np.linalg.norm(tr - br))
    height_b = float(np.linalg.norm(tl - bl))
    max_height = max(int(round(height_a)), int(round(height_b)))

    if max_width < 20 or max_height < 20:
        return image

    dst = np.array(
        [
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(
        image,
        matrix,
        (max_width, max_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def find_receipt_contour(
    image: np.ndarray,
    min_area_ratio: float = 0.20,
    max_area_ratio: float = 0.98,
) -> np.ndarray | None:
    """Detect a 4-point receipt boundary contour in original image coordinates.

    Returns ``None`` if no plausible 4-point quadrilateral is found so callers
    can safely fall back to the original image.
    """
    h, w = image.shape[:2]
    target_height = 800.0
    scale = h / target_height if h > target_height else 1.0
    resized = (
        cv2.resize(image, (max(1, int(round(w / scale))), int(target_height)), interpolation=cv2.INTER_AREA)
        if scale > 1.0
        else image
    )

    rh, rw = resized.shape[:2]
    resized_area = float(rh * rw)

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY) if resized.ndim == 3 else resized
    # Smooth interior text while keeping the outer paper boundary sharp.
    blurred = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)

    # Close small gaps from text or shadows along the receipt border.
    edges = cv2.Canny(blurred, threshold1=40, threshold2=140)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    dilated = cv2.dilate(closed, kernel, iterations=1)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area_ratio * resized_area or area > max_area_ratio * resized_area:
            continue

        hull = cv2.convexHull(contour)
        perimeter = cv2.arcLength(hull, closed=True)
        for eps_factor in (0.02, 0.03, 0.04, 0.05):
            approx = cv2.approxPolyDP(hull, eps_factor * perimeter, closed=True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                quad = approx.reshape(4, 2).astype(np.float32) * scale
                return quad

    return None


def enhance_lighting_clahe(
    image: np.ndarray,
    clip_limit: float = 2.5,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Normalize uneven illumination using LAB-space CLAHE on the L channel."""
    bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_channel)

    merged = cv2.merge((l_enhanced, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def preprocess_receipt(
    image: np.ndarray,
    clahe_clip_limit: float = 2.5,
    clahe_tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Unwarp a receipt via 4-point contour detection and enhance lighting with LAB CLAHE.

    Falls back cleanly to the original image geometry if no valid 4-point
    receipt contour is found. Never applies binary thresholding.
    """
    if image is None or image.size == 0:
        raise ValueError("Input image must be a non-empty NumPy array.")

    bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
    quad = find_receipt_contour(bgr)
    warped = _four_point_transform(bgr, quad) if quad is not None else bgr
    return enhance_lighting_clahe(
        warped,
        clip_limit=clahe_clip_limit,
        tile_grid_size=clahe_tile_grid_size,
    )
