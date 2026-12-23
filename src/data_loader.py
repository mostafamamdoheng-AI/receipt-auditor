"""Data loader and synthetic smartphone capture simulator for CORD-v2 receipts."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from datasets import load_dataset
from PIL import Image

logger = logging.getLogger(__name__)

DEFAULT_DATASET = "naver-clova-ix/cord-v2"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "cord_samples" / "test"


def normalize_cord_ground_truth(raw_gt: str | dict[str, Any]) -> dict[str, Any]:
    """Parse and normalize a CORD-v2 ground truth payload.

    CORD-v2 stores ``gt_parse.menu`` as a ``dict`` when a receipt has a single
    line item and as a ``list[dict]`` when it has multiple line items. This
    function normalizes ``menu`` (and nested ``sub`` entries) to always be lists.
    """
    if isinstance(raw_gt, str):
        data: dict[str, Any] = json.loads(raw_gt)
    else:
        data = dict(raw_gt)

    gt_parse = data.get("gt_parse")
    if isinstance(gt_parse, dict):
        menu = gt_parse.get("menu")
        if menu is None:
            normalized_menu: list[dict[str, Any]] = []
        elif isinstance(menu, dict):
            normalized_menu = [menu]
        elif isinstance(menu, list):
            normalized_menu = list(menu)
        else:
            normalized_menu = []

        for item in normalized_menu:
            if isinstance(item, dict) and "sub" in item:
                sub = item["sub"]
                if sub is None:
                    item["sub"] = []
                elif isinstance(sub, dict):
                    item["sub"] = [sub]

        gt_parse["menu"] = normalized_menu

    return data


def simulate_smartphone_capture(
    image: np.ndarray,
    seed: int | None = None,
    max_tilt_ratio: float = 0.06,
    shadow_strength: float = 0.45,
    blur_kernel: tuple[int, int] = (3, 3),
    blur_sigma: float = 0.7,
) -> np.ndarray:
    """Simulate a realistic handheld smartphone capture of a receipt.

    Applies:
    1. Mild 4-point perspective tilt with a dark neutral border margin.
    2. Directional shadow gradient across the receipt plane.
    3. Light Gaussian blur.

    Args:
        image: Input BGR image as a NumPy array.
        seed: Optional random seed for deterministic augmentation.
        max_tilt_ratio: Maximum corner offset as a fraction of image dimensions.
        shadow_strength: Maximum fractional darkening across the shadow gradient (0 to 1).
        blur_kernel: Odd Gaussian kernel size ``(kx, ky)``.
        blur_sigma: Gaussian blur standard deviation.

    Returns:
        Augmented BGR ``uint8`` image.
    """
    if image is None or image.size == 0:
        raise ValueError("Input image must be a non-empty NumPy array.")

    rng = np.random.default_rng(seed)
    h, w = image.shape[:2]

    # 1. Perspective tilt: inset destination corners slightly so the receipt
    # remains completely inside the frame while introducing realistic skew.
    margin_x = w * 0.05
    margin_y = h * 0.05
    dx = w * max_tilt_ratio
    dy = h * max_tilt_ratio

    src_pts = np.array(
        [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]],
        dtype=np.float32,
    )
    dst_pts = np.array(
        [
            [margin_x + rng.uniform(0, dx), margin_y + rng.uniform(0, dy)],
            [w - 1 - margin_x - rng.uniform(0, dx), margin_y + rng.uniform(0, dy)],
            [w - 1 - margin_x - rng.uniform(0, dx), h - 1 - margin_y - rng.uniform(0, dy)],
            [margin_x + rng.uniform(0, dx), h - 1 - margin_y - rng.uniform(0, dy)],
        ],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(
        image,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(36, 36, 40),
    )

    # 2. Directional shadow gradient along a random angle.
    angle = float(rng.uniform(0.0, 2.0 * np.pi))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx_norm = (xx / max(w - 1, 1)) - 0.5
    yy_norm = (yy / max(h - 1, 1)) - 0.5
    proj = xx_norm * np.cos(angle) + yy_norm * np.sin(angle)
    proj_min, proj_max = float(proj.min()), float(proj.max())
    ramp = (proj - proj_min) / max(proj_max - proj_min, 1e-6)

    min_brightness = max(0.15, 1.0 - shadow_strength)
    illumination = min_brightness + (1.0 - min_brightness) * ramp
    if warped.ndim == 3:
        illumination = illumination[:, :, np.newaxis]

    shadowed = np.clip(warped.astype(np.float32) * illumination, 0, 255).astype(np.uint8)

    # 3. Light Gaussian blur to mimic minor handheld focus softness.
    blurred = cv2.GaussianBlur(shadowed, blur_kernel, sigmaX=blur_sigma)
    return blurred


def download_cord_samples(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    num_samples: int = 50,
    split: str = "test",
    dataset_name: str = DEFAULT_DATASET,
    simulate_capture: bool = False,
) -> list[Path]:
    """Download CORD-v2 samples and save paired PNG images and normalized JSON files.

    Args:
        output_dir: Target directory for ``receipt_XXX.png`` and ``receipt_XXX.json``.
        num_samples: Number of samples to save.
        split: Dataset split to download from.
        dataset_name: Hugging Face dataset identifier.
        simulate_capture: When True, apply ``simulate_smartphone_capture`` before saving.

    Returns:
        List of saved PNG file paths.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Loading %d samples from %s (%s split)...", num_samples, dataset_name, split)

    dataset = load_dataset(dataset_name, split=split, streaming=True)
    saved_images: list[Path] = []

    for idx, sample in enumerate(dataset):
        if idx >= num_samples:
            break

        stem = f"receipt_{idx:03d}"
        img_path = output_dir / f"{stem}.png"
        json_path = output_dir / f"{stem}.json"

        pil_image: Image.Image = sample["image"]
        rgb_image = pil_image.convert("RGB")
        if simulate_capture:
            bgr_image = cv2.cvtColor(np.array(rgb_image), cv2.COLOR_RGB2BGR)
            bgr_image = simulate_smartphone_capture(bgr_image, seed=idx)
            cv2.imwrite(str(img_path), bgr_image)
        else:
            rgb_image.save(img_path, format="PNG")

        normalized_gt = normalize_cord_ground_truth(sample["ground_truth"])
        with json_path.open("w", encoding="utf-8") as f:
            json.dump(normalized_gt, f, indent=2, ensure_ascii=False)

        saved_images.append(img_path)

    if len(saved_images) < num_samples:
        raise RuntimeError(
            f"Expected {num_samples} samples from {dataset_name}:{split}, got {len(saved_images)}."
        )

    logger.info("Saved %d image/JSON pairs to %s", len(saved_images), output_dir)
    return saved_images


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download CORD-v2 test receipt samples.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num-samples", type=int, default=50)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Apply simulate_smartphone_capture() to downloaded images before saving.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    download_cord_samples(
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        split=args.split,
        simulate_capture=args.simulate,
    )


if __name__ == "__main__":
    main()
