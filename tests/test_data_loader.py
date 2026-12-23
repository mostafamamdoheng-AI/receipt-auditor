"""Unit tests for src/data_loader.py."""

from __future__ import annotations

import json
import numpy as np

from src.data_loader import normalize_cord_ground_truth, simulate_smartphone_capture


def test_normalize_single_item_menu_dict_to_list() -> None:
    raw = json.dumps(
        {
            "gt_parse": {
                "menu": {"nm": "Espresso", "cnt": "1", "price": "3.50", "sub": {"nm": "Oat Milk"}},
                "total": {"total_price": "3.50"},
            }
        }
    )
    normalized = normalize_cord_ground_truth(raw)
    menu = normalized["gt_parse"]["menu"]
    assert isinstance(menu, list)
    assert len(menu) == 1
    assert menu[0]["nm"] == "Espresso"
    assert isinstance(menu[0]["sub"], list)
    assert menu[0]["sub"][0]["nm"] == "Oat Milk"


def test_normalize_multi_item_menu_list_preserved() -> None:
    raw = {
        "gt_parse": {
            "menu": [
                {"nm": "Latte", "price": "4.50"},
                {"nm": "Croissant", "price": "3.25"},
            ]
        }
    }
    normalized = normalize_cord_ground_truth(raw)
    menu = normalized["gt_parse"]["menu"]
    assert isinstance(menu, list)
    assert len(menu) == 2


def test_simulate_smartphone_capture_shape_and_effect() -> None:
    synthetic = np.full((300, 200, 3), 240, dtype=np.uint8)
    synthetic[40:260, 30:170] = 200

    captured = simulate_smartphone_capture(synthetic, seed=42)
    assert captured.shape == synthetic.shape
    assert captured.dtype == np.uint8
    # Output should differ from input due to perspective warp, shadow gradient, and blur.
    assert not np.array_equal(captured, synthetic)
