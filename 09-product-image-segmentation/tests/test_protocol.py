"""Held-out protocol helpers: grouping, box conditioning, boundary F1, bootstrap."""

import numpy as np
import pytest

from src.evaluation.baselines import grabcut
from src.evaluation.metrics import iou_score
from src.evaluation.protocol import (
    boundary_f1_edt,
    cluster_bootstrap,
    cluster_ids,
    expand_box,
    mask_bbox,
    predict_in_box,
    score,
)


def test_cluster_ids_join_exact_and_near_duplicates():
    h = [np.zeros(256, bool), np.ones(256, bool), np.ones(256, bool), np.zeros(256, bool)]
    h[1][:128] = False  # 128 bits from row 0 and from row 2
    h[3][:10] = True  # 10 bits from row 0
    # Row 2 joins row 0 by identical image bytes, row 3 by a near-identical hash.
    assert cluster_ids(["a", "b", "a", "c"], h, max_bits=20) == [0, 1, 0, 0]
    assert cluster_ids(["a", "b", "c", "d"], h, max_bits=5) == [0, 1, 2, 3]
    assert cluster_ids(["a", "b", "a", "d"], h, max_bits=5) == [0, 1, 0, 2]


def test_box_geometry():
    mask = np.zeros((50, 80), bool)
    mask[10:30, 20:60] = True
    assert mask_bbox(mask) == (20, 10, 60, 30)
    assert expand_box((20, 10, 60, 30), 80, 50, 0.05) == (18, 9, 62, 31)
    assert expand_box((0, 0, 80, 50), 80, 50, 0.05) == (0, 0, 80, 50)  # clipped
    with pytest.raises(ValueError):
        mask_bbox(np.zeros((3, 3), bool))


def test_predict_in_box_pastes_into_background():
    image = np.zeros((20, 30, 3), np.uint8)
    seen = []
    full = predict_in_box(lambda crop: seen.append(crop.shape) or np.ones(crop.shape[:2]),
                          image, (5, 2, 15, 12))
    assert seen == [(10, 10, 3)]
    assert full.sum() == 100 and full[2:12, 5:15].all()
    with pytest.raises(ValueError):
        predict_in_box(lambda crop: np.ones((1, 1)), image, (5, 2, 15, 12))


def test_boundary_f1_edt():
    gt = np.zeros((100, 100), bool)
    gt[20:80, 20:80] = True
    assert boundary_f1_edt(gt, gt, 1.0) == 1.0
    shifted = np.roll(gt, 3, axis=1)
    assert boundary_f1_edt(shifted, gt, 5.0) == 1.0
    assert boundary_f1_edt(shifted, gt, 1.0) < 0.6
    empty = np.zeros_like(gt)
    assert boundary_f1_edt(empty, empty, 1.0) == 1.0
    assert boundary_f1_edt(empty, gt, 1.0) == 0.0
    full = np.ones_like(gt)  # touching the image border is not an edge
    assert boundary_f1_edt(full, full, 1.0) == 1.0


def test_score_rejects_misaligned_masks():
    with pytest.raises(ValueError):
        score(np.zeros((4, 5)), np.zeros((5, 4)))


def test_cluster_bootstrap_is_deterministic_and_cluster_level():
    values = [1.0, 1.0, 0.0, 0.0]
    a = cluster_bootstrap(values, [0, 0, 1, 1], n_boot=500, seed=3)
    assert a == cluster_bootstrap(values, [0, 0, 1, 1], n_boot=500, seed=3)
    assert a["mean"] == 0.5 and a["n_clusters"] == 2
    # Two clusters can only resample to means 0, 0.5 or 1.
    assert a["ci_low"] in (0.0, 0.5) and a["ci_high"] in (0.5, 1.0)
    const = cluster_bootstrap([0.7] * 6, [0, 1, 2, 3, 4, 5], n_boot=200)
    assert const["ci_low"] == pytest.approx(0.7) and const["ci_high"] == pytest.approx(0.7)


def test_grabcut_recovers_contrasting_object_deterministically():
    rng = np.random.default_rng(0)
    image = np.full((220, 220, 3), 235, np.uint8) + rng.integers(0, 15, (220, 220, 3), dtype=np.uint8)
    gt = np.zeros((220, 220), np.float32)
    yy, xx = np.mgrid[:220, :220]
    gt[(yy - 110) ** 2 + (xx - 110) ** 2 < 90 ** 2] = 1
    image[gt == 1] = (30, 60, 160)
    a, b = grabcut(image, max_side=128), grabcut(image, max_side=128)
    assert np.array_equal(a, b)
    assert a.shape == gt.shape and iou_score(a, gt) > 0.9
