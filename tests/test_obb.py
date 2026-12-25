"""Smoke-тест OBB на синтетическом облаке точек коробки 40×30×20 см."""

import numpy as np

from app.cv.obb import OBBCalculator


def _generate_box_points(L: float, W: float, H: float, n_points: int = 6000, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_per_face = n_points // 6
    faces = [
        np.column_stack([rng.uniform(0, L, n_per_face), rng.uniform(0, W, n_per_face), np.zeros(n_per_face)]),
        np.column_stack([rng.uniform(0, L, n_per_face), rng.uniform(0, W, n_per_face), np.full(n_per_face, H)]),
        np.column_stack([rng.uniform(0, L, n_per_face), np.zeros(n_per_face), rng.uniform(0, H, n_per_face)]),
        np.column_stack([rng.uniform(0, L, n_per_face), np.full(n_per_face, W), rng.uniform(0, H, n_per_face)]),
        np.column_stack([np.zeros(n_per_face), rng.uniform(0, W, n_per_face), rng.uniform(0, H, n_per_face)]),
        np.column_stack([np.full(n_per_face, L), rng.uniform(0, W, n_per_face), rng.uniform(0, H, n_per_face)]),
    ]
    return np.vstack(faces).astype(np.float32)


TOLERANCE_CM = 4


def test_axis_aligned_box():
    points = _generate_box_points(0.40, 0.30, 0.20)
    result = OBBCalculator().compute(points)

    dims = sorted([result.length_cm, result.width_cm, result.height_cm], reverse=True)
    assert abs(dims[0] - 40) <= TOLERANCE_CM
    assert abs(dims[1] - 30) <= TOLERANCE_CM
    assert abs(dims[2] - 20) <= TOLERANCE_CM
    assert result.warnings == []


def test_rotated_box():
    points = _generate_box_points(0.50, 0.30, 0.15)
    theta = np.deg2rad(37.0)
    R = np.array(
        [[np.cos(theta), -np.sin(theta), 0.0], [np.sin(theta), np.cos(theta), 0.0], [0.0, 0.0, 1.0]]
    )
    rotated = points @ R.T

    result = OBBCalculator().compute(rotated)
    dims = sorted([result.length_cm, result.width_cm, result.height_cm], reverse=True)
    assert abs(dims[0] - 50) <= TOLERANCE_CM
    assert abs(dims[1] - 30) <= TOLERANCE_CM
    assert abs(dims[2] - 15) <= TOLERANCE_CM
