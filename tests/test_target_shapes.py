from __future__ import annotations

import torch

from analysis.visualization import plot_target_shape
from targets.target_shapes import make_target_shape


def _polyline_length(points: torch.Tensor) -> float:
    return float(torch.linalg.norm(points[1:] - points[:-1], dim=-1).sum())


def test_target_shapes_have_expected_shape_and_length(tmp_path) -> None:
    for name in [
        "straight",
        "c_shape",
        "s_shape",
        "s_shape_piecewise_bend",
        "s_shape_hard",
        "multi_bend_shape",
        "u_shape",
        "u_shape_contactless_hard",
        "twist_3d",
        "twist_3d_oriented",
        "offset_3d_shape",
    ]:
        target = make_target_shape(name, num_points=21, length=0.35, device="cpu", dtype=torch.float32)
        assert tuple(target.centerline.shape) == (21, 3)
        assert torch.isfinite(target.centerline).all()
        assert abs(_polyline_length(target.centerline) - 0.35) < 2.0e-2
        output = tmp_path / f"{name}.png"
        plot_target_shape(target, output)
        assert output.exists()


def test_piecewise_bend_metadata() -> None:
    target = make_target_shape("s_shape_piecewise_bend", num_points=21, length=0.35, device="cpu", dtype=torch.float32)
    regions = target.metadata["bend_regions"]
    assert len(regions) == 2
    assert [region["target_sign"] for region in regions] == [1, -1]
    assert target.metadata["target_type"] == "piecewise_signed_curvature"


def test_multi_bend_metadata() -> None:
    target = make_target_shape("multi_bend_shape", num_points=21, length=0.35, device="cpu", dtype=torch.float32)
    regions = target.metadata["bend_regions"]
    assert len(regions) >= 3
    assert [region["target_sign"] for region in regions[:3]] == [1, -1, 1]
