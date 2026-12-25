"""几何工具测试."""

import numpy as np

from aibox_roboticdemo.utils.geometry import (
    apply_transform,
    make_transform,
    rot_x,
    rot_y,
    rot_z,
    transform_inverse,
)


def test_rotation_matrices() -> None:
    assert np.allclose(rot_x(90), np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]), atol=1e-12)
    assert np.allclose(rot_z(90).T, rot_z(-90), atol=1e-12)
    # 旋转矩阵正交性
    for r in (rot_x(37), rot_y(-120), rot_z(15)):
        assert np.allclose(r @ r.T, np.eye(3), atol=1e-12)


def test_transform_inverse_roundtrip() -> None:
    t = make_transform(r=rot_y(35), t=np.array([120.0, -30.0, 88.0]))
    inv = transform_inverse(t)
    assert np.allclose(t @ inv, np.eye(4), atol=1e-9)
    point = np.array([10.0, 20.0, 30.0])
    roundtrip = apply_transform(inv, apply_transform(t, point))
    assert np.allclose(roundtrip, point, atol=1e-9)
