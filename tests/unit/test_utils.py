"""Tests for inverse_homogeneous_transform."""

from collections.abc import Sequence

import pytest
import torch
from scipy.spatial.transform import Rotation

from src.utils import inverse_homogeneous_transform


def _se3(rotvec: Sequence[float], translation: Sequence[float]) -> torch.Tensor:
    """Build a 4x4 homogeneous transform from a rotation vector and translation."""
    T = torch.eye(4)
    T[:3, :3] = torch.tensor(Rotation.from_rotvec(rotvec).as_matrix(), dtype=torch.float32)
    T[:3, 3] = torch.tensor(translation, dtype=torch.float32)
    return T


class TestInverseHomogeneousTransform:

    def test_identity(self) -> None:
        assert torch.allclose(inverse_homogeneous_transform(torch.eye(4)), torch.eye(4))

    def test_pure_translation(self) -> None:
        T = _se3([0, 0, 0], [3.0, -1.0, 2.0])
        T_inv = inverse_homogeneous_transform(T)
        assert torch.allclose(T @ T_inv, torch.eye(4), atol=1e-6)

    def test_pure_rotation(self) -> None:
        T = _se3([0.3, -0.7, 1.2], [0, 0, 0])
        T_inv = inverse_homogeneous_transform(T)
        assert torch.allclose(T @ T_inv, torch.eye(4), atol=1e-6)

    def test_general_se3(self) -> None:
        T = _se3([1.0, -0.5, 0.3], [2.0, -1.0, 0.5])
        T_inv = inverse_homogeneous_transform(T)
        assert torch.allclose(T @ T_inv, torch.eye(4), atol=1e-6)

    def test_batch(self) -> None:
        batch = torch.stack([
            _se3([0, 0, 0.785], [1, 0, 0]),
            _se3([1.571, 0, 0], [0, 2, 0]),
            _se3([0, 0.5, -0.3], [1, 1, 1]),
        ])
        batch_inv = inverse_homogeneous_transform(batch)
        identity = torch.eye(4).unsqueeze(0).expand(3, -1, -1)
        assert torch.allclose(batch @ batch_inv, identity, atol=1e-6)

    def test_result_is_valid_se3(self) -> None:
        T = _se3([0.8, -0.4, 0.6], [5.0, -3.0, 1.0])
        T_inv = inverse_homogeneous_transform(T)
        # Last row should be [0, 0, 0, 1]
        assert torch.allclose(T_inv[3, :], torch.tensor([0.0, 0.0, 0.0, 1.0]))
        # R_inv should be orthogonal
        R_inv = T_inv[:3, :3]
        assert torch.allclose(R_inv @ R_inv.T, torch.eye(3), atol=1e-6)
