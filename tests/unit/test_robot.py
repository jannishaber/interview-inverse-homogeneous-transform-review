"""Tests for robot representation and attributes."""

from collections.abc import Sequence

import pytest
import torch
from scipy.spatial.transform import Rotation

from src.robot import SerialManipulator


def _se3(rotvec: Sequence[float], translation: Sequence[float]) -> torch.Tensor:
    """Build a 4x4 homogeneous transform from a rotation vector and translation."""
    T = torch.eye(4)
    T[:3, :3] = torch.tensor(Rotation.from_rotvec(rotvec).as_matrix(), dtype=torch.float32)
    T[:3, 3] = torch.tensor(translation, dtype=torch.float32)
    return T


@pytest.fixture()
def three_dof_transforms() -> torch.Tensor:
    """3-DOF arm: base offset, 90° elbow twist, translated link, wrist rotation."""
    return torch.stack([
        _se3([0, 0, 0.785], [0, 0, 0.5]),      # 45° z-rotation + vertical offset
        _se3([1.571, 0, 0], [1, 0, 0]),        # 90° x-rotation + link
        _se3([0, 0, 0], [0.8, 0, 0]),          # pure translation
        _se3([0, 0, -0.524], [0.5, 0, 0]),     # -30° z-rotation + link
    ])


class TestSerialManipulatorInit:
    """Basic initialization and validation tests for SerialManipulator."""

    def test_init_with_valid_transforms(self, three_dof_transforms: torch.Tensor) -> None:
        robot = SerialManipulator(three_dof_transforms)
        assert torch.equal(robot.transforms, three_dof_transforms)

    def test_rejects_2d_tensor(self) -> None:
        with pytest.raises(ValueError, match="3D tensor"):
            SerialManipulator(torch.eye(4))

    def test_rejects_non_orthogonal_rotation(self) -> None:
        bad = torch.eye(4).unsqueeze(0).repeat(2, 1, 1)
        bad[0, :3, :3] = 2.0 * torch.eye(3)  # det(R) = 8, not 1
        with pytest.raises(ValueError, match="homogeneous"):
            SerialManipulator(bad)

    def test_rejects_bad_last_row(self) -> None:
        bad = torch.eye(4).unsqueeze(0).repeat(2, 1, 1)
        bad[0, 3, 0] = 1.0
        with pytest.raises(ValueError, match="homogeneous"):
            SerialManipulator(bad)

    def test_rejects_reflection(self) -> None:
        bad = torch.eye(4).unsqueeze(0).repeat(2, 1, 1)
        bad[0, 0, 0] = -1.0  # det(R) = -1
        with pytest.raises(ValueError, match="homogeneous"):
            SerialManipulator(bad)

    def test_rejects_zero_dof(self) -> None:
        with pytest.raises(ValueError, match="at least 2 transforms"):
            SerialManipulator(torch.eye(4).unsqueeze(0))


class TestSerialManipulatorProperties:
    """Tests for trivial properties of SerialManipulator."""

    def test_dof(self, three_dof_transforms: torch.Tensor) -> None:
        assert SerialManipulator(three_dof_transforms).dof == 3

    def test_dof_one(self) -> None:
        assert SerialManipulator(torch.eye(4).unsqueeze(0).repeat(2, 1, 1)).dof == 1
