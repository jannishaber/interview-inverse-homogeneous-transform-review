"""Serial manipulator representation and utilities."""

import torch

from src.utils import is_homogeneous_transform


class SerialManipulator:
    """This class represents serial manipulators with revolute joints."""

    def __init__(self, transforms: torch.Tensor):
        """Initializes the serial manipulator from a transforms tensor describing its kinematics.

        The kinematics of a SerialManipulator are determined by dof+1 homogeneous transforms, where
            - The 0th transform represents the transformation from world frame to reference frame 1.
            - The i-th transform (i > 0) represents the transformation from reference frame i to reference frame i+1,
                where the reference frames are aligned with the joints (joint numbering starts at 1).
            - Joint reference frames are defined such that the z-axis is the axis of rotation for the corresponding
                revolute joint.
            - When joint i rotates, reference frame i+1 rotates with it, while reference frames 1 to i remain fixed.
            - The last transform maps from the final joint frame to the end-effector frame.

        Args:
            transforms: A bx4x4 (b = dof + 1) tensor of homogeneous transformation matrices representing the relative
                transformations between reference frames when joint angles are 0.
        """
        if transforms.ndim != 3:
            raise ValueError(f"Expected transforms to be a 3D tensor, but got {transforms.ndim}D tensor.")
        if transforms.shape[0] < 2:
            raise ValueError("Expected at least 2 transforms (base + end-effector), i.e. at least 1 DOF.")
        if not is_homogeneous_transform(transforms):
            raise ValueError("Expected transforms to be homogeneous transformation matrices, but got invalid tensor.")
        self.transforms: torch.Tensor = transforms

    @property
    def dof(self) -> int:
        """Returns the number of degrees of freedom (revolute joints) of the serial manipulator."""
        return self.transforms.shape[0] - 1
