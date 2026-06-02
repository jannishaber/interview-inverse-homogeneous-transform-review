"""Kinematics utilities.

All public functions preserve PyTorch's autograd graph.
"""

import torch


def is_homogeneous_transform(transform: torch.Tensor) -> bool:
    """True if ``transform`` is a valid homogeneous transform (``...x4x4`` accepted)."""
    if transform.ndim < 2:
        return False
    if transform.shape[-2:] != (4, 4):
        return False
    if not torch.allclose(transform[..., 3, :], torch.tensor([0.0, 0.0, 0.0, 1.0], device=transform.device)):
        return False
    R = transform[..., :3, :3]
    I = torch.eye(3, device=transform.device).expand_as(R)
    if not torch.allclose(R @ R.mT, I):
        return False
    if not torch.allclose(torch.linalg.det(R), torch.ones(transform.shape[:-2], device=transform.device)):
        return False
    return True
