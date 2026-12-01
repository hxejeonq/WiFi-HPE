"""Dataset adapters (MM-Fi, Person-in-WiFi 3D).

Every adapter returns (csi, gt_pose, reg_target, label, label_weight, sample_id).
"""

from .base import model_kwargs

__all__ = ['model_kwargs', 'mmfi', 'piw3d']
