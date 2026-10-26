"""
Backend-independent training utilities: the training configuration and the occupancy
data pipeline. The actual training loops live in :mod:`cod_vae.torch.training` and
:mod:`cod_vae.jax.training`.
"""

from .config import TrainingConfig
from .data import (
    MeshOccupancyDataset,
    axis_scaling,
    iterate_batches,
    random_rotation,
)
from .otpairs import OTPairDataset
from .preprocess import (
    SdfGenSettings,
    build_vecset_dataset,
    preprocess_mesh,
)
from .vecset import ShapeNetVecSetDataset, write_layout_index

__all__ = [
    "MeshOccupancyDataset",
    "OTPairDataset",
    "SdfGenSettings",
    "ShapeNetVecSetDataset",
    "write_layout_index",
    "TrainingConfig",
    "axis_scaling",
    "build_vecset_dataset",
    "iterate_batches",
    "preprocess_mesh",
    "random_rotation",
]
