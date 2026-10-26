"""
Pairs of training shapes with a precomputed optimal-transport in-between shape (the OT
in-between dataset, $WS/otdata: Tim 2026-10-15). Every item is one pair (A, B, t): both
endpoints as ordinary training items plus query points and labels of M_t, the debiased
unbalanced convolutional Wasserstein barycenter of A and B with weights (1 - t, t), cut
to the interpolated volume and stored as a 128^3 occupancy grid in the pool frame.

The stage-2 loss decodes the latent blend (1 - t) z_A + t z_B and reconstructs M_t at
these queries (:mod:`cod_vae.torch.training`, TrainingConfig.ot_coeff).

Rotated dataset (Tim 2026-10-22): if otdata holds pairs_rot.npz, every endpoint is first
put into its own stored orientation, x -> s * x @ R.T (the frame its in-between was solved
in); training then rotates all three shapes once more by one shared random rotation.

All three shapes of a pair share one augmentation (the same AxisScaling factors and
renormalization, and optionally the same rotation), so the in-between stays the
in-between of the augmented endpoints.
"""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np

from .data import random_rotation
from .vecset import ShapeNetVecSetDataset

__all__ = ["OTPairDataset", "decode_grid", "grid_queries"]

R = 128


def decode_grid(blob: np.ndarray) -> np.ndarray:
    """One stored in-between shape: zlib(packbits) blob -> (128, 128, 128) bool grid."""
    bits = np.unpackbits(np.frombuffer(zlib.decompress(blob.tobytes()), np.uint8))
    return bits[: R**3].reshape(R, R, R).astype(bool)


def _lookup(grid: np.ndarray, points: np.ndarray) -> np.ndarray:
    idx = np.clip(np.floor((points + 1.0) * (R / 2)).astype(np.int64), 0, R - 1)
    return grid[idx[:, 0], idx[:, 1], idx[:, 2]]


def grid_queries(
    grid: np.ndarray,
    rng: np.random.Generator,
    num_vol: int,
    num_near: int,
    near_stddevs: tuple[float, ...] = (0.005, 0.05),
) -> tuple[np.ndarray, np.ndarray]:
    """
    Query points and labels of a voxel grid, laid out like the pool samples: num_vol
    uniform cube points, then num_near points near the surface (uniform within a random
    boundary voxel on either side, plus Gaussian noise of each of near_stddevs in equal blocks, as the
    sdf_gen near pool). Labels are read off the grid itself.
    """
    vol = rng.uniform(-1.0, 1.0, (num_vol, 3))
    # Boundary voxels on both sides of the surface (inside voxels with an outside
    # 6-neighbour and vice versa), so near labels split about evenly as in the pools.
    shifted = [np.roll(grid, s, ax) for ax in range(3) for s in (1, -1)]
    all_in = np.logical_and.reduce(shifted)
    any_in = np.logical_or.reduce(shifted)
    boundary = np.flatnonzero((grid & ~all_in) | (~grid & any_in))
    if len(boundary) == 0:  # an empty grid: plain uniform samples
        near = rng.uniform(-1.0, 1.0, (num_near, 3))
    else:
        cells = boundary[rng.integers(0, len(boundary), num_near)]
        ijk = np.stack(np.unravel_index(cells, grid.shape), -1)
        near = -1.0 + (ijk + rng.random((num_near, 3))) * (2.0 / R)
        sizes = [num_near // len(near_stddevs)] * len(near_stddevs)
        sizes[-1] += num_near - sum(sizes)
        noise = np.concatenate(
            [rng.normal(0.0, s, (n, 3)) for s, n in zip(near_stddevs, sizes)]
        )
        near = near + noise
    queries = np.concatenate([vol, near]).astype(np.float32)
    return queries, _lookup(grid, queries).astype(np.float32)


class OTPairDataset:
    """
    Training pairs of the OT in-between dataset over the training split of a
    :class:`ShapeNetVecSetDataset` (whose items must be the first n_train shapes of
    otdata/shapes.json, in order). One epoch serves ``pairs_per_epoch`` pairs, taken as
    consecutive chunks of a fixed random permutation of all training pairs, so the run
    walks through all of them and every epoch sees as many shapes as a plain epoch with
    the same repeat would (2 per pair).

    Item: "surface" (2, pc, 3) and "queries" (2, Q, 3), "labels" (2, Q) for A and B;
    "mid_queries" (Q, 3), "mid_labels" (Q,) for M_t; "t" (scalar).
    """

    ot_pairs = True

    def __init__(
        self,
        shapes: ShapeNetVecSetDataset,
        otdata: Path | str,
        pairs_per_epoch: int,
        seed: int = 0,
        augment: bool = True,
        rotate: bool = False,
    ):
        if shapes.augment or shapes.sdf_dir is not None:
            raise ValueError("the endpoint dataset must serve plain, unaugmented items")
        self.shapes = shapes
        self.otdata = Path(otdata)
        index = np.load(self.otdata / "mid_index.npz")
        # 19 of 1.1M solves diverged (non-finite residual): their grids are garbage.
        train = np.flatnonzero((index["split"] == 0) & np.isfinite(index["resid"]))
        self.a = index["a"][train].astype(np.int64)
        self.b = index["b"][train].astype(np.int64)
        self.t = index["t"][train].astype(np.float32)
        self.start = index["offsets"][train]
        self.stop = index["offsets"][train + 1]
        rot_file = self.otdata / "pairs_rot.npz"
        self.ends_rot = None
        if rot_file.exists():
            pr = np.load(rot_file)
            if not (
                np.array_equal(pr["a"], index["a"])
                and np.array_equal(pr["b"], index["b"])
            ):
                raise ValueError("pairs_rot.npz disagrees with mid_index.npz")
            self.ends_rot = (
                pr["ra"][train],
                pr["rb"][train],
                pr["sa"][train],
                pr["sb"][train],
            )
        if max(self.a.max(), self.b.max()) >= len(shapes.items):
            raise ValueError("pairs reference shapes outside the endpoint dataset")
        self.pairs_per_epoch = pairs_per_epoch
        self.order = np.random.default_rng((seed, 99)).permutation(len(train))
        self.seed = seed
        self.augment = augment
        self.rotate = rotate
        self.num_vol_queries = shapes.num_vol_queries
        self.num_near_queries = shapes.num_near_queries
        # The rotated dataset shrinks endpoints into the unit ball and the shared rotation
        # plus the fill-the-cube rescale then pushes many uniform volume queries out of
        # the [-1, 1] cube. Draw VOL_OVERSAMPLE x as many and keep the in-cube ones.
        self.vol_oversample = 3 if self.ends_rot is not None else 1
        shapes.num_vol_queries = self.num_vol_queries * self.vol_oversample
        self.repeat = 1
        self.epoch = 0
        self._blobs = None  # memory map, opened lazily in each loader worker

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        self.shapes.set_epoch(epoch)

    def __len__(self) -> int:
        return self.pairs_per_epoch

    def _mid(self, pair: int) -> np.ndarray:
        if self._blobs is None:
            self._blobs = np.memmap(self.otdata / "mid.bin", np.uint8, mode="r")
        return decode_grid(np.asarray(self._blobs[self.start[pair] : self.stop[pair]]))

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        pair = int(
            self.order[(self.epoch * self.pairs_per_epoch + index) % len(self.order)]
        )
        rng = np.random.default_rng((self.seed, self.epoch, index, 7))
        n = len(self.shapes.items)
        # Distinct sample keys per side, so A and B never share a subsample draw.
        ends = [
            self.shapes[int(side) + n * (2 * index + k + 1)]
            for k, side in enumerate((self.a[pair], self.b[pair]))
        ]
        nv = self.num_vol_queries * self.vol_oversample
        mid_q, mid_l = grid_queries(self._mid(pair), rng, nv, self.num_near_queries)
        surface = np.stack([e["surface"] for e in ends])
        end_queries = np.stack([e["queries"] for e in ends])
        if self.ends_rot is not None:
            ra, rb, sa, sb = (x[pair] for x in self.ends_rot)
            for k, (rot, s) in enumerate(((ra, sa), (rb, sb))):
                surface[k] = (surface[k] * s) @ rot.T
                end_queries[k] = (end_queries[k] * s) @ rot.T
        queries = np.concatenate([end_queries, mid_q[None]])
        if self.augment:
            # AxisScaling shared by the three shapes: one set of factors, one
            # renormalization (by the larger endpoint), one jitter draw per surface.
            scaling = (rng.random(3) * 0.5 + 0.75).astype(np.float32)
            surface = surface * scaling
            queries = queries * scaling
            scale = np.float32(0.999999 / max(np.abs(surface).max(), 0.1))
            surface = surface * scale
            queries = queries * scale
        if self.rotate:
            # One rotation for all three about the cube centre, then one shared rescale
            # so the larger endpoint fills the cube again (as the cube transform does at
            # inference, rather than shrinking into the unit ball); OT commutes with both.
            rot = random_rotation(rng).astype(np.float32)
            surface = surface @ rot.T
            queries = queries @ rot.T
            scale = np.float32(0.999999 / max(np.abs(surface).max(), 0.1))
            surface = surface * scale
            queries = queries * scale
        labels = np.concatenate(
            [np.stack([e["labels"] for e in ends]), mid_l[None]]
        ).astype(np.float32)
        if self.vol_oversample > 1:
            # Per shape: the first num_vol_queries volume queries inside the cube (pad
            # with outside ones if too few), then all near-surface queries.
            inside = np.all(np.abs(queries[:, :nv]) <= 1.0, -1)
            keep = np.argsort(~inside, axis=1, kind="stable")[:, : self.num_vol_queries]
            queries = np.concatenate(
                [
                    np.take_along_axis(queries[:, :nv], keep[..., None], 1),
                    queries[:, nv:],
                ],
                1,
            )
            labels = np.concatenate(
                [np.take_along_axis(labels[:, :nv], keep, 1), labels[:, nv:]], 1
            )
        if self.augment:
            surface = surface + 0.005 * rng.standard_normal(surface.shape).astype(
                np.float32
            )
            surface = np.clip(surface, -1.0, 1.0)
        return {
            "surface": surface.astype(np.float32),
            "queries": queries[:2].astype(np.float32),
            "labels": labels[:2],
            "mid_queries": queries[2].astype(np.float32),
            "mid_labels": labels[2].astype(mid_l.dtype),
            "t": np.float32(self.t[pair]),
        }
