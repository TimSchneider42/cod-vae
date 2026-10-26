import zlib

import numpy as np
import pytest

from cod_vae.training import OTPairDataset, ShapeNetVecSetDataset, TrainingConfig
from cod_vae.training.otpairs import decode_grid, grid_queries

from test_vecset import vecset_root  # noqa: F401

R = 128


def _ball_grid(radius: float) -> np.ndarray:
    """An occupancy grid of the ball of that radius around the cube centre."""
    centers = -1 + (np.arange(R) + 0.5) * 2 / R
    r2 = (
        centers[:, None, None] ** 2
        + centers[None, :, None] ** 2
        + centers[None, None, :] ** 2
    )
    return r2 <= radius**2


@pytest.fixture
def otdata(tmp_path):
    """Two pairs over the four synthetic shapes, their in-betweens two balls."""
    out = tmp_path / "otdata"
    out.mkdir()
    blobs, offsets = [], [0]
    for radius in (0.4, 0.7):
        blob = zlib.compress(np.packbits(_ball_grid(radius).ravel()).tobytes())
        blobs.append(np.frombuffer(blob, np.uint8))
        offsets.append(offsets[-1] + len(blob))
    (out / "mid.bin").write_bytes(b"".join(b.tobytes() for b in blobs))
    np.savez(
        out / "mid_index.npz",
        a=np.array([0, 2]),
        b=np.array([1, 3]),
        t=np.array([0.25, 0.75], np.float32),
        split=np.array([0, 0]),
        resid=np.array([1e-6, 1e-6]),
        offsets=np.array(offsets, np.int64),
    )
    return out


def _endpoints(root, **kwargs):
    dataset = ShapeNetVecSetDataset(
        root,
        split="train",
        pc_size=128,
        num_vol_queries=64,
        num_near_queries=64,
        augment=False,
        **kwargs,
    )
    return dataset


def test_grid_queries_label_the_grid():
    grid = _ball_grid(0.5)
    queries, labels = grid_queries(grid, np.random.default_rng(0), 256, 256)
    assert queries.shape == (512, 3) and labels.shape == (512,)
    index = np.clip(np.floor((queries + 1) * (R / 2)).astype(int), 0, R - 1)
    assert (labels == grid[index[:, 0], index[:, 1], index[:, 2]]).all()
    # The near-surface half sits around the ball's surface, the volume half does not.
    radius = np.linalg.norm(queries, axis=-1)
    assert np.abs(radius[256:] - 0.5).mean() < np.abs(radius[:256] - 0.5).mean()


def test_otpairs_item(vecset_root, otdata):  # noqa: F811
    dataset = OTPairDataset(_endpoints(vecset_root), otdata, pairs_per_epoch=2, seed=0)
    assert len(dataset) == 2 and dataset.ot_pairs
    item = dataset[0]
    assert item["surface"].shape == (2, 128, 3)
    assert item["queries"].shape == (2, 128, 3) and item["labels"].shape == (2, 128)
    assert item["mid_queries"].shape == (128, 3) and item["mid_labels"].shape == (128,)
    assert item["t"] in (np.float32(0.25), np.float32(0.75))


def test_otpairs_rejects_augmented_endpoints(vecset_root, otdata):  # noqa: F811
    endpoints = _endpoints(vecset_root)
    endpoints.augment = True
    with pytest.raises(ValueError, match="unaugmented"):
        OTPairDataset(endpoints, otdata, pairs_per_epoch=2)


def test_otpairs_shares_one_rotation(vecset_root, otdata):  # noqa: F811
    """One rotation (and rescale) for all three shapes, so they stay comparable."""
    plain = OTPairDataset(
        _endpoints(vecset_root), otdata, pairs_per_epoch=2, seed=0, augment=False
    )[0]
    rotated = OTPairDataset(
        _endpoints(vecset_root),
        otdata,
        pairs_per_epoch=2,
        seed=0,
        augment=False,
        rotate=True,
    )[0]
    keys = ("surface", "queries", "mid_queries")
    before = np.concatenate([plain[key].reshape(-1, 3) for key in keys])
    after = np.concatenate([rotated[key].reshape(-1, 3) for key in keys])
    assert not np.allclose(before, after)
    # One scaled rotation explains every point of every shape at once.
    transform, *_ = np.linalg.lstsq(before, after, rcond=None)
    np.testing.assert_allclose(before @ transform, after, atol=1e-5)
    scale = np.sqrt(np.trace(transform.T @ transform) / 3)
    np.testing.assert_allclose(transform.T @ transform / scale**2, np.eye(3), atol=1e-5)
    # Labels only move with their points, so the in-between's are unchanged.
    np.testing.assert_array_equal(plain["mid_labels"], rotated["mid_labels"])


def test_ot_coeff_needs_pair_data(vecset_root, otdata, tiny_config):  # noqa: F811
    pytest.importorskip("torch")
    from cod_vae.torch.training import train

    config = TrainingConfig(stage=1, epochs=1, batch_size=2, ot_coeff=1.0)
    with pytest.raises(ValueError, match="ot_coeff"):
        train(tiny_config, config, _endpoints(vecset_root), device="cpu")


def test_ot_pair_training_step(vecset_root, otdata, tiny_config):  # noqa: F811
    """One epoch of each stage on OT pairs: the in-between term reaches the loss."""
    pytest.importorskip("torch")
    from cod_vae.torch.training import train

    dataset = OTPairDataset(_endpoints(vecset_root), otdata, pairs_per_epoch=2, seed=0)
    dataset.items = dataset.shapes.items
    params = None
    for stage in (1, 2):
        config = TrainingConfig(
            stage=stage, epochs=1, batch_size=2, ot_coeff=1.0, log_every=1
        )
        params = train(tiny_config, config, dataset, params=params, device="cpu")
    assert params and all(np.isfinite(value).all() for value in params.values())
