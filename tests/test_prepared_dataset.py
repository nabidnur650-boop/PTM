from __future__ import annotations

from pathlib import Path

import pytest

from pmt.data import ShardedTrajectoryDataset, verify_processed_dataset


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed/trajectories"


@pytest.mark.skipif(not (PROCESSED / "manifest.json").exists(), reason="official data not installed")
def test_prepared_dataset_is_valid_and_scene_disjoint() -> None:
    verification = verify_processed_dataset(PROCESSED)
    assert verification["valid"]
    manifest = verification["manifest"]
    train = set(manifest["scene_splits"]["train"])
    val = set(manifest["scene_splits"]["val"])
    test = set(manifest["scene_splits"]["test"])
    assert train.isdisjoint(val | test)
    assert val.isdisjoint(test)
    for split in ("train", "val", "test"):
        dataset = ShardedTrajectoryDataset(PROCESSED, split)
        item = dataset[0]
        assert item["history"].shape == (5, 18)
        assert item["future"].shape == (12, 2)
        assert item["baseline"].shape == (12, 2)
