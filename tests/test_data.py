from __future__ import annotations

from pmt.data import FEATURE_NAMES, aggregate_category


def test_feature_schema_width() -> None:
    assert len(FEATURE_NAMES) == 18
    assert len(set(FEATURE_NAMES)) == len(FEATURE_NAMES)


def test_category_aggregation() -> None:
    assert aggregate_category("vehicle.car") == "car"
    assert aggregate_category("human.pedestrian.adult") == "pedestrian"
    assert aggregate_category("movable_object.barrier") is None
