from __future__ import annotations

from pathlib import Path

import pytest

from pmt.adapters import WaymoAdapter


def test_missing_adapter_refuses_proxy_data(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="No synthetic replacement"):
        WaymoAdapter(tmp_path).validate()
