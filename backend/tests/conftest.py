import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def state():
    """The synthetic-preview app state. Shared by test_preview.py and test_deploy.py."""
    if not (ROOT / "data/network/model/network_meta.json").exists():
        pytest.skip("run notebook 01 or scripts/fit_network.py first")
    from hyperonco.preview.state import build_state
    return build_state(ROOT)
