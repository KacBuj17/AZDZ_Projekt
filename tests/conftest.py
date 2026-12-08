import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sources"))


@pytest.fixture(scope="session")
def spark():
    from azdz.spark import get_spark

    return get_spark("tests", driver_memory="2g")
