import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scorer import load_cases  # noqa: E402


@pytest.fixture(scope="session")
def cases():
    return load_cases()
