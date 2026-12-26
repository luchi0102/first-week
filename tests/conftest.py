from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from customer_service.config import Settings  # noqa: E402


@pytest.fixture()
def settings() -> Settings:
    return Settings.from_env()
