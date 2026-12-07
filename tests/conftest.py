import shutil
from pathlib import Path

import pytest


@pytest.fixture
def build_tmp(request) -> Path:
    """Fresh scratch directory under build/test_tmp/ (never /tmp)."""
    path = Path("build/test_tmp") / request.node.name
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True)
    return path
