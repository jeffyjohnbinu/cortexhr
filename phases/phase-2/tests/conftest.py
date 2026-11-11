"""Shared test setup.

The API tests do not use the models/ folder that ships with the project. Saved models are only valid for the
pandas / numpy / scikit-learn versions that wrote them, so these tests save a fresh copy with the versions installed
on THIS machine (about 10 seconds, once per test run) and point the API at it. That way `python -m pytest -q` passes on
any machine, and the shipped models/ folder can never make a test fail.
"""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def fresh_models(tmp_path_factory):
    import export_models

    out = tmp_path_factory.mktemp("models_for_this_machine")
    export_models.main(out)
    old = os.environ.get("CORTEXHR_MODELS_DIR")
    os.environ["CORTEXHR_MODELS_DIR"] = str(out)
    yield out
    if old is None:
        os.environ.pop("CORTEXHR_MODELS_DIR", None)
    else:
        os.environ["CORTEXHR_MODELS_DIR"] = old
