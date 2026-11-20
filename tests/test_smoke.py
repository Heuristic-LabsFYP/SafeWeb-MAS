import importlib

import pytest

import safeweb_mas

SUBPACKAGES = ["agents", "skills", "safety", "decisionkeeper", "env", "eval", "schema"]


def test_version():
    assert safeweb_mas.__version__


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_imports(name):
    importlib.import_module(f"safeweb_mas.{name}")
