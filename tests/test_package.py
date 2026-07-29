from importlib import import_module


def test_package_imports() -> None:
    package = import_module("churn_retention")
    assert package.__version__ == "0.1.0"
