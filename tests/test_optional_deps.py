import importlib
import subprocess
import sys

import pytest


def test_core_imports_do_not_load_matplotlib():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import probcast, probcast.metrics, "
                "probcast.diagnostics; "
                "assert 'matplotlib' not in sys.modules"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


def test_plot_import_explains_how_to_install_matplotlib(monkeypatch):
    for module_name in tuple(sys.modules):
        if module_name == "probcast.plot" or module_name.startswith("probcast.plot."):
            monkeypatch.delitem(sys.modules, module_name, raising=False)

    monkeypatch.setitem(sys.modules, "matplotlib", None)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)

    with pytest.raises(ImportError, match=r"probcast\[plot\]"):
        importlib.import_module("probcast.plot")
