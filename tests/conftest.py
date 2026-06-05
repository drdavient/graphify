from __future__ import annotations

import tempfile
from typing import Any
import shutil

import pytest

_ANALYZE_WARNING_FILTERS = (
    "ignore:Tensorflow not installed; ParametricUMAP will be unavailable:ImportWarning:umap",
    "ignore:Please import `random` from the `scipy\\.sparse` namespace.*:"
    "DeprecationWarning:hyppo\\.independence\\.hhg",
    "ignore:The keyword argument 'nopython=False' was supplied.*:Warning:numba\\.core\\.decorators",
)


def _can_create_symlink() -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        from pathlib import Path

        root = Path(tmp)
        target = root / "target.txt"
        link = root / "link.txt"
        target.write_text("x", encoding="utf-8")
        try:
            link.symlink_to(target)
        except (OSError, NotImplementedError):
            return False
        return link.is_symlink()


def pytest_collection_modifyitems(items: list[Any]) -> None:
    symlink_supported = _can_create_symlink()
    symlink_skip = pytest.mark.skip(reason="filesystem does not support symlinks")
    shell_skip = pytest.mark.skip(reason="POSIX sh is not available")
    symlink_tests = {
        "test_detect_explicit_false_overrides_auto_detect",
    }
    for item in items:
        if not symlink_supported and ("symlink" in item.name or item.name in symlink_tests):
            item.add_marker(symlink_skip)
        if item.path.name == "test_read_hook.py" and shutil.which("sh") is None:
            item.add_marker(shell_skip)
        if item.path.name == "test_analyze.py":
            for warning_filter in _ANALYZE_WARNING_FILTERS:
                item.add_marker(pytest.mark.filterwarnings(warning_filter))
