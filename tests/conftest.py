from __future__ import annotations

import os
from pathlib import Path

import pytest

from desktop.runtime_paths import get_host_default_user_data_dir, get_user_data_dir


def _snapshot_file(path: Path) -> tuple[bool, int | None, int | None]:
    if not path.exists():
        return (False, None, None)
    st = path.stat()
    return (True, int(st.st_size), int(st.st_mtime_ns))


@pytest.fixture(autouse=True)
def _isolate_surfaceforge_user_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Force every test onto an isolated SURFACEFORGE_USER_DATA_DIR and fail if host AppData changes."""
    host_dir = get_host_default_user_data_dir().resolve()
    autosave_path = host_dir / "autosave.sfproj.json"
    diag_path = host_dir / "diagnostics" / "last_geometry_gate_diagnostic.json"
    autosave_before = _snapshot_file(autosave_path)
    diag_before = _snapshot_file(diag_path)

    isolated_dir = (tmp_path / "_pytest_userdata").resolve()
    isolated_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("SURFACEFORGE_USER_DATA_DIR", str(isolated_dir))
    monkeypatch.delenv("SURFACEFORGE_ALLOW_REAL_APPDATA_IN_TESTS", raising=False)

    yield isolated_dir

    # Verify active user data dir (when still allowed) did not point at the real host AppData dir.
    if os.environ.get("SURFACEFORGE_USER_DATA_DIR", "").strip():
        active = get_user_data_dir().resolve()
        assert active != host_dir, f"Test accessed real host SurfaceForge AppData dir: {active}"

    autosave_after = _snapshot_file(autosave_path)
    diag_after = _snapshot_file(diag_path)
    assert autosave_after == autosave_before, (
        f"Host autosave.sfproj.json was modified during test! before={autosave_before}, after={autosave_after}"
    )
    assert diag_after == diag_before, (
        f"Host last_geometry_gate_diagnostic.json was modified during test! before={diag_before}, after={diag_after}"
    )
