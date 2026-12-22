"""Tests for ``smaug.agents.utils.write_json_atomic``.

Run-state files (``job_registry.json``, ``status.json``) are read by other
processes while a run rewrites them, so a write must never expose a partial
file, and a failed write must leave the previous file intact.
"""

import json
import os
from pathlib import Path

import pytest

from smaug.agents.utils import write_json_atomic


def test_writes_data_and_leaves_no_temp_file(tmp_path: Path) -> None:
    """The target holds the data, and no temp file remains."""
    target = tmp_path / "state.json"
    write_json_atomic(str(target), {"a": [1, 2, 3]})
    assert json.loads(target.read_text(encoding="utf-8")) == {"a": [1, 2, 3]}
    assert not list(tmp_path.glob("*.tmp"))


def test_replaces_existing_file(tmp_path: Path) -> None:
    """A second write replaces the first."""
    target = tmp_path / "state.json"
    write_json_atomic(str(target), {"v": 1})
    write_json_atomic(str(target), {"v": 2})
    assert json.loads(target.read_text(encoding="utf-8")) == {"v": 2}


def test_failure_mid_write_keeps_original(tmp_path: Path) -> None:
    """A serialization error after partial output leaves the old file intact.

    ``json.dump`` streams to the file, so the long list is written before the
    unencodable value raises. With an in-place write, the target would now be
    truncated.
    """
    target = tmp_path / "state.json"
    target.write_text('{"old": true}', encoding="utf-8")
    with pytest.raises(TypeError):
        write_json_atomic(str(target), {"a": list(range(10_000)), "z": object()})
    assert json.loads(target.read_text(encoding="utf-8")) == {"old": True}
    assert not list(tmp_path.glob("*.tmp"))


def test_file_mode_matches_a_normal_write(tmp_path: Path) -> None:
    """The result gets the usual umask permissions, not owner-only ones.

    Run directories can be shared by a group, so the writer must not narrow
    the mode the way ``tempfile.mkstemp`` (0600) would.
    """
    reference = tmp_path / "reference.json"
    reference.write_text("{}", encoding="utf-8")
    target = tmp_path / "state.json"
    write_json_atomic(str(target), {})
    assert os.stat(target).st_mode == os.stat(reference).st_mode


def test_fsync_option_writes_data(tmp_path: Path) -> None:
    """With ``fsync=True`` the data is written the same way."""
    target = tmp_path / "state.json"
    write_json_atomic(str(target), {"ok": 1}, fsync=True)
    assert json.loads(target.read_text(encoding="utf-8")) == {"ok": 1}
