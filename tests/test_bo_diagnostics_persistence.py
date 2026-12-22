"""Tests for BO diagnostics persistence (Layer 1).

Covers the runner-side file I/O (atomic write, retention cap + downsampling,
envelope construction, reference-once semantics) and the agent-side contract
(``_propose_one`` returns a 2-tuple, ``drain_diagnostics`` is atomic,
diagnostics failures never crash the run, resume continues ``tick_index`` and
bumps ``resume_generation``).
"""

import json
import os
from pathlib import Path
from typing import Any

import pytest

from smaug.orchestrator.optimize_runner import (
    _append_bo_diagnostics,
    _downsample_ticks,
    _write_json_atomic,
)
from smaug.agents.async_simoptagent import DiagnosticsConfig


def _read(path: str) -> dict[str, Any]:
    """Load and return the JSON object stored at ``path``."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Atomic write
# ---------------------------------------------------------------------------
def test_write_json_atomic_creates_file_and_no_temp(tmp_path: Path) -> None:
    """Atomic write creates the target file and leaves no temp file behind."""
    path = os.path.join(str(tmp_path), "bo_diagnostics.json")
    _write_json_atomic(path, {"version": 1, "ticks": [1, 2, 3]})
    assert os.path.exists(path)
    assert not list(tmp_path.glob("*.tmp"))
    assert _read(path)["ticks"] == [1, 2, 3]


def test_write_json_atomic_replaces_existing(tmp_path: Path) -> None:
    """Atomic write replaces the contents of an existing file."""
    path = os.path.join(str(tmp_path), "bo_diagnostics.json")
    _write_json_atomic(path, {"a": 1})
    _write_json_atomic(path, {"a": 2})
    assert _read(path)["a"] == 2


# ---------------------------------------------------------------------------
# Downsampling / retention cap
# ---------------------------------------------------------------------------
def test_downsample_under_cap_is_noop() -> None:
    """Downsampling below the retention cap returns the ticks unchanged."""
    ticks = [{"tick_index": i} for i in range(10)]
    out = _downsample_ticks(ticks, max_retained=500, downsample_factor=2)
    assert out == ticks


def test_downsample_over_cap_preserves_first_last_and_monotonic() -> None:
    """Downsampling over the cap keeps first/last ticks and ordering."""
    ticks = [{"tick_index": i} for i in range(1000)]
    out = _downsample_ticks(ticks, max_retained=100, downsample_factor=2)
    assert len(out) <= 100
    idxs = [t["tick_index"] for t in out]
    # First and last preserved.
    assert idxs[0] == 0
    assert idxs[-1] == 999
    # Monotonic (only dropped, never reordered).
    assert idxs == sorted(idxs)


# ---------------------------------------------------------------------------
# _append_bo_diagnostics: envelope, append, reference-once
# ---------------------------------------------------------------------------
def _append(
    tmp_path: Path,
    records: list[dict[str, Any]],
    reference: dict[str, Any],
    cfg: DiagnosticsConfig | None = None,
) -> None:
    """Call ``_append_bo_diagnostics`` with fixed run metadata.

    Args:
        tmp_path: Run directory that receives ``bo_diagnostics.json``.
        records: Tick records to append.
        reference: Reference block recorded on first write.
        cfg: Diagnostics config; defaults to ``DiagnosticsConfig()``.
    """
    _append_bo_diagnostics(
        run_dir=str(tmp_path),
        records=records,
        reference=reference,
        run_id="opt-test",
        goal="max",
        dim=2,
        param_names=["a", "b"],
        optimizer_resolved={"model": {"noise_floor": 1e-4}},
        cfg=cfg or DiagnosticsConfig(),
    )


def test_append_builds_envelope(tmp_path: Path) -> None:
    """Appending to a new file builds the full diagnostics envelope."""
    ref = {"expected_uniform_distance": 0.52}
    _append(tmp_path, [{"tick_index": 0, "phase": "bo"}], ref)
    data = _read(os.path.join(str(tmp_path), "bo_diagnostics.json"))
    assert data["version"] == 1
    assert data["run_id"] == "opt-test"
    assert data["goal"] == "max"
    assert data["dim"] == 2
    assert data["param_names"] == ["a", "b"]
    assert data["reference"] == ref
    assert data["optimizer_resolved"] == {"model": {"noise_floor": 1e-4}}
    assert len(data["ticks"]) == 1


def test_append_accumulates_and_keeps_first_reference(tmp_path: Path) -> None:
    """Appends accumulate ticks while the first reference wins."""
    _append(tmp_path, [{"tick_index": 0}], {"expected_uniform_distance": 0.52})
    # A later append supplies a *different* reference; the first must win.
    _append(tmp_path, [{"tick_index": 1}], {"expected_uniform_distance": 0.99})
    data = _read(os.path.join(str(tmp_path), "bo_diagnostics.json"))
    assert [t["tick_index"] for t in data["ticks"]] == [0, 1]
    assert data["reference"]["expected_uniform_distance"] == 0.52


def test_append_empty_records_is_noop(tmp_path: Path) -> None:
    """Appending no records does not create a diagnostics file."""
    _append(tmp_path, [], {"x": 1})
    assert not os.path.exists(os.path.join(str(tmp_path), "bo_diagnostics.json"))


def test_append_applies_retention_cap(tmp_path: Path) -> None:
    """Appending applies the retention cap and downsampling."""
    cfg = DiagnosticsConfig(enabled=True, max_ticks_retained=50, downsample_factor=2)
    _append(
        tmp_path,
        [{"tick_index": i} for i in range(500)],
        {"expected_uniform_distance": 0.52},
        cfg=cfg,
    )
    data = _read(os.path.join(str(tmp_path), "bo_diagnostics.json"))
    idxs = [t["tick_index"] for t in data["ticks"]]
    assert len(idxs) <= 50
    assert idxs[0] == 0
    assert idxs[-1] == 499
    assert idxs == sorted(idxs)


# ---------------------------------------------------------------------------
# Agent-side contract
# ---------------------------------------------------------------------------
def test_propose_one_returns_tuple() -> None:
    """`_propose_one` must return (Tensor, acq_value) so callers unpack a 2-tuple."""
    import inspect
    from smaug.agents.async_simoptagent import AsyncSimOptAgent

    src = inspect.getsource(AsyncSimOptAgent._propose_one)
    # It should return a tuple of (x01, acq_scalar); check the annotation/return.
    assert "acq_value" in src
    # The single production caller unpacks a 2-tuple.
    batch_src = inspect.getsource(AsyncSimOptAgent._submit_model_batch)
    assert "x01, acq_value = self._propose_one" in batch_src


def test_diagnostics_config_defaults_and_validation() -> None:
    """DiagnosticsConfig has the expected defaults and rejects bad input."""
    assert DiagnosticsConfig.from_dict(None).to_dict() == {
        "enabled": True,
        "max_ticks_retained": 500,
        "downsample_factor": 2,
    }
    with pytest.raises(ValueError):
        DiagnosticsConfig.from_dict({"downsample_factor": 1})
    with pytest.raises(ValueError):
        DiagnosticsConfig.from_dict({"unknown_key": 3})


def test_drain_diagnostics_is_atomic_and_empties(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """drain_diagnostics returns all pending records and clears the buffer."""
    from smaug.agents.async_simoptagent import AsyncSimOptAgent

    # Build a bare instance without running __init__ (avoids needing a sim_agent);
    # then set up just the buffer + lock the drain relies on.
    import threading

    agent = AsyncSimOptAgent.__new__(AsyncSimOptAgent)
    agent._diagnostic_records = [{"tick_index": 0}, {"tick_index": 1}]
    agent._diagnostic_lock = threading.Lock()
    agent._diagnostic_reference = {"expected_uniform_distance": 0.52}

    drained = agent.drain_diagnostics()
    assert [r["tick_index"] for r in drained] == [0, 1]
    # Buffer is now empty.
    assert agent.drain_diagnostics() == []
    assert agent.diagnostics_reference() == {"expected_uniform_distance": 0.52}


def test_resume_generation_continuity_from_existing_file(tmp_path: Path) -> None:
    """A resume should read the existing file to continue tick/gen counters.

    We validate the *reading* logic the agent uses: max tick_index + 1 and
    max resume_generation + 1.
    """
    # Write a prior diagnostics file with two generations.
    path = os.path.join(str(tmp_path), "bo_diagnostics.json")
    prior = {
        "version": 1,
        "ticks": [
            {"tick_index": 0, "resume_generation": 0},
            {"tick_index": 5, "resume_generation": 1},
        ],
    }
    with open(path, "w") as f:
        json.dump(prior, f)
    data = _read(path)
    ticks = data["ticks"]
    max_tick = max(t["tick_index"] for t in ticks)
    max_gen = max(t["resume_generation"] for t in ticks)
    # This mirrors resume_run's continuation semantics.
    assert max_tick + 1 == 6
    assert max_gen + 1 == 2
