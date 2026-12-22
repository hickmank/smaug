# Plan: atomic writes for run-state JSON files

## Problem

GitHub CI on PR #6 (which only adds `.gitlab-ci.yml`) failed one test:
`tests/test_e2e_toy_cli.py::test_resume_after_user_stop_runs_new_trials`. It
read `job_registry.json` (`tests/test_e2e_toy_cli.py:336`) and got an empty
string, so `json.load` raised `JSONDecodeError`.

The run-state files are written by truncating the file in place, then dumping
the JSON:
- `AsyncSimAgent._save_job_registry` (`src/smaug/agents/async_simagent.py:541`)
  writes `job_registry.json`;
- `_write_json` (`src/smaug/orchestrator/optimize_runner.py:133`) writes
  `status.json`, `run_spec.json` and `toolpack.resolved.json`.

Between the truncate and the end of the dump, a reader sees an empty or partial
file. The registry's `_state_lock` orders writers inside one process, but not
readers: the test, `smaug status`, `smaug diagnose`, or a resume in another
process.

**This also matters outside tests.** A kill during the write (a walltime
`SIGTERM`, `scancel`, an out-of-memory kill) leaves a truncated
`job_registry.json`. `resume_run` then fails with "malformed JSON"
(`async_simoptagent.py:1915`), and the run can't be resumed.

**Why it shows up on CI:** the log shows a subagent job monitor that started
just before the run finished, and was only cancelled at test teardown. So it
was probably still saving the registry when the test read it. That's an
inference from the log; I haven't confirmed it.

## Fix

1. **A shared helper,** `write_json_atomic(path, data, *, fsync=False)` in
   `src/smaug/agents/utils.py`. It writes a sibling temp file, then replaces the
   target with `os.replace`. A reader sees either the old file or the new one,
   never a partial one, and a kill mid-write leaves the old file intact.
   - The temp name is unique per call (`<path>.<uuid>.tmp`, opened with mode
     `"x"`), so two writers can never share a temp file. (Changed while
     implementing: `tempfile.mkstemp` creates owner-only files, which would
     narrow the permissions of group-shared run directories.)
   - An fsync error is ignored, as the old diagnostics writer did.
   - On error the temp file is removed and the exception re-raised. Callers
     keep their current error policy: the registry logs a warning, and
     `_write_json` swallows errors.
   - `fsync` is optional. Without it, the file is already safe against a
     process kill, which is the realistic case. The registry is rewritten on
     every status change, so it skips fsync, which would be slow on parallel
     file systems. `bo_diagnostics.json` keeps its current fsync.
2. **`_save_job_registry`** calls the helper, still under `_state_lock`.
3. **In `optimize_runner.py`,** `_write_json` and `_write_json_atomic` call the
   helper, keeping their current behavior and error handling. `_write_json`
   becomes atomic; `_write_json_atomic` keeps fsync and is otherwise
   unchanged.

## Tests

- In a new `tests/test_atomic_write.py`, for the helper:
  - It writes the data, and leaves no temp file behind.
  - If serialization fails partway (a value `json` can't encode, after part of
    the output is written), the original file is unchanged and no temp file
    remains.
- `_save_job_registry`: if the dump fails, the previous registry stays loadable.
- The existing suite, including the e2e test that failed, runs repeatedly to
  check for flakes (run in a loop locally).

## Verification

- Full `pytest` and `ruff check`, `--preview` and `format --check` in
  `smaug_public/.venv`.
- **Not reproducible on demand:** the race needs exact timing. The new tests
  check the property (no partial file is ever visible) directly, instead of
  trying to hit the race.

## Branch and PR #6

- This goes on a **new branch** off `main` (for example `atomic_state_writes`),
  not on `glab_ci`.
- PR #6 is unaffected by the bug. Re-running its failed job should pass.

## Out of scope (noted)

- Why a job monitor outlives `configs.submit()`. Atomic writes make it
  harmless, but a monitor still running after the run ends may be worth a
  separate look.
- The other `open(..., "w")` writers in `cli.py` (sbatch scripts, job ID files,
  `stop.flag`) are written once and read later, not raced.
