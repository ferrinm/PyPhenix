"""Tests for the CI helper that re-runs dropped GitHub Actions jobs.

The helper lives in `.github/scripts/`, which is not an importable package,
so it is loaded by path.
"""

import importlib.util
import json
from pathlib import Path

import pytest

_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / ".github"
    / "scripts"
    / "rerun_dropped_jobs.py"
)


def _load_helper():
    spec = importlib.util.spec_from_file_location(
        "rerun_dropped_jobs", _SCRIPT
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


helper = _load_helper()
should_rerun = helper.should_rerun


def _job(name, conclusion, *, steps=1, runner_name="GitHub Actions 1"):
    """Build a job in the shape the GitHub jobs API returns."""
    return {
        "name": name,
        "conclusion": conclusion,
        "steps": [{"name": f"step {i}"} for i in range(steps)],
        "runner_name": runner_name,
    }


def _dropped_job(name):
    """A job the queue dropped: cancelled, no steps, no runner."""
    return _job(name, "cancelled", steps=0, runner_name=None)


def test_rerun_when_the_only_failure_is_a_dropped_job():
    jobs = [
        _job("ubuntu-latest py3.10", "success"),
        _job("windows-latest py3.10", "success"),
        _dropped_job("macos-latest py3.12"),
    ]

    assert should_rerun(jobs, run_attempt=1) is True


def test_no_rerun_when_a_real_test_failure_sits_beside_a_dropped_job():
    jobs = [
        _job("ubuntu-latest py3.10", "failure"),
        _dropped_job("macos-latest py3.12"),
    ]

    assert should_rerun(jobs, run_attempt=1) is False


@pytest.mark.parametrize(
    ("run_attempt", "expected"),
    [(1, True), (2, True), (3, False), (4, False)],
)
def test_the_attempt_cap_stops_an_endless_rerun(run_attempt, expected):
    """A drop that repeats must not re-run for ever.

    The cap allows two automatic re-runs. The third attempt stays red.
    """
    jobs = [_dropped_job("macos-latest py3.12")]

    assert should_rerun(jobs, run_attempt=run_attempt) is expected


def test_no_rerun_when_no_job_failed():
    """A run can fail for a reason the jobs list does not show.

    Without this rule the helper re-runs a run that has nothing to re-run.
    """
    jobs = [
        _job("ubuntu-latest py3.10", "success"),
        _job("deploy", "skipped", steps=0, runner_name=None),
    ]

    assert should_rerun(jobs, run_attempt=1) is False


@pytest.mark.parametrize(
    ("job", "reason"),
    [
        (
            _job("macos-latest py3.12", "cancelled"),
            "a runner ran steps, so a human or a concurrency rule cancelled it",
        ),
        (
            _job("macos-latest py3.12", "cancelled", steps=0),
            "a runner was assigned, so the queue did not drop it",
        ),
        (
            _job(
                "macos-latest py3.12", "timed_out", steps=0, runner_name=None
            ),
            "a timeout is not a drop",
        ),
        (
            _job("macos-latest py3.12", "failure", steps=0, runner_name=None),
            "a failure is not a drop",
        ),
    ],
)
def test_no_rerun_for_a_failure_that_is_not_a_dropped_job(job, reason):
    assert should_rerun([job], run_attempt=1) is False, reason


def _run_main(tmp_path, monkeypatch, jobs, run_attempt, total_count=None):
    """Run the command-line entry point.

    Return the exit code and the text written to GITHUB_OUTPUT.
    """
    jobs_file = tmp_path / "jobs.json"
    # The GitHub jobs API wraps the list in an envelope.
    if total_count is None:
        total_count = len(jobs)
    jobs_file.write_text(
        json.dumps({"total_count": total_count, "jobs": jobs})
    )
    output_file = tmp_path / "github_output.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output_file))

    exit_code = helper.main(
        [
            "--jobs",
            str(jobs_file),
            "--run-attempt",
            str(run_attempt),
        ]
    )

    return exit_code, output_file.read_text()


def test_main_reports_a_rerun_for_a_dropped_job(tmp_path, monkeypatch):
    exit_code, output = _run_main(
        tmp_path,
        monkeypatch,
        [
            _job("ubuntu-latest py3.10", "success"),
            _dropped_job("macos-latest py3.12"),
        ],
        run_attempt=1,
    )

    assert exit_code == 0
    assert "rerun=true" in output


def test_main_refuses_a_truncated_jobs_list(tmp_path, monkeypatch):
    """The workflow reads one page of the jobs API.

    If the page holds fewer jobs than the run has, a real failure can sit on
    a page the helper never read. Refuse rather than decide from part of it.
    """
    exit_code, output = _run_main(
        tmp_path,
        monkeypatch,
        [_dropped_job("macos-latest py3.12")],
        run_attempt=1,
        total_count=120,
    )

    assert exit_code == 0
    assert "rerun=false" in output


def test_main_reports_no_rerun_for_a_real_failure(tmp_path, monkeypatch):
    exit_code, output = _run_main(
        tmp_path,
        monkeypatch,
        [
            _job("ubuntu-latest py3.10", "failure"),
            _dropped_job("macos-latest py3.12"),
        ],
        run_attempt=1,
    )

    assert exit_code == 0
    assert "rerun=false" in output


def test_main_names_the_dropped_jobs_in_the_log(tmp_path, monkeypatch, capsys):
    """A contributor must be able to see why a re-run started.

    A dropped job writes no log of its own, so this line is the only record.
    """
    _run_main(
        tmp_path,
        monkeypatch,
        [
            _job("ubuntu-latest py3.10", "success"),
            _dropped_job("macos-latest py3.12"),
        ],
        run_attempt=1,
    )

    assert "macos-latest py3.12" in capsys.readouterr().out
