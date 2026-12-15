"""Decide whether a failed workflow run lost a job to the queue.

GitHub sometimes never assigns a runner to a queued job. The job holds no
runner, runs no step, and ends about 15 minutes after it enters the queue
with the conclusion `cancelled`. A cancelled job marks the whole run as
`failure`, so `main` reads red when every test that ran passed.

This helper tells the caller whether a re-run is the correct answer.
"""

import argparse
import json
import os
import sys

# The highest attempt number this helper will act on. Attempt 1 and attempt 2
# can start a re-run, so a run gets at most two automatic re-runs.
MAX_ATTEMPTS = 3

# Conclusions that do not make a run fail. Any other conclusion counts as a
# failure. An unknown conclusion is therefore never treated as dropped, which
# keeps the run red.
_PASSING_CONCLUSIONS = frozenset({"success", "skipped", "neutral", None})


def is_dropped(job):
    """Return True if the queue dropped this job before a runner started it."""
    return (
        job.get("conclusion") == "cancelled"
        and not job.get("steps")
        and not job.get("runner_name")
    )


def partition_failures(jobs):
    """Split the failing jobs in two.

    Return the dropped jobs and the real failures, in that order.
    """
    dropped = []
    real_failures = []
    for job in jobs:
        if job.get("conclusion") in _PASSING_CONCLUSIONS:
            continue
        if is_dropped(job):
            dropped.append(job)
        else:
            real_failures.append(job)
    return dropped, real_failures


def should_rerun(jobs, run_attempt):
    """Return True if every failure in `jobs` is a dropped job.

    The cap on `run_attempt` stops a repeated drop from looping for ever.
    """
    if run_attempt >= MAX_ATTEMPTS:
        return False
    dropped, real_failures = partition_failures(jobs)
    return bool(dropped) and not real_failures


def _read_jobs(path):
    """Read a response of the GitHub jobs API from disk.

    Return the jobs and the count the API says the run has. The caller
    compares the two, because one page can hold fewer jobs than the run has.
    """
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload["jobs"], payload["total_count"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--jobs",
        required=True,
        help="Path to the JSON response of the GitHub jobs API.",
    )
    parser.add_argument(
        "--run-attempt",
        required=True,
        type=int,
        help="The attempt number of the workflow run.",
    )
    args = parser.parse_args(argv)

    jobs, total_count = _read_jobs(args.jobs)
    complete = len(jobs) == total_count
    rerun = complete and should_rerun(jobs, args.run_attempt)

    if not complete:
        print(
            f"The jobs list is short: {len(jobs)} of {total_count}. "
            "A failure can sit on a page this helper did not read."
        )

    dropped, real_failures = partition_failures(jobs)
    print(f"Attempt {args.run_attempt} of {MAX_ATTEMPTS}.")
    print(f"Dropped jobs: {_names(dropped)}")
    print(f"Other failed jobs: {_names(real_failures)}")
    print(f"Re-run: {rerun}")

    output_path = os.environ.get("GITHUB_OUTPUT")
    if output_path:
        with open(output_path, "a", encoding="utf-8") as handle:
            handle.write(f"rerun={'true' if rerun else 'false'}\n")
    return 0


def _names(jobs):
    return ", ".join(job["name"] for job in jobs) or "none"


if __name__ == "__main__":
    sys.exit(main())
