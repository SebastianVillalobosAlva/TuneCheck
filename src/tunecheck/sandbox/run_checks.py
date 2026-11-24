"""Run checks: small status files other sections leave in a comparison folder.

Convention. A file named ``<name>-check.json`` in a comparison folder (name:
lowercase letters, digits and hyphens, such as ``serving``) is a run check
written by another section about how the run was made. It is a JSON object with
a string ``status`` field. Sandbox reads only that field, so any section can add
a check without Sandbox importing its code. The one in use today is Training's
``serving-check.json``, which says whether the model server stayed the same
during the run.

Statuses Sandbox understands:

- ``"running"``: written before the run starts. Left behind, it means the run
  died or never finished its check. A resume may continue it.
- ``"failed"``: the check found a problem. The run must be discarded.
- ``"passed"``: the check finished and found nothing.

Anything else is not a valid status. A comparison loads only when every check
it holds says ``"passed"``. A folder with no check files is fine (fakes and a
plain compare write none).
"""

import json
import re
from pathlib import Path

RUN_CHECK_SUFFIX = "-check.json"
PASSED = "passed"
RUNNING = "running"

_NAME_PATTERN = re.compile(r"[a-z0-9-]+")


def _check_files(
    out_dir: Path,
) -> list[tuple[str, Path]]:
    """Every run check file in the folder as (name, path), sorted by name."""
    if not out_dir.is_dir():
        return []
    found = [
        (path.name.removesuffix(RUN_CHECK_SUFFIX), path)
        for path in out_dir.iterdir()
        if path.name.endswith(RUN_CHECK_SUFFIX)
    ]
    # A misnamed check (Serving-check.json, a folder) is refused, not skipped,
    # so a failed check cannot hide behind its own file name.
    bad = sorted(path.name for name, path in found if not _NAME_PATTERN.fullmatch(name))
    bad += sorted(path.name for _, path in found if not path.is_file())
    if bad:
        raise ValueError(
            f"{out_dir} has files named like run checks that are not one: {bad}. A run "
            f"check is a file named <name>{RUN_CHECK_SUFFIX}, with lowercase letters, "
            "digits and hyphens in the name"
        )
    return sorted(found)


def _read_status(
    path: Path,
) -> str:
    """The status string in one check file, or a ValueError naming the file."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"{path.name} is not readable JSON: {error}") from error
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must hold a JSON object, not {type(data).__name__}")
    status = data.get("status")
    if not isinstance(status, str):
        raise ValueError(f"{path.name} must have a string 'status' field")
    return status


def read_run_checks(
    out_dir: Path,
) -> dict[str, str]:
    """Read every run check in a comparison folder.

    Args:
        out_dir: The comparison folder. A folder that does not exist has none.

    Returns:
        The status of each check, keyed by name and sorted by name.

    Raises:
        ValueError: If a file named like a run check is not valid JSON, not an
            object, or has no string status, or if a name ending in
            "-check.json" is not a valid check name or not a file. The error
            names the file.
    """
    return {name: _read_status(path) for name, path in _check_files(out_dir)}


def require_passed_checks(
    out_dir: Path,
    *,
    allow_running: bool = False,
) -> dict[str, str]:
    """Return the run checks of a folder, or refuse it if any did not pass.

    Args:
        out_dir: The comparison folder.
        allow_running: Also accept "running", for a resume: the audit writes
            "running" before it continues the run. Any other status that is not
            "passed" is still refused.

    Returns:
        The checks that were accepted, keyed by name.

    Raises:
        ValueError: If a check file is malformed, or a status is refused. The
            error names each refused check file and its status.
    """
    checks = read_run_checks(out_dir)
    accepted = {PASSED, RUNNING} if allow_running else {PASSED}
    refused = {name: status for name, status in checks.items() if status not in accepted}
    if not refused:
        return checks
    lines = "; ".join(
        f'{name}{RUN_CHECK_SUFFIX} says "{status}"' for name, status in refused.items()
    )
    advice = "discard the run: a check that failed or is unknown cannot be passed later"
    if RUNNING in refused.values():
        advice = (
            "a 'running' check did not finish its check, so the run never passed it; "
            "discard the run or resume it"
        )
        if any(status != RUNNING for status in refused.values()):
            advice += " (and discard it if another check failed)"
    raise ValueError(f"{out_dir} has run checks that did not pass: {lines}. {advice}")
