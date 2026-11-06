"""Audit's public interface. Other sections import from here, not from submodules."""

from tunecheck.audit.baseline_prompt import (
    WRITTEN_FOR,
    check_written_for,
    well_prompted_system_prompt,
)

__all__ = [
    "WRITTEN_FOR",
    "check_written_for",
    "well_prompted_system_prompt",
]
