"""Audit's public interface. Other sections import from here, not from submodules."""

from tunecheck.audit.baseline_prompt import WELL_PROMPTED_VERSION, well_prompted_system_prompt

__all__ = [
    "WELL_PROMPTED_VERSION",
    "well_prompted_system_prompt",
]
