"""Training's public interface: the model-serving adapter and the preflight check."""

from tunecheck.training.preflight import PreflightResult, run_preflight
from tunecheck.training.serving import VllmChatModel

__all__ = ["PreflightResult", "VllmChatModel", "run_preflight"]
