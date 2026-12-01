"""servebench: load-test any OpenAI-compatible LLM endpoint."""

__version__ = "1.1.7"

from importlib import import_module
from typing import Any

_EXPORTS = {
    "benchmark": (".api", "benchmark"),
    "check_regression": (".api", "check_regression"),
    "compare": (".api", "compare"),
    "CheckReport": (".check", "CheckReport"),
    "CheckThresholds": (".check", "CheckThresholds"),
    "LevelResult": (".results", "LevelResult"),
    "RequestResult": (".results", "RequestResult"),
    "RunResult": (".results", "RunResult"),
    "Stats": (".results", "Stats"),
    "Summary": (".results", "Summary"),
    "RooflineAnalysis": (".roofline", "RooflineAnalysis"),
    "RooflinePoint": (".roofline", "RooflinePoint"),
    "compute_roofline": (".roofline", "compute_roofline"),
    "render_ascii_roofline": (".roofline", "render_ascii_roofline"),
    "TopState": (".top", "TopState"),
    "run_top_monitor": (".top", "run_top_monitor"),
    "TuningRecommendation": (".tune", "TuningRecommendation"),
    "TuningReport": (".tune", "TuningReport"),
    "evaluate_tuning": (".tune", "evaluate_tuning"),
}


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute_name = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    attribute = getattr(import_module(module_name, __name__), attribute_name)
    globals()[name] = attribute
    return attribute


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "benchmark",
    "check_regression",
    "compare",
    "compute_roofline",
    "evaluate_tuning",
    "render_ascii_roofline",
    "run_top_monitor",
    "CheckThresholds",
    "CheckReport",
    "RooflineAnalysis",
    "RooflinePoint",
    "TuningRecommendation",
    "TuningReport",
    "TopState",
    "RunResult",
    "LevelResult",
    "RequestResult",
    "Summary",
    "Stats",
    "__version__",
]
