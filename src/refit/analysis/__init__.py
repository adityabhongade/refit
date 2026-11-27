"""Static analysis and issue detection (never executes target code)."""

from refit.analysis.profiler import Hotspot, parse_profiler_output, profile_repository
from refit.analysis.static import analyze_repository

__all__ = ["Hotspot", "analyze_repository", "parse_profiler_output", "profile_repository"]
