"""Public value objects for the generic Figure 5 processor."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Mapping

import numpy as np


TimeLike = str | datetime | np.datetime64


@dataclass(frozen=True)
class Figure5Interval:
    """A half-open UTC source interval, ``[start, end)``."""

    label: str
    start: TimeLike
    end: TimeLike


@dataclass(frozen=True)
class Figure5Settings:
    """Frozen scientific choices used by every analysis window."""

    window_hours: float = 4
    step_minutes: float = 15
    magnetic_dt_seconds: float = 0.5
    morlet_omega0: float = 6
    wavelet_dj: float = 0.1
    minimum_coi_fraction: float = 0.5
    minimum_magnetic_coverage: float = 0.95
    maximum_magnetic_gap_seconds: float = 60
    plasma_support_gap_seconds: float = 300
    background_seconds: float = 600
    advection_variability_bounds: tuple[float, float] = (0.005, 0.2)
    sigma_c_threshold: float = 0.75
    qtn_coverage_threshold: float = 0.5


@dataclass(frozen=True)
class Figure5IntervalStatus:
    label: str
    start_utc: str
    end_utc_exclusive: str
    expected_windows: int
    completed_windows: int
    status: str
    table_path: Path | None = None
    message: str | None = None


@dataclass(frozen=True)
class Figure5Result:
    figure_path: Path
    table_paths: tuple[Path, ...]
    combined_table_path: Path
    manifest_path: Path
    validation_report_path: Path
    population_counts: Mapping[str, int]
    interval_status: tuple[Figure5IntervalStatus, ...]

    @property
    def pdf_path(self):
        return self.figure_path.with_suffix('.pdf')
