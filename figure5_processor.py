#!/usr/bin/env python3
"""Promoted numerical engine for the generic Figure 5 processor.

This is an independent reconstruction of Huang et al. (2024), not the
unreleased author pipeline.  It processes exactly one encounter per process,
merges that encounter's daily CDFs, and writes a durable per-window CSV plus a
JSON run/provenance summary.  It never downloads data.

Run with the repository's vendored scientific stack, for example::

    PYTHONPATH=reproduction/vendor python3.14 \
      reproduction/figure4_reproduction/research/process_pipeline_prototype.py \
      --encounter E17 --output-dir /path/to/results

The comments headed ``ASSUMPTION`` intentionally mirror the frozen contract in
``../ASSUMPTIONS.md``.  Changing one is a scientific-method change and must
also change :data:`METHOD_VERSION`, which prevents an incompatible resume.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import cdflib
from cdflib import CDF, cdfepoch
import pycwt

ROOT = Path(__file__).resolve().parents[1]
INPUT_ROOT = ROOT / "data" / "figure5_inputs"
MANIFEST_PATH = INPUT_ROOT / "cdf_file_manifest.json"
ENCOUNTERS_PATH = INPUT_ROOT / "intervals_e1_e19.json"
EPHEMERIS_PATH = INPUT_ROOT / "ephemeris_15min.csv"
LEDGER_PATH = INPUT_ROOT / "download_ledger.jsonl"
VERIFIED_FILES_PATH = INPUT_ROOT / "verified_files.csv"
DOWNLOAD_VALIDATION_PATH = INPUT_ROOT / "download_validation_report.json"
DATA_ROOT = ROOT / "data"

METHOD_VERSION = "figure5-generic-audited-v1"
WINDOW_SECONDS = 4 * 60 * 60
WINDOW_STEP_SECONDS = 15 * 60
B_DT_SECONDS = 0.5
B_BIN_NS = int(B_DT_SECONDS * 1e9)
WINDOW_BINS = int(WINDOW_SECONDS / B_DT_SECONDS)
WAVELET_DJ = 0.1
WAVELET_GRID_FACTOR = 2.0**WAVELET_DJ
MORLET_OMEGA0 = 6.0
PRIMARY_COI_MODE = "fourier_period"
SCALE_COI_SENSITIVITY_MODE = "wavelet_scale_sensitivity_only"
MIN_INSIDE_COI_FRACTION = 0.5
MIN_B_COVERAGE = 0.95
MAG_MAX_GAP_SECONDS = 60.0
MAG_MAX_GAP_NS = int(MAG_MAX_GAP_SECONDS * 1e9)
# Sensitivity mask only: bits identified as thruster firing, MAG calibration
# roll, and MAG calibration sequence in local FIELDS metadata.  Primary MAG is
# metadata-valid and does not reject standardized flags wholesale.
FIELDS_MAG_RELEVANT_SENSITIVITY_BITS = (2, 8, 16)
FIELDS_MAG_RELEVANT_SENSITIVITY_MASK = sum(FIELDS_MAG_RELEVANT_SENSITIVITY_BITS)
PLASMA_PRIMARY_MAX_GAP_SECONDS = 300.0
PLASMA_PRIMARY_MAX_GAP_NS = int(PLASMA_PRIMARY_MAX_GAP_SECONDS * 1e9)
PLASMA_CONSERVATIVE_MAX_GAP_SECONDS = 60.0
PLASMA_CONSERVATIVE_MAX_GAP_NS = int(PLASMA_CONSERVATIVE_MAX_GAP_SECONDS * 1e9)
BACKGROUND_SECONDS = 10 * 60
BACKGROUND_HALF_NS = int(BACKGROUND_SECONDS * 1e9 / 2)
QTN_ACCEPTED_QUALITY = (1, 2, 4)
QTN_SCHEMA_ABSENT_LEGACY = 1
QTN_SCHEMA_PRESENT_DOCUMENTED = 2
QTN_SCHEMA_MIXED_INTERPOLATION = 3
TADV_RATIO_MIN = 0.005
TADV_RATIO_MAX = 0.2
SIGMA_C_ABS_MIN = 0.75
QTN_COVERAGE_THRESHOLD = 0.5
SYNTHETIC_LIMIT_REFERENCE_MINUTES = 12.934114700888735
E17_PERIOD_MID_REFERENCE_SECONDS = 115.36005921418631
E17_PERIOD_PEAK_REFERENCE_SECONDS = 137.18700320464558
SOLAR_RADIUS_KM = 695_700.0  # IAU 2015 nominal solar radius.
MU0 = 4.0e-7 * math.pi
PROTON_MASS_KG = 1.67262192369e-27


def configure(settings: Any, *, data_root: Path) -> None:
    """Apply a validated :class:`Figure5Settings` to this numerical engine.

    The engine is deliberately private and configured once per public call.
    Scientific values are included in the caller's cache identity.
    """
    global WINDOW_SECONDS, WINDOW_STEP_SECONDS, B_DT_SECONDS, B_BIN_NS, WINDOW_BINS
    global WAVELET_DJ, WAVELET_GRID_FACTOR, MORLET_OMEGA0, MIN_INSIDE_COI_FRACTION
    global MIN_B_COVERAGE, MAG_MAX_GAP_SECONDS, MAG_MAX_GAP_NS
    global PLASMA_PRIMARY_MAX_GAP_SECONDS, PLASMA_PRIMARY_MAX_GAP_NS
    global BACKGROUND_SECONDS, BACKGROUND_HALF_NS, TADV_RATIO_MIN, TADV_RATIO_MAX
    global SIGMA_C_ABS_MIN, QTN_COVERAGE_THRESHOLD, DATA_ROOT
    WINDOW_SECONDS = int(round(float(settings.window_hours) * 3600))
    WINDOW_STEP_SECONDS = int(round(float(settings.step_minutes) * 60))
    B_DT_SECONDS = float(settings.magnetic_dt_seconds)
    B_BIN_NS = int(round(B_DT_SECONDS * 1e9))
    WINDOW_BINS = int(round(WINDOW_SECONDS / B_DT_SECONDS))
    WAVELET_DJ = float(settings.wavelet_dj)
    WAVELET_GRID_FACTOR = 2.0 ** WAVELET_DJ
    MORLET_OMEGA0 = float(settings.morlet_omega0)
    MIN_INSIDE_COI_FRACTION = float(settings.minimum_coi_fraction)
    MIN_B_COVERAGE = float(settings.minimum_magnetic_coverage)
    MAG_MAX_GAP_SECONDS = float(settings.maximum_magnetic_gap_seconds)
    MAG_MAX_GAP_NS = int(round(MAG_MAX_GAP_SECONDS * 1e9))
    PLASMA_PRIMARY_MAX_GAP_SECONDS = float(settings.plasma_support_gap_seconds)
    PLASMA_PRIMARY_MAX_GAP_NS = int(round(PLASMA_PRIMARY_MAX_GAP_SECONDS * 1e9))
    BACKGROUND_SECONDS = int(round(float(settings.background_seconds)))
    BACKGROUND_HALF_NS = int(round(BACKGROUND_SECONDS * 1e9 / 2))
    TADV_RATIO_MIN, TADV_RATIO_MAX = map(float, settings.advection_variability_bounds)
    SIGMA_C_ABS_MIN = float(settings.sigma_c_threshold)
    QTN_COVERAGE_THRESHOLD = float(settings.qtn_coverage_threshold)
    DATA_ROOT = Path(data_root).resolve()

FIELDS_EPOCH = "epoch_mag_RTN_4_Sa_per_Cyc"
FIELDS_B = "psp_fld_l2_mag_RTN_4_Sa_per_Cyc"
FIELDS_QUALITY_EPOCH = "epoch_quality_flags"
FIELDS_QUALITY = "psp_fld_l2_quality_flags"
SPAN_EPOCH = "Epoch"
SPAN_VELOCITY = "VEL_RTN_SUN"
SPAN_DENSITY = "DENS"
SPAN_QUALITY = "QUALITY_FLAG"
QTN_EPOCH = "Epoch"
QTN_DENSITY = "electron_density"
QTN_QUALITY = "density_quality_flag"

# Scheduling is caller-controlled and half-open. The default remains four-hour
# windows every 15 minutes. Ephemeris samples use Horizons/SPICE target -96,
# center 500@10, on a 15-minute grid.
# ASSUMPTION 2 (v2): each date uses the highest publicly listed manifest
# version.  Exact URLs and locally verified SHA-256 hashes are preserved.
# ASSUMPTION 3 (v2): primary FIELDS MAG accepts metadata-valid fluxgate data
# irrespective of generic standardized flag bits.  Require >=95% complete
# 0.5-second bins, complete edges, and internal interpolation <=60 seconds.
# Report native flag counts and strict-zero / bits-(2,8,16) sensitivities.
# ASSUMPTION 4 (v2): PyCWT Morlet omega0=6, dj=0.1.  The primary uses the
# documented Fourier-period COI condition coi > 1/frequency, sums trace power,
# multiplies by 2*dt, and trusts scales with >=50% of the window inside COI.
# coi > scale remains a named sensitivity/self-test only.
# ASSUMPTION 5 (v2): use discrete f*P(f) weights for both real and synthetic
# spectra.  Select nearest cumulative 25/75 grid points and their geometric
# midpoint; f_peak maximizes f*P on the same trusted grid.
# ASSUMPTION 6 (v2): per-window R is the arithmetic mean of Horizons samples
# in the half-open four-hour interval [start, end).
# ASSUMPTION 7 (v2): evaluate (R(t)-R_sun)/V_r(t) at valid native SPAN epochs,
# report arithmetic mean/sample SD, and keep the printed strict ratio decision
# separate from an added conservative <=60-second support diagnostic.
# ASSUMPTION 8 (v2): QTN v1.0/v2.0 without density_quality_flag use
# metadata-valid finite positive density (absent_legacy); when quality is
# present, accept documented values 1/2/4.  SPAN flags are report-only.
# ASSUMPTION 9 (v2): use a declared <=300-second plasma interpolation/support
# primary and retain a strict <=60-second sensitivity.  SPAN DENS fallback is
# allowed only on manifest-unavailable QTN dates and never enters QTN primary.
# ASSUMPTION 10 (v2): with centered 10-minute backgrounds, primary Elsasser
# magnetic fluctuations are delta(B)/sqrt(mu0*m_p*n_p), exactly as printed,
# and one four-hour sigma_c is the ratio of summed energies.  The prior
# delta(V_A) formulation and strict-60-second result remain diagnostics.
# ASSUMPTION 11 (frozen, downstream): panel binning is uniform in log10(R) or
# log10(t_adv), and means/stds are taken in log10(1/f_mid).  This script emits
# unbinned window values; it does not make that plotting decision implicitly.
# ASSUMPTION 12 (frozen, downstream): E10/E12 track masks require cited-paper
# intervals or explicitly declared inbound ranges.  This script applies none.

ASSUMPTION_TEXT = [
    "caller-supplied half-open UTC interval; 4 h windows every 15 min",
    "highest manifest version per date; exact URL and computed SHA-256 preserved",
    "primary MAG is metadata-valid fluxgate data; 0.5 s bins; >=95%; internal gaps <=60 s",
    "FIELDS flags reported; strict-zero and bits 2/8/16 masks are sensitivity diagnostics only",
    "PyCWT Morlet-6 dj=0.1; primary coi>Fourier period; >=50% inside; scale-COI test only",
    "same discrete f*P 25/75/geometric-midpoint routine for real and synthetic spectra",
    "window R is arithmetic mean of half-open [start,end) Horizons samples",
    "native-SPAN t_adv mean/sample SD; printed strict ratio primary; <=60 s support sensitivity",
    "QTN absent legacy schema accepts metadata-valid positive values; present schema accepts 1/2/4",
    "plasma primary interpolation/support <=300 s; conservative sensitivity <=60 s",
    "SPAN DENS fallback only for manifest-unavailable QTN and excluded from QTN-only primary",
    "centered 10 min literal delta(B)/sqrt(rho), summed-energy sigma_c; delta(V_A) diagnostic",
    "log-space panel binning and E10/E12 masks are downstream and not implemented here",
]


CSV_FIELDS = [
    "schema_version", "run_fingerprint", "encounter", "window_index",
    "window_start_utc", "window_end_utc", "window_start_tt2000", "window_end_tt2000",
    "analysis_status", "reject_reasons",
    "fields_quality_counts_json", "fields_nonzero_quality_records",
    "fields_product_relevant_quality_records", "fields_missing_quality_records",
    "spectrum_status", "b_bins_expected", "b_bins_initial_valid", "b_coverage_fraction",
    "b_max_missing_run_seconds", "b_interpolated_bins",
    "b_strict_zero_initial_valid_bins", "b_strict_zero_coverage_fraction",
    "b_strict_zero_max_missing_run_seconds", "passes_b_strict_zero_sensitivity",
    "b_product_relevant_initial_valid_bins", "b_product_relevant_coverage_fraction",
    "b_product_relevant_max_missing_run_seconds", "passes_b_product_relevant_sensitivity",
    "coi_mode", "trusted_frequency_count", "trusted_frequency_min_hz", "trusted_frequency_max_hz",
    "f25_hz_discrete", "f75_hz_discrete", "f_mid_hz", "period_mid_seconds",
    "f_peak_hz", "period_peak_seconds",
    "horizons_samples", "r_mean_km", "r_mean_rsun",
    "span_window_records", "span_vr_valid_samples", "span_quality_counts_json",
    "t_adv_status", "t_adv_support_max_gap_seconds", "t_adv_support_fraction",
    "t_adv_mean_seconds", "t_adv_sample_std_seconds", "t_adv_relative_std",
    "passes_t_adv_ratio", "passes_t_adv_primary", "passes_t_adv_conservative", "passes_t_adv_cut",
    "sigma_c_status", "sigma_c_support_samples", "sigma_c_support_fraction",
    "sigma_c_support_max_gap_seconds", "sigma_c", "abs_sigma_c", "sigma_c_raw_sign",
    "density_source", "density_quality_schema", "sigma_qtn_samples",
    "sigma_qtn_absent_legacy_samples", "sigma_qtn_present_documented_samples",
    "sigma_qtn_mixed_schema_samples", "sigma_span_fallback_samples", "sigma_unsupported_samples",
    "sigma_c_delta_va_diagnostic", "abs_sigma_c_delta_va_diagnostic",
    "sigma_c_strict_60s_status", "sigma_c_strict_60s_support_samples",
    "sigma_c_strict_60s_support_fraction", "sigma_c_strict_60s_support_max_gap_seconds",
    "sigma_c_strict_60s", "abs_sigma_c_strict_60s",
    "qtn_coverage_fraction", "passes_qtn_coverage",
    "passes_abs_sigma_c_primary_qtn", "passes_abs_sigma_c_any_density_sensitivity",
    "passes_abs_sigma_c_conservative_60s_qtn", "passes_abs_sigma_c_cut",
]


@dataclass
class FieldsData:
    start_tt: int
    stop_tt: int
    b_grid_nt: np.ndarray
    bin_count: np.ndarray
    strict_zero_bin_count: np.ndarray
    product_relevant_bin_count: np.ndarray
    quality_epoch: np.ndarray
    quality_flags: np.ndarray
    diagnostics: dict[str, Any]

    @property
    def center_tt(self) -> np.ndarray:
        return self.start_tt + B_BIN_NS // 2 + np.arange(len(self.b_grid_nt), dtype=np.int64) * B_BIN_NS


@dataclass
class SpanData:
    epoch: np.ndarray
    velocity_kms: np.ndarray
    density_cm3: np.ndarray
    quality: np.ndarray
    diagnostics: dict[str, Any]


@dataclass
class QtnData:
    epoch: np.ndarray
    density_cm3: np.ndarray
    quality_schema_code: np.ndarray
    diagnostics: dict[str, Any]


@dataclass
class EphemerisData:
    epoch: np.ndarray
    r_km: np.ndarray
    utc: list[str]


@dataclass
class CrossHelicityData:
    primary_plus_energy: np.ndarray
    primary_minus_energy: np.ndarray
    delta_va_plus_energy: np.ndarray
    delta_va_minus_energy: np.ndarray
    strict60_plus_energy: np.ndarray
    strict60_minus_energy: np.ndarray
    primary_density_source: np.ndarray  # 0 missing, 1 QTN, 2 explicit SPAN fallback
    primary_quality_schema: np.ndarray  # QTN schema codes; 0 for missing/fallback
    strict60_density_source: np.ndarray
    strict60_quality_schema: np.ndarray
    diagnostics: dict[str, Any]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_utc(text: str) -> datetime:
    value = text.strip()
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def datetime_to_tt2000(value: datetime) -> int:
    value = value.astimezone(timezone.utc)
    millisecond, microsecond = divmod(value.microsecond, 1000)
    parts = [
        value.year,
        value.month,
        value.day,
        value.hour,
        value.minute,
        value.second,
        millisecond,
        microsecond,
        0,
    ]
    return int(np.asarray(cdfepoch.compute_tt2000([parts])).reshape(-1)[0])


def iso_z(value: datetime) -> str:
    return value.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def compact_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def finite_or_none(value: Any) -> Any:
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def quality_counts(values: np.ndarray) -> dict[str, int]:
    counts = Counter(int(x) for x in np.asarray(values).reshape(-1))
    return {str(key): int(counts[key]) for key in sorted(counts)}


def numeric_record_mask(cdf: CDF, variable: str, values: np.ndarray) -> np.ndarray:
    """Return record validity from finite/fill/VALIDMIN/VALIDMAX metadata.

    Component-valued records are valid only when every component is valid.  We
    intentionally apply CDF metadata rather than a generic magnitude cutoff.
    """
    raw = np.asarray(values)
    x = np.asarray(raw, dtype=float)
    good = np.isfinite(x)
    attrs = cdf.varattsget(variable)
    if "FILLVAL" in attrs:
        fill = np.asarray(attrs["FILLVAL"], dtype=float)
        if np.all(np.isfinite(fill)):
            try:
                good &= x != fill
            except ValueError as exc:
                raise RuntimeError(f"CDF FILLVAL cannot broadcast for {variable}") from exc
    if "VALIDMIN" in attrs:
        lower = np.asarray(attrs["VALIDMIN"], dtype=float)
        try:
            good &= x >= lower
        except ValueError as exc:
            raise RuntimeError(f"CDF VALIDMIN cannot broadcast for {variable}") from exc
    if "VALIDMAX" in attrs:
        upper = np.asarray(attrs["VALIDMAX"], dtype=float)
        try:
            good &= x <= upper
        except ValueError as exc:
            raise RuntimeError(f"CDF VALIDMAX cannot broadcast for {variable}") from exc
    if good.ndim == 1:
        return good
    return np.all(good, axis=tuple(range(1, good.ndim)))


def sorted_unique(*arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    if not arrays or len(arrays[0]) == 0:
        return tuple(np.asarray(a) for a in arrays)
    order = np.argsort(np.asarray(arrays[0], dtype=np.int64), kind="stable")
    ordered = [np.asarray(a)[order] for a in arrays]
    epoch = np.asarray(ordered[0], dtype=np.int64)
    keep = np.concatenate(([True], np.diff(epoch) > 0))
    return tuple(a[keep] for a in ordered)


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def product_rows(rows: Sequence[dict[str, Any]], product: str) -> list[dict[str, Any]]:
    return sorted((row for row in rows if row["product"] == product), key=lambda row: row["date"])


def local_cdf_path(row: dict[str, Any]) -> Path:
    return DATA_ROOT / str(row["filename"])


def load_fields(rows: Sequence[dict[str, Any]], start_tt: int, stop_tt: int) -> FieldsData:
    """Load primary metadata-valid MAG and retain two flag-mask sensitivities.

    Standardized FIELDS flags span multiple instruments.  They are never used
    as a blanket primary fluxgate-MAG rejection in v2.  We nevertheless map
    each one-minute flag only over its own minute and count exactly what a
    strict-zero mask and the declared bits-(2,8,16) sensitivity would remove.
    """
    n_bins = int((stop_tt - start_tt) // B_BIN_NS)
    if n_bins <= 0 or start_tt + n_bins * B_BIN_NS != stop_tt:
        raise RuntimeError("FIELDS merge interval must be an exact positive number of 0.5 s bins")
    sums = np.zeros((n_bins, 3), dtype=np.float64)
    counts = np.zeros(n_bins, dtype=np.int32)
    strict_counts = np.zeros(n_bins, dtype=np.int32)
    product_counts = np.zeros(n_bins, dtype=np.int32)
    quality_epochs: list[np.ndarray] = []
    quality_values: list[np.ndarray] = []
    files: list[dict[str, Any]] = []

    def add_bin_counts(index: np.ndarray, destination: np.ndarray) -> None:
        if len(index) == 0:
            return
        lo, hi = int(index.min()), int(index.max())
        destination[lo : hi + 1] += np.bincount(index - lo, minlength=hi - lo + 1).astype(np.int32)

    for row in rows:
        if not row["available"]:
            files.append({"date": row["date"], "available": False})
            continue
        path = local_cdf_path(row)
        cdf = CDF(str(path))
        variables = set(cdf.cdf_info().zVariables)
        epoch = np.asarray(cdf.varget(FIELDS_EPOCH), dtype=np.int64)
        b = np.asarray(cdf.varget(FIELDS_B), dtype=float)
        if b.ndim != 2 or b.shape[1] != 3 or len(b) != len(epoch):
            raise RuntimeError(f"Unexpected FIELDS shapes in {path}: epoch={epoch.shape}, B={b.shape}")
        in_range = (epoch >= start_tt) & (epoch < stop_tt)
        metadata_good = numeric_record_mask(cdf, FIELDS_B, b)
        primary_good = in_range & metadata_good

        quality_available = {FIELDS_QUALITY_EPOCH, FIELDS_QUALITY}.issubset(variables)
        mapped_quality_valid = np.zeros(len(epoch), dtype=bool)
        mapped_quality = np.zeros(len(epoch), dtype=np.int64)
        native_flag_counts: dict[str, int] = {}
        if quality_available:
            quality_epoch = np.asarray(cdf.varget(FIELDS_QUALITY_EPOCH), dtype=np.int64)
            quality = np.asarray(cdf.varget(FIELDS_QUALITY)).reshape(-1).astype(np.int64)
            if len(quality) != len(quality_epoch):
                raise RuntimeError(f"FIELDS quality shape mismatch in {path}")
            q_order = np.argsort(quality_epoch, kind="stable")
            quality_epoch, quality = quality_epoch[q_order], quality[q_order]
            q_in_range = (quality_epoch >= start_tt) & (quality_epoch < stop_tt)
            quality_epochs.append(quality_epoch[q_in_range])
            quality_values.append(quality[q_in_range])
            native_flag_counts = quality_counts(quality[q_in_range])
            if len(quality_epoch):
                q_index = np.searchsorted(quality_epoch, epoch, side="right") - 1
                q_safe = np.clip(q_index, 0, len(quality_epoch) - 1)
                age = epoch - quality_epoch[q_safe]
                mapped_quality_valid = (q_index >= 0) & (age >= 0) & (age < int(60.0 * 1e9) + 1)
                mapped_quality[mapped_quality_valid] = quality[q_safe[mapped_quality_valid]]

        strict_good = primary_good & mapped_quality_valid & (mapped_quality == 0)
        product_good = primary_good & mapped_quality_valid & (
            (mapped_quality & FIELDS_MAG_RELEVANT_SENSITIVITY_MASK) == 0
        )
        accepted_epoch = epoch[primary_good]
        accepted_b = b[primary_good]
        primary_index = ((accepted_epoch - start_tt) // B_BIN_NS).astype(np.int64)
        primary_keep = (primary_index >= 0) & (primary_index < n_bins)
        primary_index, accepted_b = primary_index[primary_keep], accepted_b[primary_keep]
        add_bin_counts(primary_index, counts)
        if len(primary_index):
            lo, hi = int(primary_index.min()), int(primary_index.max())
            for component in range(3):
                sums[lo : hi + 1, component] += np.bincount(
                    primary_index - lo, weights=accepted_b[:, component], minlength=hi - lo + 1
                )
        strict_index = ((epoch[strict_good] - start_tt) // B_BIN_NS).astype(np.int64)
        strict_index = strict_index[(strict_index >= 0) & (strict_index < n_bins)]
        product_index = ((epoch[product_good] - start_tt) // B_BIN_NS).astype(np.int64)
        product_index = product_index[(product_index >= 0) & (product_index < n_bins)]
        add_bin_counts(strict_index, strict_counts)
        add_bin_counts(product_index, product_counts)

        metadata_count = int(np.sum(primary_good))
        files.append(
            {
                "date": row["date"],
                "available": True,
                "raw_records": int(len(epoch)),
                "in_merge_range_records": int(np.sum(in_range)),
                "metadata_valid_records": metadata_count,
                "quality_flags_available": bool(quality_available),
                "quality_flag_counts": native_flag_counts,
                "metadata_valid_records_without_mapped_quality": int(np.sum(primary_good & ~mapped_quality_valid)),
                "strict_zero_records_rejected": int(np.sum(primary_good & ~strict_good)),
                "product_relevant_mask_bits": list(FIELDS_MAG_RELEVANT_SENSITIVITY_BITS),
                "product_relevant_records_rejected": int(np.sum(primary_good & ~product_good)),
                "accepted_primary_records": int(len(primary_index)),
                "accepted_strict_zero_sensitivity_records": int(len(strict_index)),
                "accepted_product_relevant_sensitivity_records": int(len(product_index)),
            }
        )

    b_grid = np.full((n_bins, 3), np.nan, dtype=np.float64)
    occupied = counts > 0
    b_grid[occupied] = sums[occupied] / counts[occupied, None]
    if quality_epochs:
        quality_epoch, quality_flag = sorted_unique(np.concatenate(quality_epochs), np.concatenate(quality_values))
    else:
        quality_epoch = np.empty(0, dtype=np.int64)
        quality_flag = np.empty(0, dtype=np.int64)
    diagnostics = {
        "primary_quality_rule": "metadata-valid fluxgate MAG; standardized FIELDS flags reported, not blanket-rejected",
        "strict_zero_sensitivity_rule": "requires a mapped one-minute quality value equal to zero",
        "product_relevant_sensitivity_rule": "requires mapped quality and rejects assumed MAG-relevant bits 2,8,16",
        "product_relevant_sensitivity_bits": list(FIELDS_MAG_RELEVANT_SENSITIVITY_BITS),
        "grid_start_tt2000": int(start_tt),
        "grid_stop_tt2000": int(stop_tt),
        "bin_seconds": B_DT_SECONDS,
        "bins": int(n_bins),
        "occupied_primary_bins": int(np.sum(occupied)),
        "occupied_strict_zero_sensitivity_bins": int(np.sum(strict_counts > 0)),
        "occupied_product_relevant_sensitivity_bins": int(np.sum(product_counts > 0)),
        "native_quality_flag_counts": quality_counts(quality_flag),
        "files": files,
    }
    return FieldsData(
        start_tt, stop_tt, b_grid, counts, strict_counts, product_counts,
        quality_epoch, quality_flag, diagnostics
    )


def load_span(rows: Sequence[dict[str, Any]], start_tt: int, stop_tt: int) -> SpanData:
    epochs: list[np.ndarray] = []
    velocities: list[np.ndarray] = []
    densities: list[np.ndarray] = []
    qualities: list[np.ndarray] = []
    files: list[dict[str, Any]] = []
    for row in rows:
        if not row["available"]:
            files.append({"date": row["date"], "available": False})
            continue
        path = local_cdf_path(row)
        cdf = CDF(str(path))
        epoch = np.asarray(cdf.varget(SPAN_EPOCH), dtype=np.int64)
        velocity = np.asarray(cdf.varget(SPAN_VELOCITY), dtype=float)
        density = np.asarray(cdf.varget(SPAN_DENSITY), dtype=float).reshape(-1)
        quality = np.asarray(cdf.varget(SPAN_QUALITY)).reshape(-1).astype(np.int64)
        if velocity.shape != (len(epoch), 3) or len(density) != len(epoch) or len(quality) != len(epoch):
            raise RuntimeError(f"Unexpected SPAN shapes in {path}")
        in_range = (epoch >= start_tt) & (epoch < stop_tt)
        velocity_good = numeric_record_mask(cdf, SPAN_VELOCITY, velocity)
        density_good = numeric_record_mask(cdf, SPAN_DENSITY, density) & (density > 0.0)
        # Preserve SPAN quality flags exactly; do not invent an unpublished bit mask.
        quality_out = quality.copy()
        quality_out[(quality_out < 0) | (quality_out > 65534)] = -1
        velocity_out = velocity.copy()
        density_out = density.copy()
        velocity_out[~velocity_good] = np.nan
        density_out[~density_good] = np.nan
        epochs.append(epoch[in_range])
        velocities.append(velocity_out[in_range])
        densities.append(density_out[in_range])
        qualities.append(quality_out[in_range])
        files.append(
            {
                "date": row["date"],
                "available": True,
                "raw_records": int(len(epoch)),
                "in_merge_range_records": int(np.sum(in_range)),
                "valid_velocity_records": int(np.sum(in_range & velocity_good)),
                "valid_density_records": int(np.sum(in_range & density_good)),
                "quality_counts": quality_counts(quality_out[in_range]),
            }
        )

    if epochs:
        merged = sorted_unique(
            np.concatenate(epochs),
            np.concatenate(velocities),
            np.concatenate(densities),
            np.concatenate(qualities),
        )
        epoch, velocity, density, quality = merged
    else:
        epoch = np.empty(0, dtype=np.int64)
        velocity = np.empty((0, 3), dtype=float)
        density = np.empty(0, dtype=float)
        quality = np.empty(0, dtype=np.int64)
    diagnostics = {
        "records_after_sort_and_duplicate_removal": int(len(epoch)),
        "quality_rule": "reported only; no unpublished SPAN QUALITY_FLAG bit mask applied",
        "quality_counts": quality_counts(quality),
        "files": files,
    }
    return SpanData(epoch, velocity, density, quality, diagnostics)


def qtn_schema_acceptance(
    version: str,
    variables: set[str],
    quality: np.ndarray | None,
    record_count: int,
) -> tuple[str, int, np.ndarray]:
    """Dispatch the real legacy/present QTN quality schemas deterministically."""
    has_quality = QTN_QUALITY in variables
    if has_quality:
        if quality is None or len(quality) != record_count:
            raise RuntimeError("QTN quality variable is present but has the wrong record count")
        q = np.asarray(quality, dtype=np.int64).reshape(-1)
        return (
            "present_documented",
            QTN_SCHEMA_PRESENT_DOCUMENTED,
            np.isin(q, QTN_ACCEPTED_QUALITY),
        )
    if quality is not None:
        raise RuntimeError("QTN quality array supplied for a schema without the quality variable")
    if str(version) not in {"1.0", "2.0"}:
        raise RuntimeError(
            f"QTN density_quality_flag is absent for non-legacy version {version!r}; refusing to guess"
        )
    return "absent_legacy", QTN_SCHEMA_ABSENT_LEGACY, np.ones(record_count, dtype=bool)


def load_qtn(rows: Sequence[dict[str, Any]], start_tt: int, stop_tt: int) -> QtnData:
    accepted_epochs: list[np.ndarray] = []
    accepted_density: list[np.ndarray] = []
    accepted_schemas: list[np.ndarray] = []
    files: list[dict[str, Any]] = []
    all_quality_counts: Counter[int] = Counter()
    all_schema_counts: Counter[str] = Counter()
    for row in rows:
        if not row["available"]:
            files.append({"date": row["date"], "available": False, "quality_schema": "product_unavailable"})
            continue
        path = local_cdf_path(row)
        cdf = CDF(str(path))
        variables = set(cdf.cdf_info().zVariables)
        if QTN_EPOCH not in variables or QTN_DENSITY not in variables:
            raise RuntimeError(f"Required QTN variables absent in {path}")
        epoch = np.asarray(cdf.varget(QTN_EPOCH), dtype=np.int64)
        density = np.asarray(cdf.varget(QTN_DENSITY), dtype=float).reshape(-1)
        if len(density) != len(epoch):
            raise RuntimeError(f"Unexpected QTN density shape in {path}")
        quality = (
            np.asarray(cdf.varget(QTN_QUALITY)).reshape(-1).astype(np.int64)
            if QTN_QUALITY in variables else None
        )
        schema_name, schema_code, quality_good = qtn_schema_acceptance(
            str(row.get("version", "")), variables, quality, len(epoch)
        )
        in_range = (epoch >= start_tt) & (epoch < stop_tt)
        density_good = numeric_record_mask(cdf, QTN_DENSITY, density) & (density > 0.0)
        accepted = in_range & density_good & quality_good
        accepted_epochs.append(epoch[accepted])
        accepted_density.append(density[accepted])
        accepted_schemas.append(np.full(int(np.sum(accepted)), schema_code, dtype=np.int8))
        all_schema_counts[schema_name] += int(np.sum(in_range))
        if quality is not None:
            file_counts = Counter(int(x) for x in quality[in_range])
            all_quality_counts.update(file_counts)
            file_quality_counts = {str(k): int(file_counts[k]) for k in sorted(file_counts)}
        else:
            file_quality_counts = {}
        files.append(
            {
                "date": row["date"],
                "version": row.get("version"),
                "available": True,
                "quality_schema": schema_name,
                "raw_records": int(len(epoch)),
                "in_merge_range_records": int(np.sum(in_range)),
                "quality_counts": file_quality_counts,
                "metadata_invalid_or_nonpositive_records": int(np.sum(in_range & ~density_good)),
                "documented_quality_rejected_records": int(np.sum(in_range & density_good & ~quality_good)),
                "accepted_records": int(np.sum(accepted)),
                "rejected_records_total": int(np.sum(in_range & ~accepted)),
            }
        )
    if accepted_epochs:
        epoch, density, schemas = sorted_unique(
            np.concatenate(accepted_epochs), np.concatenate(accepted_density), np.concatenate(accepted_schemas)
        )
        schemas = np.asarray(schemas, dtype=np.int8)
    else:
        epoch = np.empty(0, dtype=np.int64)
        density = np.empty(0, dtype=float)
        schemas = np.empty(0, dtype=np.int8)
    diagnostics = {
        "legacy_rule": "v1.0/v2.0 without density_quality_flag: metadata-valid finite positive density",
        "present_quality_rule": "documented density quality in 1/2/4",
        "accepted_quality_values_when_present": list(QTN_ACCEPTED_QUALITY),
        "quality_counts": {str(k): int(all_quality_counts[k]) for k in sorted(all_quality_counts)},
        "quality_schema_input_record_counts": dict(sorted(all_schema_counts.items())),
        "accepted_records_after_sort_and_duplicate_removal": int(len(epoch)),
        "accepted_schema_counts": {
            "absent_legacy": int(np.sum(schemas == QTN_SCHEMA_ABSENT_LEGACY)),
            "present_documented": int(np.sum(schemas == QTN_SCHEMA_PRESENT_DOCUMENTED)),
        },
        "files": files,
    }
    return QtnData(epoch, density, schemas, diagnostics)


def interpolate_with_gap_limit(
    source_tt: np.ndarray,
    source_values: np.ndarray,
    target_tt: np.ndarray,
    max_gap_ns: int = PLASMA_PRIMARY_MAX_GAP_NS,
) -> np.ndarray:
    """Linear interpolation inside observed spans without crossing a long gap."""
    source_tt = np.asarray(source_tt, dtype=np.int64)
    values = np.asarray(source_values, dtype=float)
    target_tt = np.asarray(target_tt, dtype=np.int64)
    vector = values.ndim == 2
    output_shape = (len(target_tt), values.shape[1]) if vector else (len(target_tt),)
    output = np.full(output_shape, np.nan, dtype=float)
    finite = np.all(np.isfinite(values), axis=1) if vector else np.isfinite(values)
    x = source_tt[finite]
    y = values[finite]
    if len(x) == 0 or len(target_tt) == 0:
        return output
    x, y = sorted_unique(x, y)
    right = np.searchsorted(x, target_tt, side="left")
    exact = (right < len(x)) & (x[np.clip(right, 0, len(x) - 1)] == target_tt)
    left = right - 1
    bracketed = (left >= 0) & (right < len(x))
    safe_left = np.clip(left, 0, len(x) - 1)
    safe_right = np.clip(right, 0, len(x) - 1)
    bracketed &= (x[safe_right] - x[safe_left]) <= max_gap_ns
    valid = exact | bracketed
    origin = int(x[0])
    x_seconds = (x - origin).astype(float) / 1e9
    target_seconds = (target_tt - origin).astype(float) / 1e9
    if vector:
        for component in range(values.shape[1]):
            output[:, component] = np.interp(target_seconds, x_seconds, y[:, component], left=np.nan, right=np.nan)
        output[~valid, :] = np.nan
    else:
        output[:] = np.interp(target_seconds, x_seconds, y, left=np.nan, right=np.nan)
        output[~valid] = np.nan
    return output


def interpolate_ephemeris(ephemeris: EphemerisData, target_tt: np.ndarray) -> np.ndarray:
    target_tt = np.asarray(target_tt, dtype=np.int64)
    output = np.full(len(target_tt), np.nan, dtype=float)
    in_range = (target_tt >= ephemeris.epoch[0]) & (target_tt <= ephemeris.epoch[-1])
    origin = int(ephemeris.epoch[0])
    output[in_range] = np.interp(
        (target_tt[in_range] - origin).astype(float) / 1e9,
        (ephemeris.epoch - origin).astype(float) / 1e9,
        ephemeris.r_km,
    )
    return output


def unavailable_day_intervals(rows: Sequence[dict[str, Any]]) -> list[tuple[int, int]]:
    intervals: list[tuple[int, int]] = []
    for row in rows:
        if row["available"]:
            continue
        day = datetime.fromisoformat(str(row["date"])).replace(tzinfo=timezone.utc)
        intervals.append((datetime_to_tt2000(day), datetime_to_tt2000(day + timedelta(days=1))))
    return intervals


def centered_segment_background(
    times: np.ndarray,
    values: np.ndarray,
    max_gap_ns: int,
) -> np.ndarray:
    """Centered 10-minute sample mean on explicitly bounded valid segments.

    A background is emitted only where a valid segment reaches both edges of
    the centered interval.  ``max_gap_ns`` is named at every call so magnetic,
    300-second primary plasma, and 60-second conservative semantics cannot be
    conflated.
    """
    times = np.asarray(times, dtype=np.int64)
    values = np.asarray(values, dtype=float)
    result = np.full_like(values, np.nan, dtype=float)
    if values.ndim != 2:
        raise ValueError("centered_segment_background expects a two-dimensional array")
    valid_index = np.flatnonzero(np.all(np.isfinite(values), axis=1))
    if len(valid_index) == 0:
        return result
    split = np.flatnonzero(np.diff(times[valid_index]) > max_gap_ns) + 1
    for index_segment in np.split(valid_index, split):
        if len(index_segment) < 2:
            continue
        segment_times = times[index_segment]
        segment_values = values[index_segment]
        left = np.searchsorted(segment_times, segment_times - BACKGROUND_HALF_NS, side="left")
        right = np.searchsorted(segment_times, segment_times + BACKGROUND_HALF_NS, side="right")
        full_support = (segment_times[0] <= segment_times - BACKGROUND_HALF_NS) & (
            segment_times[-1] >= segment_times + BACKGROUND_HALF_NS
        )
        enough = (right - left) >= 2
        cumulative = np.vstack((np.zeros((1, values.shape[1])), np.cumsum(segment_values, axis=0)))
        means = (cumulative[right] - cumulative[left]) / (right - left)[:, None]
        emit = full_support & enough
        result[index_segment[emit]] = means[emit]
    return result


def interpolate_qtn_with_schema(
    qtn: QtnData,
    target_tt: np.ndarray,
    max_gap_ns: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate accepted QTN density and propagate its quality-schema provenance."""
    target_tt = np.asarray(target_tt, dtype=np.int64)
    density = interpolate_with_gap_limit(qtn.epoch, qtn.density_cm3, target_tt, max_gap_ns)
    schema = np.zeros(len(target_tt), dtype=np.int8)
    if len(qtn.epoch) == 0 or len(target_tt) == 0:
        return density, schema
    right = np.searchsorted(qtn.epoch, target_tt, side="left")
    safe_right = np.clip(right, 0, len(qtn.epoch) - 1)
    exact = (right < len(qtn.epoch)) & (qtn.epoch[safe_right] == target_tt)
    schema[exact] = qtn.quality_schema_code[safe_right[exact]]
    left = right - 1
    bracketed = (left >= 0) & (right < len(qtn.epoch)) & np.isfinite(density)
    safe_left = np.clip(left, 0, len(qtn.epoch) - 1)
    if np.any(bracketed):
        left_schema = qtn.quality_schema_code[safe_left[bracketed]]
        right_schema = qtn.quality_schema_code[safe_right[bracketed]]
        schema[bracketed] = np.where(
            left_schema == right_schema, left_schema, QTN_SCHEMA_MIXED_INTERPOLATION
        ).astype(np.int8)
    schema[~np.isfinite(density)] = 0
    return density, schema


def density_branch_at_span(
    span: SpanData,
    qtn: QtnData,
    qtn_missing_intervals: Sequence[tuple[int, int]],
    max_gap_ns: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build one declared QTN/fallback density branch at native SPAN epochs."""
    density, quality_schema = interpolate_qtn_with_schema(qtn, span.epoch, max_gap_ns)
    on_qtn_unavailable_day = np.zeros(len(span.epoch), dtype=bool)
    for start_tt, stop_tt in qtn_missing_intervals:
        on_qtn_unavailable_day |= (span.epoch >= start_tt) & (span.epoch < stop_tt)
    source = np.zeros(len(span.epoch), dtype=np.int8)
    qtn_valid = np.isfinite(density) & (density > 0.0) & ~on_qtn_unavailable_day
    source[qtn_valid] = 1
    quality_schema[~qtn_valid] = 0
    fallback = on_qtn_unavailable_day & np.isfinite(span.density_cm3) & (span.density_cm3 > 0.0)
    density[on_qtn_unavailable_day] = np.nan
    density[fallback] = span.density_cm3[fallback]
    source[fallback] = 2
    return density, source, quality_schema


def elsasser_energies(
    times: np.ndarray,
    velocity_kms: np.ndarray,
    b_at_span_nt: np.ndarray,
    density_cm3: np.ndarray,
    plasma_max_gap_ns: int,
    magnetic_term: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return z+/z- energies for one explicit magnetic-fluctuation branch."""
    velocity_ms = np.asarray(velocity_kms, dtype=float) * 1e3
    density_m3 = np.asarray(density_cm3, dtype=float) * 1e6
    if magnetic_term == "literal_delta_b_over_sqrt_rho":
        velocity_background = centered_segment_background(times, velocity_ms, plasma_max_gap_ns)
        b_background = centered_segment_background(times, b_at_span_nt, MAG_MAX_GAP_NS)
        delta_v = velocity_ms - velocity_background
        delta_b_t = (b_at_span_nt - b_background) * 1e-9
        with np.errstate(invalid="ignore", divide="ignore"):
            magnetic_velocity = delta_b_t / np.sqrt(MU0 * PROTON_MASS_KG * density_m3[:, None])
    elif magnetic_term == "delta_va_diagnostic":
        with np.errstate(invalid="ignore", divide="ignore"):
            va_ms = (b_at_span_nt * 1e-9) / np.sqrt(MU0 * PROTON_MASS_KG * density_m3[:, None])
        combined = np.column_stack((velocity_ms, va_ms))
        background = centered_segment_background(times, combined, plasma_max_gap_ns)
        delta_v = velocity_ms - background[:, :3]
        magnetic_velocity = va_ms - background[:, 3:]
    else:
        raise ValueError(f"unknown Elsasser magnetic term {magnetic_term!r}")
    z_plus = delta_v - magnetic_velocity
    z_minus = delta_v + magnetic_velocity
    plus_energy = np.sum(z_plus**2, axis=1)
    minus_energy = np.sum(z_minus**2, axis=1)
    finite = np.isfinite(plus_energy) & np.isfinite(minus_energy)
    plus_energy[~finite] = np.nan
    minus_energy[~finite] = np.nan
    return plus_energy, minus_energy


def prepare_cross_helicity(
    fields: FieldsData,
    span: SpanData,
    qtn: QtnData,
    qtn_missing_intervals: Sequence[tuple[int, int]],
) -> CrossHelicityData:
    if len(span.epoch) == 0:
        empty = np.empty(0, dtype=float)
        empty_i = np.empty(0, dtype=np.int8)
        return CrossHelicityData(
            empty, empty.copy(), empty.copy(), empty.copy(), empty.copy(), empty.copy(),
            empty_i, empty_i.copy(), empty_i.copy(), empty_i.copy(), {"native_span_records": 0}
        )

    # Match the exact 60 s missing-bin magnetic boundary: populated bin centers
    # around 120 absent half-second bins are 60.5 s apart.
    b_at_span_nt = interpolate_with_gap_limit(
        fields.center_tt, fields.b_grid_nt, span.epoch, MAG_MAX_GAP_NS + B_BIN_NS
    )
    primary_density, primary_source, primary_schema = density_branch_at_span(
        span, qtn, qtn_missing_intervals, PLASMA_PRIMARY_MAX_GAP_NS
    )
    strict_density, strict_source, strict_schema = density_branch_at_span(
        span, qtn, qtn_missing_intervals, PLASMA_CONSERVATIVE_MAX_GAP_NS
    )
    primary_plus, primary_minus = elsasser_energies(
        span.epoch, span.velocity_kms, b_at_span_nt, primary_density,
        PLASMA_PRIMARY_MAX_GAP_NS, "literal_delta_b_over_sqrt_rho"
    )
    delta_va_plus, delta_va_minus = elsasser_energies(
        span.epoch, span.velocity_kms, b_at_span_nt, primary_density,
        PLASMA_PRIMARY_MAX_GAP_NS, "delta_va_diagnostic"
    )
    strict_plus, strict_minus = elsasser_energies(
        span.epoch, span.velocity_kms, b_at_span_nt, strict_density,
        PLASMA_CONSERVATIVE_MAX_GAP_NS, "literal_delta_b_over_sqrt_rho"
    )
    diagnostics = {
        "native_span_records": int(len(span.epoch)),
        "b_aligned_records_magnetic_60s": int(np.sum(np.all(np.isfinite(b_at_span_nt), axis=1))),
        "primary_plasma_max_gap_seconds": PLASMA_PRIMARY_MAX_GAP_SECONDS,
        "conservative_plasma_max_gap_seconds": PLASMA_CONSERVATIVE_MAX_GAP_SECONDS,
        "primary_qtn_density_records_at_span": int(np.sum(primary_source == 1)),
        "primary_span_fallback_density_records": int(np.sum(primary_source == 2)),
        "primary_missing_density_records": int(np.sum(primary_source == 0)),
        "primary_literal_energy_records_after_centered_background": int(
            np.sum(np.isfinite(primary_plus) & np.isfinite(primary_minus))
        ),
        "primary_delta_va_diagnostic_energy_records": int(
            np.sum(np.isfinite(delta_va_plus) & np.isfinite(delta_va_minus))
        ),
        "strict60_qtn_density_records_at_span": int(np.sum(strict_source == 1)),
        "strict60_span_fallback_density_records": int(np.sum(strict_source == 2)),
        "strict60_missing_density_records": int(np.sum(strict_source == 0)),
        "strict60_literal_energy_records_after_centered_background": int(
            np.sum(np.isfinite(strict_plus) & np.isfinite(strict_minus))
        ),
        "background_seconds": BACKGROUND_SECONDS,
        "primary_magnetic_term": "delta(B)/sqrt(mu0*m_p*n_p)",
        "diagnostic_magnetic_term": "delta(B/sqrt(mu0*m_p*n_p)) = delta(V_A)",
    }
    return CrossHelicityData(
        primary_plus, primary_minus, delta_va_plus, delta_va_minus,
        strict_plus, strict_minus, primary_source, primary_schema,
        strict_source, strict_schema, diagnostics
    )


def longest_false_run(valid: np.ndarray) -> int:
    missing = ~np.asarray(valid, dtype=bool)
    if not np.any(missing):
        return 0
    padded = np.concatenate(([False], missing, [False])).astype(np.int8)
    edges = np.diff(padded)
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    return int(np.max(stops - starts))


def prepare_b_window(window: np.ndarray) -> tuple[np.ndarray | None, dict[str, Any]]:
    window = np.asarray(window, dtype=float)
    complete = np.all(np.isfinite(window), axis=1)
    coverage = float(np.mean(complete)) if len(complete) else 0.0
    longest = longest_false_run(complete)
    metrics: dict[str, Any] = {
        "spectrum_status": "ok",
        "b_bins_expected": int(len(window)),
        "b_bins_initial_valid": int(np.sum(complete)),
        "b_coverage_fraction": coverage,
        "b_max_missing_run_seconds": float(longest * B_DT_SECONDS),
        "b_interpolated_bins": 0,
    }
    if len(window) != WINDOW_BINS:
        metrics["spectrum_status"] = "wrong_bin_count"
        return None, metrics
    if coverage < MIN_B_COVERAGE:
        metrics["spectrum_status"] = "b_coverage_below_95_percent"
        return None, metrics
    if not complete[0] or not complete[-1]:
        metrics["spectrum_status"] = "b_edge_gap_not_internal"
        return None, metrics
    if longest * B_DT_SECONDS > MAG_MAX_GAP_SECONDS:
        metrics["spectrum_status"] = "b_gap_over_60_seconds"
        return None, metrics
    filled = window.copy()
    if not np.all(complete):
        x = np.arange(len(window), dtype=float)
        for component in range(3):
            good = np.isfinite(filled[:, component])
            filled[:, component] = np.interp(x, x[good], filled[good, component])
        metrics["b_interpolated_bins"] = int(np.sum(~complete))
    if not np.all(np.isfinite(filled)):
        raise AssertionError("accepted B window is not finite after bounded interpolation")
    return filled, metrics


def magnetic_mask_sensitivity_metrics(bin_count: np.ndarray, label: str) -> dict[str, Any]:
    """Apply the same conservative MAG completeness rule to a flag sensitivity."""
    valid = np.asarray(bin_count) > 0
    coverage = float(np.mean(valid)) if len(valid) else 0.0
    longest_seconds = float(longest_false_run(valid) * B_DT_SECONDS)
    passes = bool(
        len(valid) == WINDOW_BINS
        and coverage >= MIN_B_COVERAGE
        and valid[0]
        and valid[-1]
        and longest_seconds <= MAG_MAX_GAP_SECONDS
    )
    return {
        f"b_{label}_initial_valid_bins": int(np.sum(valid)),
        f"b_{label}_coverage_fraction": coverage,
        f"b_{label}_max_missing_run_seconds": longest_seconds,
        f"passes_b_{label}_sensitivity": passes,
    }


def nearest_discrete_energy_frequency(frequency: np.ndarray, psd: np.ndarray, quantile: float) -> float:
    weights = np.asarray(frequency, dtype=float) * np.asarray(psd, dtype=float)
    total = float(np.sum(weights))
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("non-positive discrete f*P energy")
    cumulative = np.cumsum(weights) / total
    index = int(np.argmin(np.abs(cumulative - quantile)))
    return float(frequency[index])


def discrete_factor_metrics(frequency: np.ndarray, psd: np.ndarray) -> dict[str, Any]:
    """One shared 25/75/geometric-midpoint routine for real and synthetic PSDs."""
    frequency = np.asarray(frequency, dtype=float)
    psd = np.asarray(psd, dtype=float)
    good = np.isfinite(frequency) & (frequency > 0.0) & np.isfinite(psd) & (psd > 0.0)
    frequency, psd = frequency[good], psd[good]
    order = np.argsort(frequency)
    frequency, psd = frequency[order], psd[order]
    if len(frequency) < 2:
        raise ValueError("fewer than two trusted positive PSD frequencies")
    f25 = nearest_discrete_energy_frequency(frequency, psd, 0.25)
    f75 = nearest_discrete_energy_frequency(frequency, psd, 0.75)
    f_mid = math.sqrt(f25 * f75)
    weights = frequency * psd
    f_peak = float(frequency[int(np.argmax(weights))])
    if not (frequency[0] <= f25 <= f75 <= frequency[-1]):
        raise AssertionError("discrete energy boundaries are unordered")
    return {
        "trusted_frequency_count": int(len(frequency)),
        "trusted_frequency_min_hz": float(frequency[0]),
        "trusted_frequency_max_hz": float(frequency[-1]),
        "f25_hz_discrete": f25,
        "f75_hz_discrete": f75,
        "f_mid_hz": f_mid,
        "period_mid_seconds": 1.0 / f_mid,
        "f_peak_hz": f_peak,
        "period_peak_seconds": 1.0 / f_peak,
    }


def coi_threshold_periods(
    scales: np.ndarray,
    frequencies: np.ndarray,
    mode: str,
) -> np.ndarray:
    if mode == PRIMARY_COI_MODE:
        return 1.0 / np.asarray(frequencies, dtype=float)
    if mode == SCALE_COI_SENSITIVITY_MODE:
        return np.asarray(scales, dtype=float)
    raise ValueError(f"unknown COI mode {mode!r}")


def morlet_trace_metrics(
    b_window: np.ndarray,
    dt: float = B_DT_SECONDS,
    coi_mode: str = PRIMARY_COI_MODE,
) -> dict[str, Any]:
    """Direct-window Morlet trace PSD with explicit period-COI primary semantics."""
    mother = pycwt.Morlet(MORLET_OMEGA0)
    psd_sum: np.ndarray | None = None
    reference_scales: np.ndarray | None = None
    reference_freqs: np.ndarray | None = None
    reference_coi: np.ndarray | None = None
    thresholds: np.ndarray | None = None
    for component in range(3):
        wave, scales, freqs, coi, _, _ = pycwt.cwt(
            np.asarray(b_window[:, component], dtype=float), dt, WAVELET_DJ, wavelet=mother
        )
        if component == 0:
            reference_scales = np.asarray(scales, dtype=float)
            reference_freqs = np.asarray(freqs, dtype=float)
            reference_coi = np.asarray(coi, dtype=float)
            thresholds = coi_threshold_periods(reference_scales, reference_freqs, coi_mode)
            psd_sum = np.zeros_like(reference_freqs)
        else:
            if not np.array_equal(scales, reference_scales) or not np.array_equal(freqs, reference_freqs):
                raise AssertionError("PyCWT component grids differ")
        assert psd_sum is not None and reference_coi is not None and thresholds is not None
        for scale_index, threshold in enumerate(thresholds):
            inside = reference_coi > threshold
            if np.any(inside):
                psd_sum[scale_index] += float(np.mean(np.abs(wave[scale_index, inside]) ** 2)) * (2.0 * dt)

    assert psd_sum is not None and reference_scales is not None
    assert reference_freqs is not None and reference_coi is not None and thresholds is not None
    inside_fraction = np.asarray([np.mean(reference_coi > value) for value in thresholds], dtype=float)
    trusted = (
        np.isfinite(reference_freqs) & (reference_freqs > 0.0)
        & np.isfinite(psd_sum) & (psd_sum >= 0.0)
        & (inside_fraction >= MIN_INSIDE_COI_FRACTION)
    )
    metrics = discrete_factor_metrics(reference_freqs[trusted], psd_sum[trusted])
    metrics["coi_mode"] = coi_mode
    return metrics


def synthetic_power_law_metrics(coi_mode: str = PRIMARY_COI_MODE) -> dict[str, Any]:
    """Four-hour f^-5/3 gate on the exact production grid and factor routine."""
    mother = pycwt.Morlet(MORLET_OMEGA0)
    wave, scales, frequencies, coi, _, _ = pycwt.cwt(
        np.zeros(WINDOW_BINS, dtype=float), B_DT_SECONDS, WAVELET_DJ, wavelet=mother
    )
    del wave
    thresholds = coi_threshold_periods(scales, frequencies, coi_mode)
    inside_fraction = np.asarray([np.mean(coi > value) for value in thresholds], dtype=float)
    trusted = inside_fraction >= MIN_INSIDE_COI_FRACTION
    power = np.asarray(frequencies[trusted], dtype=float) ** (-5.0 / 3.0)
    result = discrete_factor_metrics(np.asarray(frequencies)[trusted], power)
    result["coi_mode"] = coi_mode
    result["period_mid_minutes"] = float(result["period_mid_seconds"]) / 60.0
    return result


def support_max_gap_seconds(valid_times: np.ndarray, start_tt: int, end_tt: int) -> float | None:
    times = np.asarray(valid_times, dtype=np.int64)
    times = times[(times >= start_tt) & (times < end_tt)]
    if len(times) == 0:
        return None
    pieces = [float(times[0] - start_tt), float(end_tt - times[-1])]
    if len(times) > 1:
        pieces.append(float(np.max(np.diff(times))))
    return max(pieces) / 1e9


def window_bounds(array: np.ndarray, start_tt: int, end_tt: int) -> tuple[int, int]:
    return int(np.searchsorted(array, start_tt, side="left")), int(np.searchsorted(array, end_tt, side="left"))


def empty_row() -> dict[str, Any]:
    return {field: None for field in CSV_FIELDS}


def energy_ratio(plus: np.ndarray, minus: np.ndarray) -> float | None:
    valid = np.isfinite(plus) & np.isfinite(minus) & ((plus + minus) > 0.0)
    if int(np.sum(valid)) < 2:
        return None
    plus_sum = float(np.sum(plus[valid]))
    minus_sum = float(np.sum(minus[valid]))
    denominator = plus_sum + minus_sum
    value = (plus_sum - minus_sum) / denominator if denominator > 0.0 else math.nan
    if not math.isfinite(value) or abs(value) > 1.0 + 1e-12:
        return None
    return min(1.0, max(-1.0, value))


def apply_decision_columns(row: dict[str, Any]) -> None:
    """Populate independent printed, primary, conservative, and panel decisions."""
    ratio = row.get("t_adv_relative_std")
    ratio_pass = bool(
        ratio is not None and math.isfinite(float(ratio))
        and TADV_RATIO_MIN < float(ratio) < TADV_RATIO_MAX
    )
    primary_tadv = bool(row.get("spectrum_status") == "ok" and ratio_pass)
    tadv_gap = row.get("t_adv_support_max_gap_seconds")
    conservative_tadv = bool(
        primary_tadv and tadv_gap is not None
        and float(tadv_gap) <= PLASMA_CONSERVATIVE_MAX_GAP_SECONDS
    )
    row["passes_t_adv_ratio"] = ratio_pass
    row["passes_t_adv_primary"] = primary_tadv
    row["passes_t_adv_conservative"] = conservative_tadv
    row["passes_t_adv_cut"] = primary_tadv  # renderer-compatibility alias

    abs_sigma = row.get("abs_sigma_c")
    sigma_numeric_primary = bool(
        row.get("sigma_c_status") == "ok" and abs_sigma is not None
        and float(abs_sigma) > SIGMA_C_ABS_MIN
    )
    fallback_samples = int(row.get("sigma_span_fallback_samples") or 0)
    qtn_samples = int(row.get("sigma_qtn_samples") or 0)
    qtn_fraction = row.get("qtn_coverage_fraction")
    qtn_coverage = bool(
        qtn_fraction is not None and math.isfinite(float(qtn_fraction))
        and float(qtn_fraction) > QTN_COVERAGE_THRESHOLD
    )
    row["passes_qtn_coverage"] = qtn_coverage
    primary_qtn = bool(
        primary_tadv and sigma_numeric_primary and qtn_coverage and fallback_samples == 0
    )
    any_density = bool(primary_tadv and sigma_numeric_primary and (qtn_samples + fallback_samples) > 0)
    strict_abs = row.get("abs_sigma_c_strict_60s")
    conservative_qtn = bool(
        conservative_tadv
        and row.get("sigma_c_strict_60s_status") == "ok"
        and strict_abs is not None and float(strict_abs) > SIGMA_C_ABS_MIN
        and qtn_samples > 0 and fallback_samples == 0
    )
    row["passes_abs_sigma_c_primary_qtn"] = primary_qtn
    row["passes_abs_sigma_c_any_density_sensitivity"] = any_density
    row["passes_abs_sigma_c_conservative_60s_qtn"] = conservative_qtn
    row["passes_abs_sigma_c_cut"] = primary_qtn


def process_window(
    encounter: str,
    window_index: int,
    start_dt: datetime,
    fingerprint: str,
    fields: FieldsData,
    span: SpanData,
    ephemeris: EphemerisData,
    cross: CrossHelicityData,
) -> dict[str, Any]:
    end_dt = start_dt + timedelta(seconds=WINDOW_SECONDS)
    start_tt = datetime_to_tt2000(start_dt)
    end_tt = datetime_to_tt2000(end_dt)
    row = empty_row()
    row.update(
        {
            "schema_version": METHOD_VERSION,
            "run_fingerprint": fingerprint,
            "encounter": encounter,
            "window_index": int(window_index),
            "window_start_utc": iso_z(start_dt),
            "window_end_utc": iso_z(end_dt),
            "window_start_tt2000": int(start_tt),
            "window_end_tt2000": int(end_tt),
        }
    )

    e0, e1 = window_bounds(ephemeris.epoch, start_tt, end_tt)
    r_samples = ephemeris.r_km[e0:e1]
    row["horizons_samples"] = int(len(r_samples))
    if len(r_samples):
        r_mean = float(np.mean(r_samples))
        row["r_mean_km"] = r_mean
        row["r_mean_rsun"] = r_mean / SOLAR_RADIUS_KM

    s0, s1 = window_bounds(span.epoch, start_tt, end_tt)
    span_epoch = span.epoch[s0:s1]
    span_velocity = span.velocity_kms[s0:s1]
    span_quality = span.quality[s0:s1]
    row["span_window_records"] = int(len(span_epoch))
    row["span_quality_counts_json"] = compact_json(quality_counts(span_quality))
    r_at_span = interpolate_ephemeris(ephemeris, span_epoch)
    vr = span_velocity[:, 0] if len(span_velocity) else np.empty(0)
    tadv_valid = np.isfinite(vr) & (vr > 0.0) & np.isfinite(r_at_span) & (r_at_span > SOLAR_RADIUS_KM)
    tadv_times = span_epoch[tadv_valid]
    tadv = (r_at_span[tadv_valid] - SOLAR_RADIUS_KM) / vr[tadv_valid]
    row["span_vr_valid_samples"] = int(len(tadv))
    row["t_adv_support_fraction"] = float(len(tadv) / len(span_epoch)) if len(span_epoch) else 0.0
    tadv_gap = support_max_gap_seconds(tadv_times, start_tt, end_tt)
    row["t_adv_support_max_gap_seconds"] = tadv_gap
    if len(tadv) < 2:
        row["t_adv_status"] = "fewer_than_two_valid_span_samples"
    else:
        mean_tadv = float(np.mean(tadv))
        std_tadv = float(np.std(tadv, ddof=1))
        ratio = std_tadv / mean_tadv if mean_tadv > 0.0 else math.nan
        row["t_adv_mean_seconds"] = finite_or_none(mean_tadv)
        row["t_adv_sample_std_seconds"] = finite_or_none(std_tadv)
        row["t_adv_relative_std"] = finite_or_none(ratio)
        row["t_adv_status"] = "ok" if math.isfinite(ratio) else "nonfinite_relative_std"

    q0, q1 = window_bounds(fields.quality_epoch, start_tt, end_tt)
    window_flags = fields.quality_flags[q0:q1]
    row["fields_quality_counts_json"] = compact_json(quality_counts(window_flags))
    row["fields_nonzero_quality_records"] = int(np.sum(window_flags != 0))
    row["fields_product_relevant_quality_records"] = int(
        np.sum((window_flags & FIELDS_MAG_RELEVANT_SENSITIVITY_MASK) != 0)
    )
    row["fields_missing_quality_records"] = max(0, int(WINDOW_SECONDS // 60) - len(window_flags))

    offset_ns = start_tt - fields.start_tt
    if offset_ns < 0 or offset_ns % B_BIN_NS:
        b0 = -1
        b_window = np.empty((0, 3), dtype=float)
        strict_window = np.empty(0, dtype=np.int32)
        product_window = np.empty(0, dtype=np.int32)
    else:
        b0 = int(offset_ns // B_BIN_NS)
        b_window = fields.b_grid_nt[b0 : b0 + WINDOW_BINS]
        strict_window = fields.strict_zero_bin_count[b0 : b0 + WINDOW_BINS]
        product_window = fields.product_relevant_bin_count[b0 : b0 + WINDOW_BINS]
    row.update(magnetic_mask_sensitivity_metrics(strict_window, "strict_zero"))
    row.update(magnetic_mask_sensitivity_metrics(product_window, "product_relevant"))
    filled_b, b_metrics = prepare_b_window(b_window)
    row.update(b_metrics)
    if filled_b is not None:
        try:
            row.update(morlet_trace_metrics(filled_b, coi_mode=PRIMARY_COI_MODE))
        except ValueError as exc:
            row["spectrum_status"] = f"wavelet_no_metric:{exc}"

    primary_plus = cross.primary_plus_energy[s0:s1]
    primary_minus = cross.primary_minus_energy[s0:s1]
    primary_source = cross.primary_density_source[s0:s1]
    primary_schema = cross.primary_quality_schema[s0:s1]
    energy_valid = np.isfinite(primary_plus) & np.isfinite(primary_minus) & ((primary_plus + primary_minus) > 0.0)
    energy_times = span_epoch[energy_valid]
    sigma_gap = support_max_gap_seconds(energy_times, start_tt, end_tt)
    support_samples = int(np.sum(energy_valid))
    row["sigma_c_support_samples"] = support_samples
    row["sigma_c_support_fraction"] = float(support_samples / len(span_epoch)) if len(span_epoch) else 0.0
    row["sigma_c_support_max_gap_seconds"] = sigma_gap

    qtn_samples = int(np.sum(primary_source == 1))
    fallback_samples = int(np.sum(primary_source == 2))
    unsupported_samples = int(np.sum(primary_source == 0))
    row["sigma_qtn_samples"] = qtn_samples
    row["sigma_qtn_absent_legacy_samples"] = int(
        np.sum((primary_source == 1) & (primary_schema == QTN_SCHEMA_ABSENT_LEGACY))
    )
    row["sigma_qtn_present_documented_samples"] = int(
        np.sum((primary_source == 1) & (primary_schema == QTN_SCHEMA_PRESENT_DOCUMENTED))
    )
    row["sigma_qtn_mixed_schema_samples"] = int(
        np.sum((primary_source == 1) & (primary_schema == QTN_SCHEMA_MIXED_INTERPOLATION))
    )
    row["sigma_span_fallback_samples"] = fallback_samples
    row["sigma_unsupported_samples"] = unsupported_samples
    row["qtn_coverage_fraction"] = (
        float(qtn_samples / len(span_epoch)) if len(span_epoch) else 0.0
    )
    if qtn_samples and fallback_samples:
        row["density_source"] = "mixed_qtn_and_explicit_span_fallback"
    elif fallback_samples:
        row["density_source"] = "span_fallback_qtn_product_unavailable"
    elif qtn_samples:
        row["density_source"] = "qtn_only"
    else:
        row["density_source"] = "unavailable"
    schema_names: set[str] = set()
    if np.any(primary_schema == QTN_SCHEMA_ABSENT_LEGACY):
        schema_names.add("absent_legacy")
    if np.any(primary_schema == QTN_SCHEMA_PRESENT_DOCUMENTED):
        schema_names.add("present_documented")
    if np.any(primary_schema == QTN_SCHEMA_MIXED_INTERPOLATION):
        schema_names.add("mixed_interpolation")
    row["density_quality_schema"] = "+".join(sorted(schema_names)) if schema_names else "not_qtn"

    sigma = energy_ratio(primary_plus, primary_minus)
    if support_samples < 2:
        row["sigma_c_status"] = "fewer_than_two_valid_energy_samples"
    elif sigma is None:
        row["sigma_c_status"] = "invalid_energy_ratio"
    else:
        row["sigma_c"] = sigma
        row["abs_sigma_c"] = abs(sigma)
        row["sigma_c_raw_sign"] = -1 if sigma < 0 else (1 if sigma > 0 else 0)
        row["sigma_c_status"] = (
            "support_gap_over_300_seconds"
            if sigma_gap is None or sigma_gap > PLASMA_PRIMARY_MAX_GAP_SECONDS else "ok"
        )
    delta_va_sigma = energy_ratio(
        cross.delta_va_plus_energy[s0:s1], cross.delta_va_minus_energy[s0:s1]
    )
    row["sigma_c_delta_va_diagnostic"] = delta_va_sigma
    row["abs_sigma_c_delta_va_diagnostic"] = abs(delta_va_sigma) if delta_va_sigma is not None else None

    strict_plus = cross.strict60_plus_energy[s0:s1]
    strict_minus = cross.strict60_minus_energy[s0:s1]
    strict_valid = np.isfinite(strict_plus) & np.isfinite(strict_minus) & ((strict_plus + strict_minus) > 0.0)
    strict_times = span_epoch[strict_valid]
    strict_gap = support_max_gap_seconds(strict_times, start_tt, end_tt)
    strict_samples = int(np.sum(strict_valid))
    strict_sigma = energy_ratio(strict_plus, strict_minus)
    row["sigma_c_strict_60s_support_samples"] = strict_samples
    row["sigma_c_strict_60s_support_fraction"] = float(strict_samples / len(span_epoch)) if len(span_epoch) else 0.0
    row["sigma_c_strict_60s_support_max_gap_seconds"] = strict_gap
    row["sigma_c_strict_60s"] = strict_sigma
    row["abs_sigma_c_strict_60s"] = abs(strict_sigma) if strict_sigma is not None else None
    if strict_samples < 2:
        row["sigma_c_strict_60s_status"] = "fewer_than_two_valid_energy_samples"
    elif strict_sigma is None:
        row["sigma_c_strict_60s_status"] = "invalid_energy_ratio"
    elif strict_gap is None or strict_gap > PLASMA_CONSERVATIVE_MAX_GAP_SECONDS:
        row["sigma_c_strict_60s_status"] = "support_gap_over_60_seconds"
    else:
        row["sigma_c_strict_60s_status"] = "ok"

    apply_decision_columns(row)
    reasons: list[str] = []
    if row["spectrum_status"] != "ok":
        reasons.append(str(row["spectrum_status"]))
    if row["t_adv_status"] != "ok":
        reasons.append(str(row["t_adv_status"]))
    elif not row["passes_t_adv_ratio"]:
        reasons.append("outside_strict_t_adv_relative_std_cut")
    row["reject_reasons"] = ";".join(reasons)
    row["analysis_status"] = (
        "retained_t_adv_primary" if row["passes_t_adv_primary"] else "rejected_t_adv_or_spectrum"
    )
    return row



