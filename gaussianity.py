"""Native-sample Gaussianity screening: Huang et al. (2024), ApJL 973 L26.

Figures 1/3, mixed native products. Grid spacing, log-space OLS, histogram bins,
Gaussian bin integration, reference radius, and ephemeris interpolation are
explicit assumptions, not a published automatic coronal-hole classifier.
"""
from __future__ import annotations

import argparse
import csv
import inspect
import json
import time
import traceback
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import cdflib
import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.special import ndtr
from scipy.ndimage import median_filter

from .cache_identity import digest, sha
from .cache_io import save_arrays
from .config import PROJECT, utc
from .data import Archive, bin_mean
from .magnetic import utc_ticks
from .magnetic import quarter_spec, read_full
from .video import atomic_replace
from .trajectory import draw_solar_grid, draw_sun_symbol
from .style import FONT_SIZES

METHOD = "huang-gaussianity-long-native-mean-radius-v3"
PAPER = "10.3847/2041-8213/ad72f1"
MAG = "psp_fld_l2_mag_RTN_4_Sa_per_Cyc"
FULL_MAG = "psp_fld_l2_mag_RTN"
COMPLETE_METHOD = "huang-gaussianity-mixed-native-mean-radius-v3"
FIT_CORRELATION_SECONDS = 3600.
ASSUMPTIONS = {
    "grid": "30-minute centers, 1-192-hour windows, delta_window = 2 * delta_center; configurable and not fully specified in the paper",
    "products": "Appendix C: native mag_rtn at durations <=24 h; native mag_rtn_4_per_cyc at durations >24 h; no filtering or averaging",
    "fit": "Equal native-sample weights; OLS ln(B) against ln(R); fit every window independently",
    "fit_uncertainty": "Selected-fit +/- is an elapsed-time HAC sandwich standard error with a Bartlett kernel and 3600-second bandwidth; native regression scores, no resampling, N/(N-2) correction. Also export 900/10800-second sensitivity and independent-sample OLS errors. Bandwidths are explicit implementation assumptions, not specified by the paper; longer-range dependence and model/systematic errors are not covered",
    "fit_inset": "All valid native samples in the selected interval; rasterized points for export; no display thinning",
    "reference_radius": "Interval arithmetic mean radius at valid native magnetic samples, as in Figures 1/3 legends; an explicit fixed radius remains available for reproducibility",
    "normalization_numerics": "Evaluate in log space and rescale before moments to prevent overflow; no exponent cutoff",
    "histogram": "200 equal bins within +/-5 population standard deviations; configurable bin count",
    "gaussian": "Gaussian probability integrated over identical bin edges; both distributions renormalized over +/-5 sigma",
    "ephemeris": "Linear radius interpolation from 60-second reconstructed SPICE geometry; no extrapolation",
    "gaps": "Discard invalid magnetic records as in Appendix C; report gaps/coverage without an added coverage acceptance threshold",
    "coverage": "Elapsed valid-sample support; local cadence is the median of 31 adjacent timestamp spacings, gaps exceed 1.5 times local cadence; diagnostic assumption, not a paper selection rule",
    "selection": "User-supplied boundaries for visual review; no automatic minima or coronal-hole acceptance threshold",
    "presentation": "One-minute min/max envelopes and means for magnetic context only; native samples for all statistics",
}


@dataclass(frozen=True)
class GaussianitySettings:
    center_step_minutes: float = 30
    minimum_window_hours: float = 1
    maximum_window_hours: float = 192
    histogram_bins: int = 200
    reference_radius_rsun: float | None = None
    ephemeris_step_seconds: float = 60

    def __post_init__(self):
        values = (self.center_step_minutes, self.minimum_window_hours,
                  self.maximum_window_hours, self.ephemeris_step_seconds)
        if self.reference_radius_rsun is not None:
            values += (self.reference_radius_rsun,)
        if not all(np.isfinite(x) and x > 0 for x in values):
            raise ValueError("Gaussianity settings must be finite and positive.")
        if self.maximum_window_hours < self.minimum_window_hours:
            raise ValueError("Maximum window must be >= minimum window.")
        if not isinstance(self.histogram_bins, int) or self.histogram_bins < 2:
            raise ValueError("histogram_bins must be an integer >= 2.")


@dataclass(frozen=True)
class GaussianityResult:
    output_dir: Path
    figures: dict
    window_table: Path
    selection_table: Path
    manifest: Path
    validation_report: Path


def _write_json(path, value):
    temporary = Path(path).with_suffix(".partial.json")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False, default=str), encoding="utf8")
    atomic_replace(temporary, path)


def _valid_records(cdf, name, values):
    """Apply official numeric metadata, without an invented generic flag mask."""
    valid = np.isfinite(values)
    attrs = cdf.varattsget(name)
    if "FILLVAL" in attrs:
        valid &= values != np.asarray(attrs["FILLVAL"])
    if "VALIDMIN" in attrs:
        valid &= values >= np.asarray(attrs["VALIDMIN"])
    if "VALIDMAX" in attrs:
        valid &= values <= np.asarray(attrs["VALIDMAX"])
    return valid if valid.ndim == 1 else valid.all(axis=1)


def _load_magnetic(archive, start, end):
    timestamps, vectors, diagnostics = [], [], []
    days = np.arange(start.astype("datetime64[D]"),
                     (end - np.timedelta64(1, "ns")).astype("datetime64[D]") + np.timedelta64(1, "D"))
    for day in days:
        cdf = archive.daily("mag", day)
        b = np.asarray(cdf.varget(MAG), dtype=float)
        t = utc_ticks(cdf, cdf.varattsget(MAG)["DEPEND_0"]).astype("datetime64[ns]")
        if b.shape != (len(t), 3) or np.any(np.diff(t) <= np.timedelta64(0, "ns")):
            raise ValueError(f"Malformed/nonmonotonic native MAG: {day}")
        good = _valid_records(cdf, MAG, b)
        b[~good] = np.nan
        inside = (t >= start) & (t < end)
        flags = "psp_fld_l2_quality_flags"
        counts = {}
        if flags in cdf.cdf_info().zVariables:
            values, n = np.unique(cdf.varget(flags), return_counts=True)
            counts = {str(int(v)): int(k) for v, k in zip(values, n)}
        diagnostics.append(dict(day=str(day), records=int(inside.sum()),
                                invalid_records=int((inside & ~good).sum()), quality_flags_report_only=counts))
        timestamps.append(t[inside])
        vectors.append(b[inside])
        print(f"Loaded native reduced MAG {day}", flush=True)
    t, b = np.concatenate(timestamps), np.concatenate(vectors)
    if len(t) < 2 or np.any(np.diff(t) <= np.timedelta64(0, "ns")):
        raise ValueError("Insufficient or overlapping native magnetic timestamps.")
    return t, np.linalg.norm(b, axis=1), b[:, 0], diagnostics


def _geometry(archive, start, end, settings):
    archive.prepare_kernels()
    step = np.timedelta64(round(settings.ephemeris_step_seconds * 1e9), "ns")
    t = np.unique(np.r_[np.arange(start, end, step), end])
    xyz = archive.positions(t)
    radius = np.linalg.norm(xyz, axis=1)
    # Midpoints test interpolation, rather than testing only interpolation nodes.
    indices = np.unique(np.linspace(0, len(t) - 2, min(64, len(t) - 1), dtype=int))
    check_t = t[indices] + (t[indices + 1] - t[indices]) // 2
    direct = np.linalg.norm(archive.positions(check_t), axis=1)
    interpolated = np.interp(check_t.astype("int64"), t.astype("int64"), radius)
    error = float(np.max(np.abs(interpolated / direct - 1)))
    report = dict(points=len(check_t), maximum_relative_radius_error=error,
                  engineering_tolerance=1e-5, passed=error < 1e-5)
    if not report["passed"]:
        raise ValueError(f"Radius interpolation validation failed: {report}; decrease ephemeris_step_seconds.")
    return dict(t=t, xyz=xyz, radius=radius), report


def _load_wind(archive, start, end):
    timestamps, speed, unavailable = [], [], []
    days = np.arange(start.astype("datetime64[D]"),
                     (end - np.timedelta64(1, "ns")).astype("datetime64[D]") + np.timedelta64(1, "D"))
    from urllib.error import HTTPError
    for day in days:
        try:
            cdf = archive.daily("spi", day)
        except FileNotFoundError as error:
            unavailable.append(dict(day=str(day), reason=str(error)))
            continue
        except HTTPError as error:
            if error.code not in (401, 403, 404):
                raise
            unavailable.append(dict(day=str(day), reason=str(error)))
            continue
        values = np.asarray(cdf.varget("VEL_RTN_SUN"), dtype=float)
        good = _valid_records(cdf, "VEL_RTN_SUN", values)
        vr = values[:, 0].copy()
        vr[~good | (vr <= 0)] = np.nan
        t = cdflib.cdfepoch.to_datetime(cdf.varget("Epoch"))
        timestamps.append(t)
        speed.append(vr)
    grid = np.arange(start, end, np.timedelta64(600, "s")) + np.timedelta64(300, "s")
    means = bin_mean(np.concatenate(timestamps), np.concatenate(speed), 600, start, end) if timestamps else np.full(len(grid), np.nan)
    return dict(t=grid, vr=means, unavailable=unavailable)


def _window_grid(start, end, settings):
    step = np.timedelta64(round(settings.center_step_minutes * 60e9), "ns")
    minimum = np.timedelta64(round(settings.minimum_window_hours * 3600e9), "ns")
    maximum = np.timedelta64(round(settings.maximum_window_hours * 3600e9), "ns")
    if end - start < minimum:
        raise ValueError("Search interval cannot contain a complete minimum-duration long window.")
    centers = np.arange(start + minimum // 2, end - minimum // 2 + np.timedelta64(1, "ns"), step)
    durations = np.arange(minimum, min(maximum, end - start) + np.timedelta64(1, "ns"), 2 * step)
    supported = ((centers[None, :] - durations[:, None] // 2 >= start) &
                 (centers[None, :] + durations[:, None] // 2 <= end))
    return centers, durations, supported


def _regression_prefix(b, r, path=None):
    # Center before cumulative sums to reduce cancellation in nearby windows.
    shape = (4, len(b) + 1)
    prefix = (np.lib.format.open_memmap(path, mode="w+", dtype="float64", shape=shape)
              if path is not None else np.empty(shape))
    prefix[:, 0] = 0
    x, y = prefix[0, 1:], prefix[1, 1:]
    np.log(r, out=x)
    np.log(b, out=y)
    origin = np.array([x.mean(), y.mean()])
    x -= origin[0]
    y -= origin[1]
    np.multiply(x, x, out=prefix[2, 1:])
    np.multiply(x, y, out=prefix[3, 1:])
    for row in prefix:
        np.cumsum(row[1:], out=row[1:])
    return prefix, origin


def _statistics(b, r, settings=GaussianitySettings(), sums=None, origin=None):
    """Native-sample OLS, population moments, matched-bin JSD; no selector."""
    valid = np.isfinite(b) & np.isfinite(r) & (b > 0) & (r > 0)
    if not valid.all():
        b, r = np.asarray(b)[valid], np.asarray(r)[valid]
    n = len(b)
    if n < 2:
        return dict(status="unavailable", reason="insufficient_valid_samples", valid_samples=n), {}
    if np.ptp(r) == 0:
        return dict(status="unavailable", reason="undefined_radial_fit", valid_samples=n), {}
    if sums is None:
        x, y = np.log(r), np.log(b)
        mean_x, mean_y = x.mean(), y.mean()
        x, y = x - mean_x, y - mean_y
        variance, covariance = float(x @ x), float(x @ y)
    else:
        sx, sy, sxx, sxy = sums
        mean_x, mean_y = origin + np.array([sx, sy]) / n
        variance, covariance = sxx - sx * sx / n, sxy - sx * sy / n
    if variance <= 0 or not np.isfinite(variance):
        return dict(status="unavailable", reason="undefined_radial_fit", valid_samples=n), {}
    slope = covariance / variance
    exponent = float(-slope)
    reference_radius = float(r.mean()) if settings.reference_radius_rsun is None else settings.reference_radius_rsun
    log_normalized = np.log(b) + exponent * np.log(r / reference_radius)
    if not np.all(np.isfinite(log_normalized)):
        return dict(status="unavailable", reason="nonfinite_normalized_amplitude", valid_samples=n), {}
    shift = float(log_normalized.max())
    normalized = np.exp(log_normalized - shift)
    scaled_mean, scaled_std = float(normalized.mean()), float(normalized.std(ddof=0))
    if scaled_std <= 8 * np.finfo(float).eps * scaled_mean:
        return dict(status="unavailable", reason="undefined_standard_deviation", valid_samples=n), {}
    log_moments = shift + np.log([scaled_mean, scaled_std])
    if np.any(log_moments > np.log(np.finfo(float).max)) or np.any(log_moments < np.log(np.nextafter(0., 1.))):
        return dict(status="unavailable", reason="unrepresentable_normalized_moments", valid_samples=n), {}
    mean, std = map(float, np.exp(log_moments))
    edges = np.linspace(-5, 5, settings.histogram_bins + 1)
    counts = np.histogram((normalized - scaled_mean) / scaled_std, bins=edges)[0]
    if not counts.sum():
        return dict(status="unavailable", reason="empty_histogram", valid_samples=n), {}
    observed = counts / counts.sum()
    gaussian = np.diff(ndtr(edges))
    gaussian /= gaussian.sum()
    distance = float(jensenshannon(observed, gaussian, base=None))
    metrics = dict(status="available", reason="", valid_samples=n, s=exponent,
                   fit_log_coefficient=float(mean_y - slope * mean_x),
                   mean_bstar_nT=mean, std_bstar_nT=std, js_distance=distance,
                   reference_radius_rsun=float(reference_radius),
                   normalization_mode="interval_mean" if settings.reference_radius_rsun is None else "fixed",
                   histogram_samples=int(counts.sum()), low_sample_count_warning=n < 20000)
    return metrics, dict(z_edges=edges, observed_probability=observed, gaussian_probability=gaussian)


def _normalization_donor(identity, work):
    """Optional, certified conversion of old fixed-radius caches; otherwise compute."""
    certificate_path = Path(work) / "normalization_equivalence.json"
    if identity["settings"]["reference_radius_rsun"] is not None or not certificate_path.exists():
        return None
    certificate = json.loads(certificate_path.read_text())
    package = Path(__file__).parent
    baseline = Path(certificate["baseline_package"])
    if "new_methods" in certificate:
        if any(certificate["new_methods"].get(name) != value
               for name, value in identity["methods"].items()):
            raise ValueError("Normalization migration certificate does not cover calculation identity")
        functions = dict(globals(), **{f.__qualname__: f for f in (
            utc_ticks, utc, read_full, quarter_spec, Archive.daily, Archive.fetch,
            Archive.prepare_kernels, Archive.positions)})
        if any(name not in functions or digest(inspect.getsource(functions[name])) != value
               for name, value in certificate["new_methods"].items()):
            raise ValueError("Normalization migration calculation methods changed")
        packages = ((baseline, certificate["old_package_sha256"]),)
    else:
        packages = ((package, certificate["new_package_sha256"]),
                    (baseline, certificate["old_package_sha256"]))
    for folder, hashes in packages:
        if any(sha(folder / name) != value for name, value in hashes.items()):
            raise ValueError("Normalization migration source snapshot changed")

    def compatible(old, new):
        expected = dict(new["settings"], reference_radius_rsun=30)
        if old.get("settings") != expected or old.get("method") not in ("huang-gaussianity-long-native-v1", "huang-gaussianity-mixed-native-v2"):
            return False
        for name in ("start", "end", "sources", "versions"):
            if old.get(name) != new.get(name):
                return False
        if not old.get("methods") or any(certificate["old_methods"].get(name) != value for name, value in old["methods"].items()):
            return False
        parent = old.get("parent_scientific_identity")
        new_parent = new.get("parent_scientific_identity")
        return compatible(parent, new_parent) if parent and new_parent else parent is None and new_parent is None

    for path in sorted(Path(work).glob("*/identity.json")):
        old = json.loads(path.read_text())
        if not compatible(old, identity):
            continue
        old_key = digest(old)
        if path.parent.name != old_key:
            continue
        records = {}
        origins = {}
        for cache in sorted(path.parent.glob("*.npz")):
            if not cache.name.startswith(("duration_", "short_core_")):
                continue
            payload = _cache(cache, old_key)
            if payload is None:
                continue
            source_checksum = sha(cache)
            for row in json.loads(str(payload["rows"])):
                key = (row["start_utc"], row["end_utc_exclusive"])
                records[key] = row
                origins[key] = dict(cache=str(cache), sha256=source_checksum, key=old_key)
        if not records:
            continue
        available = sorted((key for key, row in records.items() if row["status"] == "available"))
        checks = set(available[::max(1, len(available) // 24)])
        if available:
            checks.update((available[-1], max(available, key=lambda key: abs(float(records[key]["s"])))))
        print(f"Verified normalization donor: {old_key}, {len(records)} windows", flush=True)
        return dict(rows=records, origins=origins, checks=checks,
                    certificate_sha256=sha(certificate_path))
    return None


def _converted_statistics(donor, start, end, radius, settings):
    """Constant amplitude conversion; unavailable or unsupported rows are recalculated."""
    key = (str(start), str(end))
    prior = donor["rows"].get(key) if donor else None
    if prior is None or prior["status"] != "available" or int(prior["valid_samples"]) != len(radius):
        return None
    reference = float(radius.mean())
    row = dict(prior)
    log_factor = float(row["s"]) * np.log(30 / reference)
    moments = np.log([float(row["mean_bstar_nT"]), float(row["std_bstar_nT"])]) + log_factor
    if not np.isfinite(moments).all() or (moments > np.log(np.finfo(float).max)).any() or (moments < np.log(np.nextafter(0., 1.))).any():
        return None
    row.update(mean_bstar_nT=float(np.exp(moments[0])), std_bstar_nT=float(np.exp(moments[1])),
               reference_radius_rsun=reference, normalization_mode="interval_mean",
               normalization_origin=donor["origins"][key],
               normalization_certificate_sha256=donor["certificate_sha256"])
    return row


def _coverage_support(t, valid, end):
    """Merge valid native sample support, allowing changes in sampling cadence."""
    ticks = np.asarray(t).astype("datetime64[ns]").astype("int64")
    if len(ticks) < 2:
        return np.empty((0, 2), dtype="int64")
    spacing = np.diff(ticks)
    if np.any(spacing <= 0):
        raise ValueError("Coverage requires strictly increasing native timestamps")
    cadence = median_filter(spacing, size=31, mode="reflect")
    support = np.r_[np.where(spacing <= 1.5 * cadence, spacing, cadence), cadence[-1]]
    left = ticks[valid]
    right = np.minimum((ticks + support)[valid], int(utc(end).astype("int64")))
    keep = right > left
    left, right = left[keep], right[keep]
    if not len(left):
        return np.empty((0, 2), dtype="int64")
    runs = np.flatnonzero(np.r_[True, left[1:] > right[:-1]])
    return np.column_stack((left[runs], right[np.r_[runs[1:] - 1, len(right) - 1]]))


def _interval_coverage(raw, start, end):
    """Elapsed coverage and longest uncovered time, including partial edge gaps."""
    if "coverage_support" not in raw:
        valid = np.zeros(len(raw["t"]), dtype=bool)
        valid[np.searchsorted(raw["t"], raw["valid_t"])] = True
        raw["coverage_support"] = _coverage_support(raw["t"], valid, raw["end"])
    support = raw["coverage_support"]
    if "coverage_prefix" not in raw:
        raw["coverage_prefix"] = np.r_[0, np.cumsum(support[:, 1] - support[:, 0])]
    a, z = int(utc(start).astype("int64")), int(utc(end).astype("int64"))
    if z <= a:
        raise ValueError("Coverage interval must have positive duration")
    i, j = np.searchsorted(support[:, 1], a, side="right"), np.searchsorted(support[:, 0], z)
    if i == j:
        return dict(coverage_fraction=0., longest_missing_seconds=(z - a) / 1e9)
    covered = (raw["coverage_prefix"][j] - raw["coverage_prefix"][i]
               - max(0, a - support[i, 0]) - max(0, support[j - 1, 1] - z))
    longest = max(0, support[i, 0] - a, z - support[j - 1, 1],
                  (support[i + 1:j, 0] - support[i:j - 1, 1]).max(initial=0))
    return dict(coverage_fraction=float(covered / (z - a)), longest_missing_seconds=float(longest / 1e9))


def _calculate_interval(raw, start, end, settings, detailed=False):
    t, b, r = raw["valid_t"], raw["valid_b"], raw["valid_r"]
    lo, hi = np.searchsorted(t, [start, end])
    sums = raw["prefix"][:, hi] - raw["prefix"][:, lo]
    donor = raw.get("normalization_donor") if settings.reference_radius_rsun is None and not detailed else None
    metrics = _converted_statistics(donor, start, end, r[lo:hi], settings) if donor else None
    arrays = {}
    if metrics is None:
        metrics, arrays = _statistics(b[lo:hi], r[lo:hi], settings, sums, raw["origin"])
    elif (str(start), str(end)) in donor["checks"]:
        direct, _ = _statistics(b[lo:hi], r[lo:hi], settings, sums, raw["origin"])
        fields = ("s", "fit_log_coefficient", "mean_bstar_nT", "std_bstar_nT", "js_distance")
        if direct["status"] != "available" or any(not np.isclose(metrics[name], direct[name], rtol=1e-8, atol=1e-11) for name in fields):
            raise ValueError(f"Normalization conversion disagrees with direct calculation: {start} -- {end}")
        metrics["normalization_direct_check"] = True
    a, z = np.searchsorted(raw["t"], [start, end])
    seconds = float((end - start) / np.timedelta64(1, "s"))
    metrics.update(start_utc=str(start), end_utc_exclusive=str(end), duration_hours=seconds / 3600,
                   loaded_records=int(z - a), **_interval_coverage(raw, start, end))
    if detailed and metrics["status"] == "available":
        # These samples are for the fit inset only; no thinning of statistics.
        stride = max(1, (hi - lo) // 5000)
        arrays.update(fit_radius=r[lo:hi:stride], fit_b=b[lo:hi:stride])
        counts, edges = np.histogram(b[lo:hi], bins=settings.histogram_bins)
        arrays.update(raw_b_edges=edges, raw_b_density=counts / (counts.sum() * np.diff(edges)),
                      normalized_edges=arrays["z_edges"] * metrics["std_bstar_nT"] + metrics["mean_bstar_nT"],
                      normalized_density=arrays["observed_probability"] / (np.diff(arrays["z_edges"]) * metrics["std_bstar_nT"]))
    return metrics, arrays


def _cache(path, identity, payload=None):
    """One receipt/checksum check per cache, atomic commits, no legacy bypass."""
    path = Path(path)
    receipt = path.with_suffix(".json")
    if payload is None:
        if not path.exists() or not receipt.exists():
            return None
        try:
            metadata = json.loads(receipt.read_text(encoding="utf8"))
            if metadata["identity"] != identity or metadata["sha256"] != sha(path):
                return None
            with np.load(path, allow_pickle=False) as data:
                return {key: data[key].copy() for key in data.files}
        except (OSError, ValueError, KeyError, EOFError):
            print(f"Unusable cache; recalculating {path.name}", flush=True)
            return None
    temporary = path.with_suffix(".partial.npz")
    save_arrays(temporary, payload)
    atomic_replace(temporary, path)
    _write_json(receipt, dict(identity=identity, sha256=sha(path)))


def _correlated_slope_error(t, x, residual, bandwidth_seconds):
    """Elapsed-time Bartlett HAC for a centered OLS regressor, in O(N log N).

    Sum native score pairs with weight max(1 - abs(dt)/bandwidth, 0).
    Prefix sums avoid resampling, averaging, and an N-by-N covariance matrix.
    """
    if not np.isfinite(bandwidth_seconds) or bandwidth_seconds <= 0:
        raise ValueError("Correlation bandwidth must be finite and positive")
    t = np.asarray(t, dtype="datetime64[ns]")
    x, residual = np.asarray(x, dtype=float), np.asarray(residual, dtype=float)
    if len(t) != len(x) or residual.shape != x.shape or np.any(np.isnat(t)) or np.any(np.diff(t) <= np.timedelta64(0, "ns")):
        raise ValueError("HAC requires aligned samples with increasing valid timestamps")
    denominator = float(x @ x)
    if len(x) <= 2 or denominator <= 0 or not np.isfinite(denominator):
        return np.nan
    elapsed = (t - t[0]) / np.timedelta64(1, "s") / bandwidth_seconds
    score = x * residual
    left = np.searchsorted(elapsed, elapsed - 1, side="right")
    prefix = np.r_[0., np.cumsum(score)]
    weighted = np.r_[0., np.cumsum(elapsed * score)]
    preceding = ((1 - elapsed) * (prefix[:-1] - prefix[left])
                 + weighted[:-1] - weighted[left])
    diagonal = float(score @ score)
    variance = diagonal + 2 * float(score @ preceding)
    if variance < -1e-8 * max(diagonal, np.finfo(float).tiny):
        raise ValueError("Negative HAC variance beyond floating-point tolerance")
    return np.sqrt(max(variance, 0.) * len(x) / (len(x) - 2)) / denominator


def _fit_details(raw, row):
    """Add native fit points and correlation-aware errors without refitting."""
    start, end = utc(row["start_utc"]), utc(row["end_utc_exclusive"])
    lo, hi = np.searchsorted(raw["valid_t"], [start, end])
    radius, magnitude = raw["valid_r"][lo:hi], raw["valid_b"][lo:hi]
    if len(radius) != row["valid_samples"]:
        raise ValueError("Fit-inset native sample count disagrees with verified calculation")
    x = np.log(radius)
    residual = np.log(magnitude) - row["fit_log_coefficient"] + row["s"] * x
    x -= x.mean()
    denominator = (len(x) - 2) * float(x @ x)
    standard_error = np.sqrt(float(residual @ residual) / denominator) if denominator > 0 else np.nan
    timestamps = raw["valid_t"][lo:hi]
    errors = {f"s_standard_error_hac_{minutes}min": np.array(_correlated_slope_error(timestamps, x, residual, minutes * 60.))
              for minutes in (15, 180)}
    return dict(fit_radius=radius, fit_b=magnitude, fit_t=timestamps,
                s_standard_error=np.array(_correlated_slope_error(timestamps, x, residual, FIT_CORRELATION_SECONDS)),
                s_standard_error_iid=np.array(standard_error), **errors)


def _fit_identity(selection_key):
    return digest(dict(method="native-fit-inset-elapsed-hac-v2", science=selection_key,
                       numpy_version=version("numpy"), bandwidth_seconds=FIT_CORRELATION_SECONDS,
                       calculation={f.__name__: digest(inspect.getsource(f))
                                    for f in (_fit_details, _correlated_slope_error)}))


def _selected_fit(cache_dir, selection_key, row, arrays, raw=None):
    """Verified auxiliary cache; preserve the existing numerical-cache identity.

    Older numerical receipts contain sparse display points. Replace only those
    arrays, using measured samples tied to the already verified scientific key.
    Return False when native inputs are needed to build the auxiliary cache.
    """
    if row["status"] != "available":
        return True
    identity = _fit_identity(selection_key)
    path = Path(cache_dir) / f"fit_inset_{identity}.npz"
    payload = _cache(path, identity)
    if payload is None:
        if raw is None:
            return False
        payload = _fit_details(raw, row)
        _cache(path, identity, payload)
    if len(payload["fit_radius"]) != row["valid_samples"] or len(payload["fit_b"]) != row["valid_samples"]:
        raise ValueError("Verified fit-inset cache has inconsistent sample counts")
    for name in list(payload):
        if name.startswith("s_standard_error"):
            error = float(payload.pop(name))
            row[name] = error if np.isfinite(error) else None
    row.update(fit_display_samples=len(payload["fit_radius"]), fit_inset_key=identity,
               uncertainty_kind="elapsed-time Bartlett HAC", uncertainty_bandwidth_seconds=FIT_CORRELATION_SECONDS)
    arrays.update(payload)
    return True


def sampling_benchmark(seed=97326):
    """Small Figure A1-style benchmark, never used to tune detection settings."""
    rng = np.random.default_rng(seed)
    rows = []
    for samples in (20000, 100000):
        for distribution in ("gaussian", "logistic", "laplace"):
            for bins in (100, 200, 400):
                distances = []
                edges = np.linspace(-5, 5, bins + 1)
                gaussian = np.diff(ndtr(edges))
                gaussian /= gaussian.sum()
                for _ in range(30):
                    x = getattr(rng, "normal" if distribution == "gaussian" else distribution)(size=samples)
                    x = (x - x.mean()) / x.std(ddof=0)
                    counts = np.histogram(x, edges)[0]
                    distances.append(float(jensenshannon(counts / counts.sum(), gaussian)))
                rows.append(dict(distribution=distribution, samples=samples, bins=bins,
                                 mean_js_distance=float(np.mean(distances)), std_js_distance=float(np.std(distances))))
    return dict(seed=seed, repetitions=30, interpretation="Sampling/binning diagnostic, not statistical significance", rows=rows)


def _magnetic_display(raw):
    """Exact existing one-minute display envelopes; no scientific resampling."""
    start, end = raw['start'], raw['end']
    display_t = np.arange(start, end, np.timedelta64(60, 's')) + np.timedelta64(30, 's')
    index = ((raw['t'] - start) / np.timedelta64(60, 's')).astype(int)
    display = []
    for values in (raw['b'], raw['br']):
        good = np.isfinite(values)
        low, high = np.full(len(display_t), np.inf), np.full(len(display_t), -np.inf)
        np.minimum.at(low, index[good], values[good])
        np.maximum.at(high, index[good], values[good])
        low[~np.isfinite(low)] = np.nan
        high[~np.isfinite(high)] = np.nan
        display.append((bin_mean(raw['t'], values, 60, start, end), low, high))
    return dict(start=start, end=end, display_t=display_t, display=np.asarray(display))


def _save_plot_bundle(output, provenance, raw, geometry, wind, centers, durations,
                      js_map, s_map, selections, data_dir):
    """Save prepared plotting arrays only after verifying their raw sources."""
    for source in provenance['sources']:
        # An archive can refetch evicted inputs from a bounded download cache.
        path = Path(data_dir.cfg.data_dir if hasattr(data_dir, 'fetch') else data_dir) / source['file']
        if not path.exists() and hasattr(data_dir, 'fetch'):
            path = data_dir.fetch(source['url'])
        if sha(path) != source['sha256']:
            raise ValueError('Gaussianity plotting source checksum mismatch: ' + source['file'])
    display = raw if 'display' in raw else _magnetic_display(raw)
    arrays = dict(display_t=display['display_t'], display=display['display'],
                  centers=centers, durations=durations, js_map=js_map, s_map=s_map)
    for prefix, group in (('geometry', geometry), ('wind', wind)):
        for name in ('t', 'radius', 'xyz') if prefix == 'geometry' else ('t', 'vr'):
            arrays[prefix + '_' + name] = group[name]
    metadata = dict(schema=1, scientific_key=provenance['scientific_key'],
                    science_identity=provenance['science_identity'], sources=provenance['sources'],
                    preparation=digest(inspect.getsource(_magnetic_display)),
                    label=provenance['label'], pilot=provenance.get('pilot', False),
                    start=str(display['start']), end=str(display['end']),
                    render={name: provenance.get('render', {}).get(name)
                            for name in ('comparison_intervals', 'trajectory_limits')}, selections={})
    for i, (name, (row, selected_arrays)) in enumerate(selections.items()):
        names = {}
        for field, values in selected_arrays.items():
            key = f'selection_{i}_{field}'
            arrays[key] = values
            names[field] = key
        metadata['selections'][name] = dict(row=row, arrays=names)
    arrays['metadata'] = np.array(json.dumps(metadata, allow_nan=False, default=str))
    path = Path(output) / 'plotting_data.npz'
    temporary = path.with_suffix('.partial.npz')
    save_arrays(temporary, arrays)
    atomic_replace(temporary, path)
    return dict(file=path.name, sha256=sha(path), schema=1)


def _coverage_equivalence(old_hash):
    """Accept the verified diagnostic-only correction, never a changed calculation."""
    import ast
    folder = PROJECT / "work/results/gaussianity/coverage_correction"
    proof = json.loads((folder / "method_change.json").read_text())
    frozen = folder / "previous_gaussianity.py"
    if sha(frozen) != proof["previous_source_sha256"]:
        return False
    source = frozen.read_text()
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "_calculate_interval")
    previous = ast.get_source_segment(source, node) + "\n"
    current = inspect.getsource(_calculate_interval)
    for function in (_calculate_interval, _coverage_support, _interval_coverage):
        if digest(inspect.getsource(function)) != proof["new_methods"][function.__name__]:
            return False
    def numerical_parts(text):
        return (text.split('    a, z = np.searchsorted(raw["t"], [start, end])')[0],
                text.split('    if detailed and metrics["status"] == "available":')[1])
    return digest(previous) == old_hash and numerical_parts(previous) == numerical_parts(current)


def _verify_plot_science(identity):
    """Check method/dependency provenance; accept the existing exact allocation proof."""
    functions = {f.__qualname__: f for f in globals().values() if inspect.isfunction(f)}
    functions.update({f.__qualname__: f for f in
                     (Archive.daily, Archive.fetch, Archive.positions, Archive.prepare_kernels)})
    while identity:
        changed = {n: h for n, h in identity['methods'].items()
                   if n not in functions or digest(inspect.getsource(functions[n])) != h}
        if "_calculate_interval" in changed and _coverage_equivalence(changed["_calculate_interval"]):
            del changed["_calculate_interval"]
        if changed:
            import ast
            certificate = json.loads((PROJECT / 'work/gaussianity/normalization_equivalence.json').read_text())
            proof = json.loads(Path(certificate['allocation_equivalence_report']).read_text())
            frozen = Path(certificate['baseline_package']).parents[1] / 'candidate/oscillation/gaussianity.py'
            if not proof.get('prefix_equivalence', {}).get('exact') or sha(frozen) != certificate['new_package_sha256']['gaussianity.py']:
                raise ValueError('Gaussianity allocation equivalence proof changed')
            source = frozen.read_text()
            old = {node.name: digest(ast.get_source_segment(source, node) + '\n')
                   for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)}
            if not set(changed).issubset({'_regression_prefix', '_native_raw', '_short_rows', '_normalization_donor'}) or any(
                    old.get(n) != h or certificate['new_methods'].get(n) != digest(inspect.getsource(functions[n]))
                    for n, h in changed.items()):
                raise ValueError('Gaussianity scientific methods changed; rebuild plotting bundle')
        if any(version(n) != v for n, v in identity['versions'].items()):
            raise ValueError('Gaussianity scientific dependency changed; rebuild plotting bundle')
        identity = identity.get('parent_scientific_identity')


def render_gaussianity(calculation_dir, output_dir=None):
    """Redraw a verified plotting bundle without CDF access or SPICE evaluation."""
    import tempfile
    import shutil
    folder = Path(calculation_dir).resolve()
    output = Path(output_dir).resolve() if output_dir is not None else folder
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf8'))
    reference = manifest.get('plotting_bundle')
    if reference is None:
        raise ValueError('No verified Gaussianity plotting bundle; rebuild it once from verified inputs')
    if reference.get('file') != 'plotting_data.npz' or reference.get('schema') != 1:
        raise ValueError('Unsupported Gaussianity plotting bundle')
    path = folder / reference['file']
    if sha(path) != reference['sha256']:
        raise ValueError('Gaussianity plotting bundle checksum mismatch')
    _verify_plot_science(manifest['science_identity'])
    with np.load(path, allow_pickle=False) as bundle:
        metadata = json.loads(str(bundle['metadata']))
        if (metadata['schema'] != 1 or
                any(metadata[n] != manifest[n] for n in ('scientific_key', 'science_identity', 'sources', 'label')) or
                digest(metadata['science_identity']) != metadata['scientific_key'] or
                metadata['preparation'] != digest(inspect.getsource(_magnetic_display)) or
                metadata['render'] != {n: manifest['render'].get(n) for n in ('comparison_intervals', 'trajectory_limits')}):
            raise ValueError('Gaussianity plotting bundle provenance mismatch')
        raw = dict(start=utc(metadata['start']), end=utc(metadata['end']),
                   display_t=bundle['display_t'], display=bundle['display'])
        geometry = {n: bundle['geometry_' + n] for n in ('t', 'radius', 'xyz')}
        wind = {n: bundle['wind_' + n] for n in ('t', 'vr')}
        selections = {n: (item['row'], {field: bundle[key] for field, key in item['arrays'].items()})
                      for n, item in metadata['selections'].items()}
        for row, arrays in selections.values():
            if row['status'] != 'available':
                continue
            a, z = utc(row['start_utc']), utc(row['end_utc_exclusive'])
            science = metadata['science_identity']
            if z - a > np.timedelta64(24, 'h') and science.get('parent_scientific_identity'):
                science = science['parent_scientific_identity']
            selection_key = digest(dict(science=digest(science), start=str(a), end=str(z)))
            fit_key = _fit_identity(selection_key)
            if (row.get('fit_inset_key') != fit_key or
                    len(arrays['fit_radius']) != row['valid_samples'] or len(arrays['fit_b']) != row['valid_samples']):
                raise ValueError('Native fit plotting provenance changed; rebuild verified bundle')
        output.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output) as temporary:
            figures = _plot(raw, geometry, wind, bundle['centers'], bundle['durations'],
                            bundle['js_map'], bundle['s_map'], selections, Path(temporary),
                            metadata['label'], metadata['pilot'], metadata['render']['comparison_intervals'],
                            metadata['render']['trajectory_limits'])
            for paths in figures.values():
                for extension, source in paths.items():
                    target = output / Path(source).name
                    partial = target.with_suffix(target.suffix + '.partial')
                    shutil.copyfile(source, partial)
                    atomic_replace(partial, target)
                    paths[extension] = str(target)
                    if output == folder:
                        manifest['outputs'][target.name] = sha(target)
    if output == folder:
        manifest['render'].update(figures=figures, font_sizes_pt=FONT_SIZES,
                                  style_sha256=sha(Path(__file__).with_name('style.py')),
                                  export_sha256=sha(Path(__file__).with_name('figure_export.py')),
                                  export_width_inches=7.2, matplotlib_version=version('matplotlib'),
                                  identity=digest(inspect.getsource(_plot)), dpi=300)
        _write_json(folder / 'manifest.json', manifest)
    return figures


def _plot(raw, geometry, wind, centers, durations, js_map, s_map, selections, output, label, pilot,
          comparison_intervals=None, trajectory_limits=None):
    """Paper layout; every histogram and pyramid comes from exported selections."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.colors import Normalize
    from matplotlib.patches import ConnectionPatch, Patch
    from matplotlib.text import Text
    from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator

    from .style import RC, DPI, THIN_LINE_WIDTH, PLOT_INNER_PAD, apply_style, interval_title
    figures = {}
    start, end = raw["start"], raw["end"]
    prepared = raw if 'display' in raw else _magnetic_display(raw)
    display_t, display = prepared['display_t'], prepared['display']

    def context(fig, rects, selected=None):
        axes = [fig.add_axes(rect) for rect in rects]
        gt, radius = geometry["t"], geometry["radius"]
        lon = np.degrees(np.arctan2(geometry["xyz"][:, 1], geometry["xyz"][:, 0]))
        axes[0].plot(gt, radius, color="black", label=r"$R[R_\odot]$")
        axes[0].set_ylabel(r"$R\ [R_\odot]$")
        axes[0].set_yscale("log")
        axes[0].set_ylim(10, max(220, float(np.nanmax(radius)) * 1.05))
        axes[0].set_yticks([20, 100, 200], labels=["20", "100", "200"])
        twin = axes[0].twinx()
        wrapped = lon.copy()
        wrapped[np.r_[False, np.abs(np.diff(lon)) > 180]] = np.nan
        twin.plot(gt, wrapped, color="tab:orange", label="Carr Lon")
        twin.set_ylabel(r"$Lon\ [deg]$")
        twin.set_ylim(-180, 180)
        twin.set_yticks([-180, 0, 180])
        axes[0].legend(loc="lower left", frameon=False)
        twin.legend(loc="lower right", frameon=False)
        for values, color, name in zip(display, ("black", "#7da7c9"), (r"$|B|$", r"$B_R$")):
            mean, low, high = values
            axes[1].fill_between(display_t, low, high, color=color, alpha=.25, linewidth=0)
            axes[1].plot(display_t, mean, color=color, label=name)
        axes[1].set_ylabel("B [nT]")
        handles, labels = axes[1].get_legend_handles_labels()
        axes[1].legend(handles[::-1], labels[::-1], loc="upper right", ncols=2, frameon=False)
        x = mdates.date2num(centers)
        y = durations / np.timedelta64(1, "D")
        for ax, values, cmap, lower, upper, title in (
            (axes[2], js_map, "gray_r", -1.6, -.6, r"$\log_{10}(JS\ Distance)$"),
            (axes[3], s_map, "RdGy", 0, 4, "R-Fit Index"),
        ):
            ax.set_facecolor("#77838a")
            mesh = ax.pcolormesh(x, y, np.ma.masked_invalid(values), shading="nearest", cmap=cmap,
                                 vmin=lower, vmax=upper, rasterized=True)
            ax.set_ylabel("Window Size")
            ax.set_ylim(0, max(float(y[-1]) + .05, 1.2))
            ax.yaxis.set_major_locator(FixedLocator(np.arange(0, int(y[-1]) + 1)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, pos: f"{value:g}D"))
            # Explicit colorbar axes keep all four time axes the same width.
            rect = ax.get_position()
            cax = fig.add_axes([rect.x1 + .012, rect.y0, .016, rect.height])
            cbar = fig.colorbar(mesh, cax=cax)
            cbar.set_label(title)
            if ax is axes[2]:
                cbar.set_ticks(np.arange(-1.6, -.59, .2))
            # No invented values below the first calculated duration. A light
            # hatch replaces the heavy strip without obscuring any computed row.
            lower_edge = y[0] - (y[1] - y[0]) / 2 if len(y) > 1 else y[0]
            ax.axhspan(0, float(lower_edge), facecolor=".97", edgecolor=".8",
                       hatch="////", linewidth=0, zorder=1)
        for i, ax in enumerate(axes):
            ax.set_xlim(start, end)
            ax.xaxis.set_major_locator(mdates.DayLocator(interval=max(1, int((end - start) / np.timedelta64(12, "D")))))
            ax.xaxis.set_major_formatter(FuncFormatter(
                lambda value, pos: mdates.num2date(value).strftime("%d\n%b\n%Y")
                if mdates.num2date(value).day == 1 else mdates.num2date(value).strftime("%d")))
            if i < 3:
                ax.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
            ax.text(0, 1, f"({'defg'[i]})", color="red", transform=ax.transAxes, ha="left", va="top", fontweight="bold")
            if selected:
                a, b = utc(selected["start_utc"]), utc(selected["end_utc_exclusive"])
                ax.axvline(a, color="green", ls="--", alpha=.65)
                ax.axvline(b, color="green", ls="--", alpha=.65)
                if i < 2:
                    ax.axvspan(a, b, color="green", alpha=.08)
                elif i == 2:
                    ax.plot([a, a + (b - a) // 2, b], [0, (b - a) / np.timedelta64(1, "D"), 0], color="green", ls="--")
            for a, b in (comparison_intervals or {}).values():
                a, b = utc(a), utc(b)
                ax.axvline(a, color="tab:red", ls="--", alpha=.75)
                ax.axvline(b, color="tab:red", ls="--", alpha=.75)
                if i < 2:
                    ax.axvspan(a, b, color="tab:red", alpha=.09)
                elif i == 2:
                    ax.plot([a, a + (b - a) // 2, b], [0, (b - a) / np.timedelta64(1, "D"), 0],
                            color="tab:red", ls="--")
        return axes

    def save(fig, name):
        apply_style(fig)
        from .figure_export import save_figure
        paths = {extension: str(path) for extension, path in
                 save_figure(fig, output/name).items()}
        figures[name] = paths
        plt.close(fig)

    with plt.rc_context(dict(RC, **{'path.simplify': True})):
        fig = plt.figure(figsize=(7.2, 5.236))
        fig._geometry_scale = .6545454545
        fig.suptitle(f"{label}: native-sample Gaussianity, sliding windows" + (" — PILOT" if pilot else ""))
        context(fig, [[.09, .79, .79, .12], [.09, .65, .79, .12], [.09, .34, .79, .28], [.09, .08, .79, .23]])
        save(fig, "overview")
        for name, (row, arrays) in selections.items():
            whole_search = row.get("whole_search", False)
            fig = plt.figure(figsize=(7.2, 8.64))
            fig._geometry_scale = .72
            ax = fig.add_axes([.075, .53, .46, .46 * 10 / 12])
            trajectory_box = ax.get_position(original=True)
            ax.set_aspect("equal")
            xyz = geometry["xyz"]
            a, b = utc(row["start_utc"]), utc(row["end_utc_exclusive"])
            title = interval_title(label, a, b)
            ax.set_title(title)
            # The top trajectory is local context, rather than the full 20-day
            # search whose extremes previously compressed the selected stream.
            path_start = max(start, a - np.timedelta64(24, "h"))
            path_end = min(end, b + np.timedelta64(48, "h"))
            local = (geometry["t"] >= path_start) & (geometry["t"] <= path_end)
            select = (geometry["t"] >= a) & (geometry["t"] < b)
            # Explicit layers keep both trajectory bands above wind rays.
            if not whole_search:
                ax.plot(xyz[select, 0], xyz[select, 1], color="gold", lw=8.6,
                        zorder=9, label="Selected Stream")
            daily_row = np.flatnonzero(durations == np.timedelta64(24, "h"))
            color_row = int(daily_row[0]) if len(daily_row) else 0
            finite = np.isfinite(js_map[color_row])
            if np.count_nonzero(finite) >= 2:
                path_xy = xyz[local, :2]
                path_time = geometry["t"][local].astype("int64")
                path_js = np.interp(path_time, centers.astype("int64"), js_map[color_row], left=np.nan, right=np.nan)
                path_color = LineCollection(np.stack([path_xy[:-1], path_xy[1:]], axis=1),
                                            cmap="cool_r", norm=Normalize(-1.5, -1), lw=4.3,
                                            alpha=1, capstyle="round", zorder=10)
                path_color.set_array(path_js[:-1])
                ax.add_collection(path_color)
                colorbar = fig.colorbar(path_color, cax=fig.add_axes([.56, .53, .024, .46 * 10 / 12]))
                colorbar.set_label(f"{float(durations[color_row] / np.timedelta64(1, 'h')):g}-Hr Window " + r"$\log_{10}(JS\ Distance)$")
                colorbar.set_ticks(np.arange(-1.5, -.99, .1))
            ax.plot(xyz[local, 0], xyz[local, 1], color="black", zorder=11)
            draw_sun_symbol(ax, zorder=12)
            ray_t = np.arange(path_start, path_end, np.timedelta64(2, "h"))
            ray_idx = np.searchsorted(wind["t"], ray_t, side="right") - 1
            ray_idx = np.clip(ray_idx, 0, len(wind["t"]) - 1)
            speeds = wind["vr"][ray_idx]
            ends = np.column_stack([np.interp(ray_t.astype("int64"), geometry["t"].astype("int64"), xyz[:, i]) for i in (0, 1)])
            good = np.isfinite(speeds)
            rays = LineCollection(np.stack([np.zeros_like(ends[good]), ends[good]], axis=1),
                                  cmap="inferno", norm=Normalize(100, 600), lw=THIN_LINE_WIDTH, zorder=3)
            rays.set_array(speeds[good])
            ax.add_collection(rays)
            colorbar = fig.colorbar(rays, cax=fig.add_axes([trajectory_box.x0, .956, trajectory_box.width, .015]), orientation="horizontal")
            colorbar.set_ticks(np.arange(100, 601, 100))
            colorbar.ax.set_title("Solar Wind Speed [km/s]", fontsize=10)
            midnight = np.arange(path_start.astype("datetime64[D]") + np.timedelta64(1, "D"), path_end.astype("datetime64[D]") + np.timedelta64(1, "D"), np.timedelta64(1, "D"))
            midnight_ns = midnight.astype("datetime64[ns]").astype("int64")
            xy = np.column_stack([np.interp(midnight_ns, geometry["t"].astype("int64"), xyz[:, i]) for i in (0, 1)])
            ax.plot(xy[:, 0], xy[:, 1], "ko", ms=3.3, zorder=12)
            path_xy = xyz[local, :2]
            lo = np.minimum(path_xy.min(axis=0), -1)
            hi = np.maximum(path_xy.max(axis=0), 1)
            span = max(float(np.max(hi - lo)), 5) * 1.08
            midpoint = (lo + hi) / 2
            ax.set_xlim(midpoint[0] - span / 2, midpoint[0] + span / 2)
            ax.set_ylim(midpoint[1] - span / 2, midpoint[1] + span / 2)
            if trajectory_limits is not None:
                ax.set_xlim(*trajectory_limits[0])
                ax.set_ylim(*trajectory_limits[1])
            grid_end = int(np.ceil(max(abs(v) for v in (*ax.get_xlim(), *ax.get_ylim())))) + 2
            draw_solar_grid(ax, grid_end)
            ax.set(xlabel=r"X-Carr [$R_\odot$]", ylabel=r"Y-Carr [$R_\odot$]")
            inner_pad = PLOT_INNER_PAD * fig.dpi / 72
            if not whole_search:
                ax.legend(handles=[Patch(facecolor="gold", edgecolor="none", label="Selected Stream")],
                          loc="upper left", frameon=False).set_zorder(20)
            ax.text(0, 0, "(a)", color="red", fontweight="bold", ha="left", va="bottom", transform=ax.transAxes)
            hist = fig.add_axes([.68, trajectory_box.y1 - .175, .235, .175], ylim=(0, .035), yticks=np.arange(8) * .005)
            normal = fig.add_axes([.68, .53, .235, .175])
            if row["status"] == "available":
                hist.stairs(arrays["raw_b_density"], arrays["raw_b_edges"], fill=True, color="#8684c3", alpha=.6, label=r"$|B|$")
                hist.stairs(arrays["normalized_density"], arrays["normalized_edges"], fill=True, color="#cf9494", alpha=.75,
                            label=(r"$|B^*|=|B|\cdot(R/\langle R\rangle)^s$" if row.get("normalization_mode") == "interval_mean" else r"$|B^*|=|B|\cdot(R/R_0)^s$") + f"\ns={row['s']:.5f}")
                normal.stairs(arrays["normalized_density"], arrays["normalized_edges"], fill=True, color="#cf9494", alpha=.75)
                centers_b = (arrays["normalized_edges"][:-1] + arrays["normalized_edges"][1:]) / 2
                normal.plot(centers_b, arrays["gaussian_probability"] / np.diff(arrays["normalized_edges"]), "k--")
                normal.set_yscale("log")
                normal.set_ylim(1e-6, max(.15, float(arrays["normalized_density"].max()) * 1.2))
                normal.legend(
                    [Patch(facecolor="#cf9494", edgecolor="none", alpha=.75),
                     Line2D([], [], color="black", linestyle="--", linewidth=THIN_LINE_WIDTH)],
                    [r"$JSD=10^{" + f"{np.log10(row['js_distance']):.3f}" + r"}$",
                     r"$\langle |B^*|\rangle$" + f" = {row['mean_bstar_nT']:.4f}\n"
                     + r"$\sigma_{B^*}$" + f" = {row['std_bstar_nT']:.4f}"],
                    loc="upper left", frameon=False)
                inset_rect = [.55 - inner_pad / ax.bbox.width, .55 - inner_pad / ax.bbox.height, .45, .45]
                inset = ax.inset_axes(inset_rect, zorder=20)
                inset.loglog(arrays["fit_radius"], arrays["fit_b"], ".", ms=1.2, color="tab:blue", rasterized=True)
                rline = np.linspace(arrays["fit_radius"].min(), arrays["fit_radius"].max(), 100)
                exponent_label = f"{-row['s']:.5f}"
                if row.get("s_standard_error") is not None:
                    exponent_label += r"\,\pm\," + f"{row['s_standard_error']:.5f}"
                inset.loglog(rline, np.exp(row["fit_log_coefficient"]) * rline ** (-row["s"]), "--", color="tab:orange",
                             label=r"$R^{" + exponent_label + "}$" + (" (HAC)" if row.get("s_standard_error") is not None else ""))
                inset.set(xlabel=r"$R\ [R_\odot]$", ylabel=r"$|B|$ [nT]", ylim=_fit_inset_limits(arrays, row))
                inset.xaxis.set_major_locator(FixedLocator([r for r in (10, 20, 30, 40, 50, 60, 70) if rline.min() <= r <= rline.max()]))
                inset.yaxis.set_major_locator(MultipleLocator(100))
                inset.xaxis.set_major_formatter(FuncFormatter(lambda value, pos: f"{value:g}"))
                inset.yaxis.set_major_formatter(FuncFormatter(lambda value, pos: f"{value:g}"))
                inset.xaxis.set_minor_formatter(FuncFormatter(lambda value, pos: ""))
                inset.yaxis.set_minor_locator(FixedLocator([]))
                inset.legend(loc="lower left")
                inset.xaxis.label.set_size(7)
                inset.yaxis.label.set_size(7)
                inset.tick_params(labelsize=7)
                hist.legend(loc="upper right", frameon=False)
                # Dashed zoom connectors from the full histogram to panel c.
                for x_value, corner in ((arrays["normalized_edges"][0], 0), (arrays["normalized_edges"][-1], 1)):
                    fig.add_artist(ConnectionPatch((x_value, 0), (corner, 1), coordsA="data", coordsB="axes fraction",
                                                   axesA=hist, axesB=normal, color="tab:red", ls="--"))
            else:
                normal.text(.1, .5, "Unavailable:\n" + row["reason"], transform=normal.transAxes)
            hist.xaxis.set_major_locator(MultipleLocator(100))
            hist.set_xlabel(r"$|B|$ [nT]")
            normal.set_xlabel(r"$|B^*|$ [nT]")
            for panel, letter in ((hist, "b"), (normal, "c")):
                panel.text(1, 1, f"({letter})", color="red", fontweight="bold", ha="right", va="top", transform=panel.transAxes)
            context(fig, [[.075, .442, .84, .05], [.075, .382, .84, .05], [.075, .212, .84, .16], [.075, .042, .84, .16]],
                    None if whole_search else row)
            save(fig, f"selection_{name}")
    return figures


def _generate_long(start, end, *, label="PSP", settings=None, selected_intervals=None,
                        comparison_intervals=None,
                        trajectory_limits=None,
                        data_dir="data", work_dir="work/gaussianity", output_dir="output/gaussianity",
                        offline=False, resume=True, pilot=False):
    """Generate Figures 1/3-style long-stream screening for any labeled dates.

    pilot=True evaluates supplied selections and representative windows only.
    All numerical settings are unchanged between a pilot and its full run.
    """
    settings = settings or GaussianitySettings()
    start, end = utc(start), utc(end)
    centers, durations, supported = _window_grid(start, end, settings)
    selected = {}
    for name, bounds in (selected_intervals or {}).items():
        if not name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in name):
            raise ValueError("Selection names must contain only letters, digits, underscores or hyphens.")
        a, b = map(utc, bounds)
        if not (start <= a < b <= end) or b - a <= np.timedelta64(1, "D"):
            raise ValueError(f"Selection {name} must be within the search and longer than one day.")
        selected[name] = (a, b)
    comparisons = {}
    for name, bounds in (comparison_intervals or {}).items():
        a, b = map(utc, bounds)
        if not (start <= a < b <= end):
            raise ValueError(f"Comparison {name} must be within the search interval.")
        comparisons[str(name)] = (a, b)
    data_dir, work_dir, output = map(lambda p: Path(p).resolve(), (data_dir, work_dir, output_dir))
    output.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    cfg = SimpleNamespace(data_dir=data_dir, offline=bool(offline), trajectory_start=start,
                          trajectory_end=end, context_start=start, context_end=end)
    archive = Archive(cfg)
    status_path = output / "status.json"
    _write_json(status_path, dict(status="running", stage="load", label=label, started_utc=datetime.now(timezone.utc).isoformat()))
    try:
        t, b, br, source_diagnostics = _load_magnetic(archive, start, end)
        geometry, geometry_validation = _geometry(archive, start, end, settings)
        radius = np.interp(t.astype("int64"), geometry["t"].astype("int64"), geometry["radius"])
        valid = np.isfinite(b) & (b > 0) & np.isfinite(radius) & (radius > 0)
        tv, bv, rv = t[valid], b[valid], radius[valid]
        if len(tv) < 2:
            raise ValueError("Insufficient valid native magnetic samples.")
        cadence = float(np.median(np.diff(t).astype("timedelta64[ns]").astype("int64"))) / 1e9
        gaps = np.diff(tv) / np.timedelta64(1, "s")
        gap_mask = gaps > 1.5 * cadence
        prefix, origin = _regression_prefix(bv, rv)
        raw = dict(t=t, b=b, br=br, valid_t=tv, valid_b=bv, valid_r=rv, prefix=prefix,
                   origin=origin, cadence=cadence, gap_t=tv[:-1][gap_mask],
                   gap_seconds=gaps[gap_mask] - cadence, start=start, end=end)
        numerical_functions = (_valid_records, _load_magnetic, _geometry, _window_grid,
                               _regression_prefix, _statistics, _calculate_interval, _coverage_support, _interval_coverage,
                               _normalization_donor, _converted_statistics,
                               utc_ticks, utc, Archive.daily, Archive.fetch, Archive.prepare_kernels, Archive.positions)
        identity = dict(method=METHOD, settings=asdict(settings), start=str(start), end=str(end),
                        versions={name: version(name) for name in ("numpy", "scipy", "cdflib", "spiceypy")},
                        methods={f.__qualname__: digest(inspect.getsource(f)) for f in numerical_functions},
                        sources=sorted(archive.sources.values(), key=lambda v: v["file"]))
        key = digest(identity)
        cache_dir = work_dir / key
        cache_dir.mkdir(exist_ok=True)
        _write_json(cache_dir / "identity.json", identity)
        raw["normalization_donor"] = _normalization_donor(identity, work_dir)
        rows, selections, timings = [], {}, []
        cache_hits = 0
        js_map, s_map = np.full(supported.shape, np.nan), np.full(supported.shape, np.nan)
        for name, (a, z) in selected.items():
            selection_key = digest(dict(science=key, start=str(a), end=str(z)))
            path = cache_dir / f"selected_{selection_key}.npz"
            payload = _cache(path, selection_key) if resume else None
            if payload is None:
                row, arrays = _calculate_interval(raw, a, z, settings, detailed=True)
                payload = dict(row=np.array(json.dumps(row, allow_nan=False)), **arrays)
                _cache(path, selection_key, payload)
            else:
                cache_hits += 1
            row = json.loads(str(payload.pop("row")))
            _selected_fit(cache_dir, selection_key, row, payload, raw)
            row["selection"] = name
            selections[name] = row, payload
            print(f"Selected {name}: s={row.get('s')}, JS={row.get('js_distance')}, coverage={row['coverage_fraction']:.4%}", flush=True)
        for i, duration in enumerate(durations):
            if pilot:
                if i not in {0, len(durations) // 2, len(durations) - 1}:
                    continue
                columns = np.flatnonzero(supported[i])
                columns = columns[np.unique(np.linspace(0, len(columns) - 1, min(3, len(columns)), dtype=int))]
                path = cache_dir / f"pilot_duration_{i:03d}.npz"
            else:
                columns = np.flatnonzero(supported[i])
                path = cache_dir / f"duration_{i:03d}.npz"
            if not len(columns):
                continue
            payload = _cache(path, key) if resume else None
            before = time.perf_counter()
            reused = payload is not None
            write_seconds = 0.
            if payload is None:
                row_values = [_calculate_interval(raw, centers[j] - duration // 2, centers[j] + duration // 2, settings)[0] for j in columns]
                calculation_seconds = time.perf_counter() - before
                payload = dict(columns=columns, rows=np.array(json.dumps(row_values, allow_nan=False)),
                               calculation_seconds=np.array(calculation_seconds))
                _cache(path, key, payload)
                write_seconds = time.perf_counter() - before - calculation_seconds
            else:
                cache_hits += 1
            measured = float(payload["calculation_seconds"]) if "calculation_seconds" in payload else None
            timings.append(dict(window_hours=float(duration / np.timedelta64(1, "h")), windows=len(columns),
                                calculation_seconds=measured, cache_write_seconds=write_seconds,
                                reused=reused, timing_note="Historical calculation timing" if reused else "New calculation timing"))
            columns = payload["columns"]
            row_values = json.loads(str(payload["rows"]))
            for j, row in zip(columns, row_values):
                if row["status"] == "available":
                    js_map[i, j] = np.log10(max(row["js_distance"], np.finfo(float).tiny))
                    s_map[i, j] = row["s"]
            rows.extend(row_values)
            progress = dict(status="running", stage="calculate", label=label, pilot=pilot,
                            completed_duration_rows=i + 1, total_duration_rows=len(durations),
                            completed_windows=len(rows), expected_windows=int(supported.sum()), cache_hits=cache_hits)
            _write_json(status_path, progress)
            print(f"{label}: duration {float(duration / np.timedelta64(1, 'h')):g} h, {len(rows)}/{int(supported.sum())} windows", flush=True)
        wind = _load_wind(archive, start, end)
        _write_json(status_path, dict(status="running", stage="render", label=label, completed_windows=len(rows)))
        plot_raw = _magnetic_display(raw)
        figures = _plot(plot_raw, geometry, wind, centers, durations, js_map, s_map, selections, output, str(label), pilot,
                        comparison_intervals=comparisons, trajectory_limits=trajectory_limits)
        plotting_bundle = _save_plot_bundle(output, dict(scientific_key=key, science_identity=identity,
            sources=list(archive.sources.values()), label=str(label), pilot=pilot,
            render=dict(comparison_intervals={n: [str(a), str(b)] for n, (a, b) in comparisons.items()},
                        trajectory_limits=trajectory_limits)), plot_raw, geometry, wind, centers,
            durations, js_map, s_map, selections, archive)
        tables = {}
        for name, records in (("windows", rows), ("selections", [item[0] for item in selections.values()])):
            path = output / f"{name}.csv"
            fields = list(dict.fromkeys(k for record in records for k in record))
            with path.open("w", newline="", encoding="utf8") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(records)
            tables[name] = path
        maps_path = output / "scalogram.npz"
        save_arrays(maps_path, dict(center_utc_ns=centers.astype("int64"), duration_ns=durations.astype("int64"),
                                   supported=supported, log10_js_distance=js_map, exponent=s_map))
        elapsed = time.perf_counter() - started
        measured_timings = [r for r in timings if r["calculation_seconds"] is not None]
        estimate = (sum(r["calculation_seconds"] for r in measured_timings) /
                    sum(r["windows"] for r in measured_timings) * int(supported.sum())) if measured_timings else None
        validation = dict(status="pilot_complete" if pilot else "complete", label=str(label),
                          radius_interpolation=geometry_validation, expected_windows=int(supported.sum()),
                          calculated_windows=len(rows), window_count_matches=(len(rows) == int(supported.sum())) if not pilot else None,
                          available_windows=sum(r["status"] == "available" for r in rows), cache_hits=cache_hits,
                          selections=[item[0] for item in selections.values()], timings=timings, elapsed_seconds=elapsed,
                          estimated_full_calculation_seconds=estimate,
                          native_magnetic_product=MAG, native_cadence_seconds=cadence,
                          comparison_note="Compare the reference exponents/distributions without tuning unspecified methods; exact published pixel values are not guaranteed.")
        manifest = dict(paper_doi=PAPER, reference_figures=[1, 2, 3], method=METHOD, science_identity=identity,
                        scientific_key=key, plotting_bundle=plotting_bundle, label=str(label), settings=asdict(settings),
                        assumptions={**ASSUMPTIONS, "grid": f"{settings.center_step_minutes:g}-minute centers; {settings.minimum_window_hours:g}-{settings.maximum_window_hours:g}-hour windows; duration step twice center step; grid spacing assumed"},
                        selected_intervals={name: [str(a), str(z)] for name, (a, z) in selected.items()},
                        sources=list(archive.sources.values()), magnetic_daily_diagnostics=source_diagnostics,
                        missing_wind_products=wind["unavailable"], interpretation="Visual screening; no automatic source classification, PFSS, significance test, or subday calculations",
                        render=dict(identity=digest(dict({f.__qualname__: inspect.getsource(f) for f in (_plot, _fit_inset_limits, draw_solar_grid, draw_sun_symbol)}, style_sha256=sha(Path(__file__).with_name("style.py")))), matplotlib_version=version("matplotlib"),
                                    figures=figures, fonts="Arial", font_sizes_pt=FONT_SIZES, dpi=300, style_sha256=sha(Path(__file__).with_name("style.py")), histogram_ylim=[0, .035], histogram_tick_step=.005, histogram_display_clipping_only=True,
                                    magnetic_display="one-minute envelopes/means",
                                    js_color_range=[-1.6, -.6], fit_color_range=[0, 4], fit_inset_percentiles=[0.01, 99.99], fit_inset_log_margin_fraction=.03, fit_inset_include_curve=True, fit_inset_tick_spacing_nT=100, fit_inset_minimum_upper_tick_nT=500,
                                    comparison_intervals={name: [str(a), str(b)] for name, (a, b) in comparisons.items()},
                                    comparison_note="Red guides are supplied display annotations, not calculated selections",
                                    trajectory_context="Selection start minus 24 h through end plus 48 h, clipped to measured context",
                                    trajectory_limits=trajectory_limits,
                                    trajectory_js_duration_hours=float(durations[0] / np.timedelta64(1, "h")),
                                    uncomputed_scales="Light hatch below the first duration cell; no subday values fabricated"),
                        outputs={str(p.relative_to(output)): sha(p) for p in output.iterdir() if p.suffix in (".png", ".pdf", ".csv", ".npz")},
                        cache_dir=str(cache_dir), pilot=pilot)
        _write_json(output / "manifest.json", manifest)
        _write_json(output / "validation_report.json", validation)
        _write_json(status_path, dict(status=validation["status"], label=str(label), completed_windows=len(rows), elapsed_seconds=elapsed))
        return GaussianityResult(output, figures, tables["windows"], tables["selections"], output / "manifest.json", output / "validation_report.json")
    except Exception as error:
        _write_json(status_path, dict(status="error", label=str(label), error=str(error), traceback=traceback.format_exc()))
        print(f"ERROR {label}: {error}", flush=True)
        raise
    finally:
        if archive.kernels:
            archive.close()


def _native_raw(t, b, geometry, start, end, prefix_path=None):
    """Prepare scalar native samples; discard invalids without filling gaps."""
    radius = np.interp(t.astype("int64"), geometry["t"].astype("int64"), geometry["radius"])
    valid = np.isfinite(b) & (b > 0) & np.isfinite(radius) & (radius > 0)
    tv, bv, rv = t[valid], b[valid], radius[valid]
    cadence = float(np.median(np.diff(t) / np.timedelta64(1, "s")))
    gaps = np.diff(tv) / np.timedelta64(1, "s")
    gap_mask = gaps > 1.5 * cadence
    gap_t, gap_seconds = tv[:-1][gap_mask], gaps[gap_mask] - cadence
    del radius, valid, gaps, gap_mask
    prefix, origin = _regression_prefix(bv, rv, prefix_path) if len(tv) else (np.zeros((4, 1)), np.zeros(2))
    return dict(t=t, b=b, valid_t=tv, valid_b=bv, valid_r=rv, prefix=prefix, origin=origin,
                cadence=cadence, gap_t=gap_t, gap_seconds=gap_seconds,
                start=start, end=end)


def _load_full_native(archive, start, end):
    """Read native six-hour MAG files, never the animation's filtered arrays."""
    timestamps, magnitudes = [], []
    first = start.astype("datetime64[D]") + np.timedelta64(int((start - start.astype("datetime64[D]")) / np.timedelta64(6, "h")) * 6, "h")
    for quarter in np.arange(first, end, np.timedelta64(6, "h")):
        cdf = read_full(archive, quarter)
        t = utc_ticks(cdf, cdf.varattsget(FULL_MAG)["DEPEND_0"]).astype("datetime64[ns]")
        vectors = np.asarray(cdf.varget(FULL_MAG), dtype=float)
        if vectors.shape != (len(t), 3) or np.any(np.diff(t) <= np.timedelta64(0, "ns")):
            raise ValueError(f"Malformed/nonmonotonic full-resolution MAG: {quarter}")
        inside = (t >= start) & (t < end)
        good = _valid_records(cdf, FULL_MAG, vectors)
        vectors[~good] = np.nan
        b = np.linalg.norm(vectors[inside], axis=1)
        b[~good[inside]] = np.nan
        timestamps.append(t[inside])
        magnitudes.append(b)
        del vectors, cdf
    t, b = np.concatenate(timestamps), np.concatenate(magnitudes)
    if len(t) < 2 or np.any(np.diff(t) <= np.timedelta64(0, "ns")):
        raise ValueError(f"Insufficient/overlapping full-resolution MAG in {start} -- {end}")
    return t, b


def _short_rows(archive, geometry, centers, durations, supported, settings, cache_dir,
                identity, status_path, label, resume, pilot, donor=None):
    """Six-hour center blocks bound memory; each exact histogram uses all samples."""
    short = np.flatnonzero(durations <= np.timedelta64(24, "h"))
    rows, cache_hits, timings = [], 0, []
    start, end = archive.cfg.context_start, archive.cfg.context_end
    blocks = np.arange(start, end, np.timedelta64(6, "h"))
    for block_index, block_start in enumerate(blocks):
        columns = np.flatnonzero((centers >= block_start) & (centers < block_start + np.timedelta64(6, "h")))
        trials = [(i, j) for i in short for j in columns if supported[i, j]]
        if not trials:
            continue
        if pilot:
            chosen = {short[0], short[len(short) // 2], short[-1]}
            trials = [(i, j) for i, j in trials if i in chosen and j in {columns[0], columns[-1]}]
            if block_index not in {0, len(blocks) // 2, len(blocks) - 1}:
                continue
        if not trials:
            continue
        path = cache_dir / f"{'pilot_' if pilot else ''}short_core_{block_index:03d}.npz"
        payload = _cache(path, identity) if resume else None
        before = time.perf_counter()
        reused = payload is not None
        if payload is None:
            bounds = [(centers[j] - durations[i] // 2, centers[j] + durations[i] // 2) for i, j in trials]
            a, z = min(pair[0] for pair in bounds), max(pair[1] for pair in bounds)
            t, b = _load_full_native(archive, a, z)
            from tempfile import TemporaryDirectory
            with TemporaryDirectory(prefix="native_prefix_", dir=cache_dir) as scratch:
                raw = _native_raw(t, b, geometry, a, z, Path(scratch) / "prefix.npy")
                try:
                    raw["normalization_donor"] = donor
                    records = []
                    for (i, j), (left, right) in zip(trials, bounds):
                        row, _ = _calculate_interval(raw, left, right, settings)
                        row.update(source_product=FULL_MAG, native_cadence_seconds=raw["cadence"],
                                   duration_index=int(i), center_index=int(j))
                        records.append(row)
                finally:
                    if isinstance(raw["prefix"], np.memmap):
                        raw["prefix"]._mmap.close()
                    del raw
            payload = dict(rows=np.array(json.dumps(records, allow_nan=False)),
                           elapsed_seconds=np.array(time.perf_counter() - before))
            _cache(path, identity, payload)
            del t, b
        else:
            cache_hits += 1
        records = json.loads(str(payload["rows"]))
        expected = {(int(i), int(j)) for i, j in trials}
        actual = {(row["duration_index"], row["center_index"]) for row in records}
        if len(records) != len(trials) or actual != expected:
            raise ValueError(f"Short-window cache schedule mismatch: {path}")
        for row in records:
            i, j = row["duration_index"], row["center_index"]
            if utc(row["start_utc"]) != centers[j] - durations[i] // 2 or utc(row["end_utc_exclusive"]) != centers[j] + durations[i] // 2:
                raise ValueError(f"Short-window cache boundary mismatch: {path}")
        rows.extend(records)
        timings.append(dict(center_block=str(block_start), windows=len(records), reused=reused,
                            historical_calculation_seconds=float(payload["elapsed_seconds"]),
                            current_elapsed_seconds=time.perf_counter() - before))
        _write_json(status_path, dict(status="running", label=label, stage="full_resolution_short_windows",
                                     completed_center_blocks=block_index + 1, total_center_blocks=len(blocks),
                                     completed_short_windows=len(rows), cache_hits=cache_hits))
        print(f"{label}: native short scales, block {block_index + 1}/{len(blocks)}, {len(rows)} windows", flush=True)
    return rows, cache_hits, timings


def generate_gaussianity(start, end, *, label="PSP", settings=None, selected_intervals=None,
                        comparison_intervals=None, data_dir="data", work_dir="work/gaussianity",
                        output_dir="output/gaussianity", offline=False, resume=True, pilot=False,
                        trajectory_limits=None):
    """Paper Figures 1/3 across arbitrary dates; <=24 h uses full native MAG.

    The default 1-hour minimum and 30-minute spacing are explicit grid assumptions.
    Setting minimum_window_hours >24 retains the verified long-window workflow.
    """
    settings = settings or GaussianitySettings()
    if settings.minimum_window_hours > 24:
        return _generate_long(start, end, label=label, settings=settings, selected_intervals=selected_intervals,
                              comparison_intervals=comparison_intervals, data_dir=data_dir, work_dir=work_dir,
                              output_dir=output_dir, offline=offline, resume=resume, pilot=pilot,
                              trajectory_limits=trajectory_limits)
    start, end = utc(start), utc(end)
    centers, durations, supported = _window_grid(start, end, settings)
    selections = {name: tuple(map(utc, bounds)) for name, bounds in (selected_intervals or {}).items()}
    for name, (a, z) in selections.items():
        if not name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in name):
            raise ValueError("Selection names must contain only letters, digits, underscores or hyphens.")
        if not start <= a < z <= end:
            raise ValueError(f"Selection {name} must be within the search interval.")
    comparisons = {name: tuple(map(utc, bounds)) for name, bounds in (comparison_intervals or {}).items()}
    if any(not start <= a < z <= end for a, z in comparisons.values()):
        raise ValueError("Comparison guides must be within the search interval.")
    output, work, data = map(lambda p: Path(p).resolve(), (output_dir, work_dir, data_dir))
    output.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    stage = work / "staging" / digest(dict(start=str(start), end=str(end), settings=asdict(settings), label=label))
    stage.mkdir(parents=True, exist_ok=True)
    status_path = output / "status.json"
    archive = Archive(SimpleNamespace(data_dir=data, offline=bool(offline), context_start=start,
                                     context_end=end, trajectory_start=start, trajectory_end=end))
    started = time.perf_counter()
    _write_json(status_path, dict(status="running", stage="verified_long_windows", label=label))
    try:
        long = np.flatnonzero(durations > np.timedelta64(24, "h"))
        long_rows, parent, selected = [], None, {}
        long_selections = {name: bounds for name, bounds in selections.items() if bounds[1] - bounds[0] > np.timedelta64(1, "D")}
        if len(long) or long_selections:
            first_long_hours = float(durations[long[0]] / np.timedelta64(1, "h")) if len(long) else min(float((z - a) / np.timedelta64(1, "h")) for a, z in long_selections.values())
            long_settings = replace(settings, minimum_window_hours=first_long_hours,
                                    maximum_window_hours=max(settings.maximum_window_hours, first_long_hours))
            result = _generate_long(start, end, label=label, settings=long_settings,
                                    selected_intervals=long_selections,
                                    comparison_intervals=comparisons, trajectory_limits=trajectory_limits, data_dir=data, work_dir=work,
                                    output_dir=stage / "long", offline=offline, resume=resume, pilot=pilot)
            parent = json.loads(result.manifest.read_text())
            for source in parent["science_identity"]["sources"]:
                if sha(archive.fetch(source["url"])) != source["sha256"]:
                    raise ValueError("Verified long-window input changed: " + source["file"])
            # Per-row boundaries are matched below; the long cache has already
            # passed its original methods/settings/input and payload checks.
            long_report = json.loads(result.validation_report.read_text())
            if len(long):
                with result.window_table.open(newline="") as stream:
                    long_rows = list(csv.DictReader(stream))
            for name, bounds in selections.items():
                if bounds[1] - bounds[0] <= np.timedelta64(1, "D"):
                    continue
                selection_key = digest(dict(science=parent["scientific_key"], start=str(bounds[0]), end=str(bounds[1])))
                payload = _cache(Path(parent["cache_dir"]) / f"selected_{selection_key}.npz", selection_key)
                if payload is None:
                    raise ValueError("Verified selected-interval cache became unavailable")
                row = json.loads(str(payload.pop("row")))
                if not _selected_fit(parent["cache_dir"], selection_key, row, payload):
                    raise ValueError("Verified native fit-inset cache became unavailable")
                row["selection"] = name
                selected[name] = row, payload
        geometry, geometry_validation = _geometry(archive, start, end, settings)
        _write_json(status_path, dict(status="running", stage="preflight_full_resolution_sources", label=label))
        first = start.astype("datetime64[D]") + np.timedelta64(int((start - start.astype("datetime64[D]")) / np.timedelta64(6, "h")) * 6, "h")
        for quarter in np.arange(first, end, np.timedelta64(6, "h")):
            cdf = read_full(archive, quarter)
            if FULL_MAG not in cdf.cdf_info().zVariables:
                raise ValueError(f"Required native vector missing: {quarter}")
            del cdf
            print(f"{label}: verified native MAG source {quarter}", flush=True)
        methods = (_load_full_native, _native_raw, _short_rows, _calculate_interval,
                   _statistics, _regression_prefix, _valid_records, _geometry, _coverage_support, _interval_coverage,
                   _normalization_donor, _converted_statistics,
                   _window_grid, read_full, quarter_spec, utc_ticks, Archive.fetch, Archive.positions)
        identity = dict(method=COMPLETE_METHOD, settings=asdict(settings), start=str(start), end=str(end),
                        versions={name: version(name) for name in ("numpy", "scipy", "cdflib", "spiceypy")},
                        methods={f.__qualname__: digest(inspect.getsource(f)) for f in methods},
                        parent_scientific_identity=parent["science_identity"] if parent else None,
                        sources=sorted(archive.sources.values(), key=lambda source: source["file"]))
        key = digest(identity)
        cache_dir = work / key
        cache_dir.mkdir(exist_ok=True)
        _write_json(cache_dir / "identity.json", identity)
        short_rows, cache_hits, timings = _short_rows(archive, geometry, centers, durations, supported,
                                                     settings, cache_dir, key, status_path, label, resume, pilot,
                                                     donor=_normalization_donor(identity, work))
        for name, (a, z) in selections.items():
            if z - a > np.timedelta64(1, "D"):
                continue
            selection_key = digest(dict(science=key, start=str(a), end=str(z)))
            path = cache_dir / f"selected_{selection_key}.npz"
            payload = _cache(path, selection_key) if resume else None
            if payload is None:
                t, b = _load_full_native(archive, a, z)
                raw = _native_raw(t, b, geometry, a, z)
                row, arrays = _calculate_interval(raw, a, z, settings, detailed=True)
                payload = dict(row=np.array(json.dumps(row, allow_nan=False)), **arrays)
                _cache(path, selection_key, payload)
                del raw, t, b
            else:
                cache_hits += 1
            row = json.loads(str(payload.pop("row")))
            if not _selected_fit(cache_dir, selection_key, row, payload):
                t, b = _load_full_native(archive, a, z)
                raw = _native_raw(t, b, geometry, a, z)
                _selected_fit(cache_dir, selection_key, row, payload, raw)
                del raw, t, b
            row["selection"] = name
            selected[name] = row, payload
        js_map, s_map = np.full(supported.shape, np.nan), np.full(supported.shape, np.nan)
        lookup = {int(center.astype("int64")): j for j, center in enumerate(centers)}
        rows = []
        for record in [*long_rows, *short_rows]:
            row = dict(record)
            a, z = utc(row["start_utc"]), utc(row["end_utc_exclusive"])
            i = int(np.flatnonzero(durations == z - a)[0])
            j = lookup.get(int((a + (z - a) // 2).astype("int64")))
            if j is None or not supported[i, j]:
                raise ValueError("Long/short schedule reconciliation failed")
            row.update(duration_index=i, center_index=j, source_product=FULL_MAG if z - a <= np.timedelta64(1, "D") else MAG)
            if row["status"] == "available":
                js_map[i, j] = np.log10(max(float(row["js_distance"]), np.finfo(float).tiny))
                s_map[i, j] = float(row["s"])
            rows.append(row)
        rows.sort(key=lambda row: (row["duration_index"], row["center_index"]))
        if len({(row["duration_index"], row["center_index"]) for row in rows}) != len(rows):
            raise ValueError("Duplicate Gaussianity windows")
        if not pilot and len(rows) != int(supported.sum()):
            raise ValueError("Incomplete Gaussianity schedule; outputs were not replaced")
        t, b, br, diagnostics = _load_magnetic(archive, start, end)
        raw = dict(t=t, b=b, br=br, start=start, end=end)
        wind = _load_wind(archive, start, end)
        _write_json(status_path, dict(status="running", stage="render_and_validate", label=label, completed_windows=len(rows)))
        plot_raw = _magnetic_display(raw)
        figures = _plot(plot_raw, geometry, wind, centers, durations, js_map, s_map, selected, stage, str(label), pilot,
                        comparisons, trajectory_limits)
        plotting_bundle = _save_plot_bundle(stage, dict(scientific_key=key, science_identity=identity,
            sources=list(archive.sources.values()), label=str(label), pilot=pilot,
            render=dict(comparison_intervals={n: [str(a), str(b)] for n, (a, b) in comparisons.items()},
                        trajectory_limits=trajectory_limits)), plot_raw, geometry, wind, centers,
            durations, js_map, s_map, selected, archive)
        from PIL import Image
        from pypdf import PdfReader
        figure_validation = {}
        for name, paths in figures.items():
            with Image.open(paths["png"]) as image:
                image.verify()
            with Image.open(paths["png"]) as image:
                dimensions = list(image.size)
            pages = len(PdfReader(paths["pdf"]).pages)
            if pages != 1 or min(dimensions) < 100:
                raise ValueError("Invalid rendered Gaussianity figure: " + name)
            figure_validation[name] = dict(png_dimensions=dimensions, pdf_pages=pages, passed=True)
        for name, records in (("windows", rows), ("selections", [pair[0] for pair in selected.values()])):
            with (stage / f"{name}.csv").open("w", newline="") as stream:
                fields = list(dict.fromkeys(field for row in records for field in row))
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(records)
        save_arrays(stage / "scalogram.npz", dict(center_utc_ns=centers.astype("int64"), duration_ns=durations.astype("int64"),
                                                  supported=supported, log10_js_distance=js_map, exponent=s_map))
        validation = dict(status="pilot_complete" if pilot else "complete", label=label,
                          expected_windows=int(supported.sum()), calculated_windows=len(rows),
                          window_count_matches=len(rows) == int(supported.sum()),
                          available_windows=sum(row["status"] == "available" for row in rows),
                          full_resolution_windows=len(short_rows), reduced_resolution_windows=len(long_rows),
                          cache_hits=cache_hits, long_cache_hits=long_report["cache_hits"] if parent else 0,
                          selections=[pair[0] for pair in selected.values()], radius_interpolation=geometry_validation,
                          figures=figure_validation,
                          elapsed_seconds=time.perf_counter() - started, timings=timings,
                          native_magnetic_products={"duration_le_24h": FULL_MAG, "duration_gt_24h": MAG},
                          grid_note=f"{settings.minimum_window_hours:g}-hour minimum and {settings.center_step_minutes:g}-minute spacing assumed; zero-duration windows cannot be calculated")
        published_figures = {name: {extension: str(output / Path(path).name) for extension, path in paths.items()} for name, paths in figures.items()}
        manifest = dict(paper_doi=PAPER, reference_figures=[1, 2, 3], method=COMPLETE_METHOD, label=label,
                        scientific_key=key, plotting_bundle=plotting_bundle, science_identity=identity, settings=asdict(settings),
                        assumptions={**ASSUMPTIONS, "grid": f"{settings.center_step_minutes:g}-minute centers; {settings.minimum_window_hours:g}-{settings.maximum_window_hours:g}-hour windows; duration step twice center step; grid spacing assumed"},
                        selected_intervals={name: [str(a), str(z)] for name, (a, z) in selections.items()},
                        sources=list(archive.sources.values()), magnetic_daily_diagnostics=diagnostics,
                        missing_wind_products=wind["unavailable"], cache_dir=str(cache_dir), pilot=pilot,
                        parent_verified_long_scientific_key=parent["scientific_key"] if parent else None,
                        render=dict(identity=digest(dict({f.__qualname__: inspect.getsource(f) for f in (_plot, _fit_inset_limits, draw_solar_grid, draw_sun_symbol)}, style_sha256=sha(Path(__file__).with_name("style.py")))), matplotlib_version=version("matplotlib"),
                                    figures=published_figures, font_sizes_pt=FONT_SIZES, fonts="Arial", dpi=300, style_sha256=sha(Path(__file__).with_name("style.py")), histogram_ylim=[0, .035], histogram_tick_step=.005, histogram_display_clipping_only=True,
                                    trajectory_js_duration_hours=24 if np.any(durations == np.timedelta64(24, "h")) else settings.minimum_window_hours,
                                    trajectory_context="Selection start minus 24 h through end plus 48 h, clipped to measured context",
                                    trajectory_limits=trajectory_limits,
                                    comparison_intervals={name: [str(a), str(z)] for name, (a, z) in comparisons.items()},
                                    js_color_range=[-1.6, -.6], fit_color_range=[0, 4], fit_inset_percentiles=[0.01, 99.99], fit_inset_log_margin_fraction=.03, fit_inset_include_curve=True, fit_inset_tick_spacing_nT=100, fit_inset_minimum_upper_tick_nT=500),
                        outputs={path.name: sha(path) for path in stage.iterdir() if path.suffix in (".png", ".pdf", ".csv", ".npz")})
        _write_json(stage / "validation_report.json", validation)
        _write_json(stage / "manifest.json", manifest)
        # Completed older deliverables stay intact until the entire candidate is
        # calculated, rendered and numerically validated. No native-file deletion.
        import shutil
        for name, checksum in manifest["outputs"].items():
            temporary = output / (name + ".partial")
            shutil.copyfile(stage / name, temporary)
            if sha(temporary) != checksum:
                raise ValueError("Replacement checksum mismatch: " + name)
            atomic_replace(temporary, output / name)
        for name in ("manifest.json", "validation_report.json"):
            temporary = output / (name + ".partial")
            shutil.copyfile(stage / name, temporary)
            atomic_replace(temporary, output / name)
        _write_json(status_path, dict(status=validation["status"], label=label, completed_windows=len(rows)))
        return GaussianityResult(output, published_figures, output / "windows.csv", output / "selections.csv",
                                 output / "manifest.json", output / "validation_report.json")
    except Exception as error:
        _write_json(status_path, dict(status="error", label=label, error=str(error), traceback=traceback.format_exc()))
        print(f"ERROR {label}: {error}", flush=True)
        raise
    finally:
        if archive.kernels:
            archive.close()


def _fit_inset_limits(arrays, row):
    """Presentation limits: percentiles, complete fit, 500 nT tick and 3% log padding."""
    low, high = np.percentile(arrays["fit_b"], [.01, 99.99])
    radius = np.array([arrays["fit_radius"].min(), arrays["fit_radius"].max()])
    curve = np.exp(row["fit_log_coefficient"] - row["s"] * np.log(radius))
    limits = np.log([min(low, curve.min()), max(high, curve.max(), 500.)])
    margin = .03 * (limits[1] - limits[0])
    return np.exp(limits + [-margin, margin])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start", nargs="?")
    parser.add_argument("end", nargs="?")
    parser.add_argument("--input-file", help="JSON list of explicit labeled intervals and optional selected_intervals")
    parser.add_argument("--select", action="append", nargs=3, metavar=("NAME", "START", "END"), default=[])
    parser.add_argument("--compare", action="append", nargs=3, metavar=("NAME", "START", "END"), default=[],
                        help="Display-only red comparison guides; no additional calculations")
    parser.add_argument("--label", default="PSP")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--work-dir", default="work/gaussianity")
    parser.add_argument("--output-dir", default="output/gaussianity")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--benchmark", action="store_true", help="Write a small Figure A1-style numerical benchmark")
    parser.add_argument("--render-only", metavar="CALCULATION_DIR", help="Redraw a verified saved plotting bundle")
    for name, default in asdict(GaussianitySettings()).items():
        parser.add_argument("--" + name.replace("_", "-"), type=int if name == "histogram_bins" else float, default=default)
    args = parser.parse_args(argv)
    if args.render_only:
        render_gaussianity(args.render_only, None if args.output_dir == 'output/gaussianity' else args.output_dir)
        return 0
    settings = GaussianitySettings(**{name: getattr(args, name) for name in asdict(GaussianitySettings())})
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if args.benchmark:
        _write_json(output / "sampling_benchmark.json", sampling_benchmark())
    if args.input_file:
        intervals = json.loads(Path(args.input_file).read_text(encoding="utf8"))
        labels = [item["label"] for item in intervals]
        if len(set(labels)) != len(labels) or any(not name or not name.replace("_", "").replace("-", "").isalnum() for name in labels):
            parser.error("Input-file labels must be unique safe folder names.")
    elif args.start and args.end:
        intervals = [dict(label=args.label, start=args.start, end=args.end,
                          selected_intervals={name: [a, b] for name, a, b in args.select},
                          comparison_intervals={name: [a, b] for name, a, b in args.compare})]
    else:
        parser.error("Supply start/end or --input-file.")
    reports = []
    _write_json(output / "run_report.json", dict(status="running", pilot=args.pilot,
                                               labels=[item["label"] for item in intervals], intervals=[]))
    for item in intervals:
        destination = output / item["label"].lower() if args.input_file else output
        try:
            result = generate_gaussianity(item["start"], item["end"], label=item["label"], settings=settings,
                                         selected_intervals=item.get("selected_intervals"), data_dir=args.data_dir,
                                         comparison_intervals=item.get("comparison_intervals"),
                                         trajectory_limits=item.get("trajectory_limits"),
                                         work_dir=args.work_dir, output_dir=destination, offline=args.offline,
                                         resume=not args.no_resume, pilot=args.pilot)
            report = json.loads(result.validation_report.read_text(encoding="utf8"))
            if item.get("paper_reference"):
                reference = item["paper_reference"]
                row = next((r for r in report["selections"] if r["selection"] == reference["selection"]), {})
                comparison = {"figure": reference["figure"], "reference": reference,
                              "note": "Reported differences; no thresholds/settings tuned to force agreement"}
                for field in ("s", "mean_bstar_nT", "std_bstar_nT", "log10_js_distance"):
                    measured = np.log10(row["js_distance"]) if field == "log10_js_distance" and row.get("js_distance", 0) > 0 else row.get(field)
                    if field in reference and measured is not None:
                        comparison[field] = dict(calculated=float(measured), published=reference[field], difference=float(measured - reference[field]))
                report["paper_comparison"] = comparison
                _write_json(result.validation_report, report)
            reports.append(report)
        except Exception as error:
            reports.append(dict(label=item["label"], status="error", error=str(error)))
            traceback.print_exc()
        _write_json(output / "run_report.json", dict(status="running", intervals=reports))
    failed = any(row["status"] == "error" for row in reports)
    final_report = dict(status="error" if failed else "complete", pilot=args.pilot, intervals=reports)
    _write_json(output / "run_report.json", final_report)
    if args.pilot:
        _write_json(output / "pilot_report.json", final_report)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
