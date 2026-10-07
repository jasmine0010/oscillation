"""Generic, resumable Figure 5 calculation and rendering API."""
from __future__ import annotations

import csv
import hashlib
import inspect
import importlib.metadata
import json
import math
import os
import re
import tempfile
import time
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .cache_identity import sha
from .config import PROJECT, utc
from .regression_calculations import (
    CSV_FIELDS as ENGINE_FIELDS,
    ENERGY_QUARTILE_METHOD,
    EphemerisData,
    apply_decision_columns,
    configure,
    datetime_to_tt2000,
    iso_z,
    load_fields,
    load_qtn,
    load_span,
    prepare_cross_helicity,
    process_window,
    synthetic_power_law_metrics,
    unavailable_day_intervals,
)
from .regression_plotting import Figure5Config, plot
from .regression_types import Figure5Interval, Figure5IntervalStatus, Figure5Result, Figure5Settings


METHOD = "huang-regression-v5-interpolated-energy"
RENDER_METHOD = "huang-regression-v19-paper-range-bins"
BASELINE_DIR = PROJECT / "data" / "derived" / "figure5_processor_v2"
INPUT_DIR = PROJECT / "data" / "figure5_inputs"
PAPER_COUNTS = {"initial": 26625, "cleaned": 25643, "alfvenic": 7237}
DEFAULT_SETTINGS = Figure5Settings()
AUDIT_FIELDS = ["qtn_coverage_fraction", "passes_qtn_coverage", "passes_abs_sigma_c_primary_qtn_legacy"]
OUTPUT_FIELDS = list(ENGINE_FIELDS) + [field for field in AUDIT_FIELDS if field not in ENGINE_FIELDS]


def _json_hash(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode()).hexdigest()


def _runtime_versions() -> dict[str, str]:
    names=("numpy","scipy","matplotlib","pycwt","cdflib","spiceypy")
    values={}
    for name in names:
        try: values[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: values[name]="unavailable"
    return values


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False, default=str)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        _replace_with_retry(Path(temporary), path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _atomic_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "w", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        _replace_with_retry(Path(temporary), path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _replace_with_retry(source: Path, destination: Path, *, attempts: int = 30) -> None:
    """Atomically replace a file while tolerating short Windows/OneDrive scan locks."""
    for attempt in range(attempts):
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if attempt + 1 == attempts:
                raise
            time.sleep(min(0.05 * (2 ** min(attempt, 5)), 2.0))


def _as_utc(value: Any) -> datetime:
    stamp = utc(value)
    return stamp.astype("datetime64[us]").astype(datetime).replace(tzinfo=timezone.utc)


def _validated_intervals(intervals: Iterable[Figure5Interval], settings: Figure5Settings):
    values = list(intervals)
    if not values:
        raise ValueError("At least one Figure5Interval is required.")
    labels = [str(item.label).strip() for item in values]
    if any(not label for label in labels) or len(labels) != len(set(labels)):
        raise ValueError("Figure 5 interval labels must be nonempty and unique.")
    if settings.window_hours <= 0 or settings.step_minutes <= 0:
        raise ValueError("Window and step durations must be positive.")
    if not 0 <= settings.qtn_coverage_threshold < 1:
        raise ValueError("qtn_coverage_threshold must be in [0, 1).")
    result = []
    duration = timedelta(hours=float(settings.window_hours))
    for item, label in zip(values, labels):
        start, end = _as_utc(item.start), _as_utc(item.end)
        if end <= start:
            raise ValueError(f"{label}: end must be later than start.")
        if end - start < duration:
            raise ValueError(f"{label}: interval cannot contain one complete analysis window.")
        result.append((label, start, end))
    return result


def window_schedule(interval: Figure5Interval, settings: Figure5Settings = DEFAULT_SETTINGS) -> tuple[datetime, ...]:
    """Return start-inclusive, end-exclusive complete-window starts."""
    label, start, end = _validated_intervals([interval], settings)[0]
    del label
    last = end - timedelta(hours=float(settings.window_hours))
    step = timedelta(minutes=float(settings.step_minutes))
    count = int(math.floor((last - start) / step)) + 1
    return tuple(start + index * step for index in range(count))


def _schedule(start: datetime, end: datetime, settings: Figure5Settings) -> tuple[datetime, ...]:
    width = timedelta(hours=float(settings.window_hours))
    step = timedelta(minutes=float(settings.step_minutes))
    count = int(math.floor((end - start - width) / step)) + 1
    return tuple(start + index * step for index in range(count))


def _load_baseline() -> tuple[list[dict[str, str]], dict[str, Any]]:
    table = BASELINE_DIR / "window_table.csv"
    manifest_path = BASELINE_DIR / "window_table_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    expected = manifest["output"]
    if table.stat().st_size != expected["bytes"] or sha(table) != expected["sha256"]:
        raise RuntimeError("Verified processor-v2 baseline failed its size/checksum binding.")
    with table.open(newline="", encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != manifest["rows"]:
        raise RuntimeError("Verified processor-v2 baseline row count does not match its manifest.")
    return rows, manifest


def _bool(value: Any) -> bool:
    if value is True or value == "True":
        return True
    if value is False or value == "False":
        return False
    raise ValueError(f"Expected exact Boolean, got {value!r}.")


def _audited_row(row: Mapping[str, Any], label: str, settings: Figure5Settings) -> dict[str, Any]:
    result = dict(row)
    result["encounter"] = label
    qtn = int(float(result.get("sigma_qtn_samples") or 0))
    span = int(float(result.get("span_window_records") or 0))
    fraction = qtn / span if span else 0.0
    result["qtn_coverage_fraction"] = fraction
    result["passes_qtn_coverage"] = fraction > settings.qtn_coverage_threshold
    historical = _bool(result["passes_abs_sigma_c_primary_qtn"])
    result["passes_abs_sigma_c_primary_qtn_legacy"] = historical
    result["passes_abs_sigma_c_primary_qtn"] = historical and bool(result["passes_qtn_coverage"])
    result["passes_abs_sigma_c_cut"] = result["passes_abs_sigma_c_primary_qtn"]
    return result


def _verify_bound_sources(start: datetime, end: datetime, data_dir: Path) -> None:
    missing=[]; changed=[]
    for record in _verified_index().values():
        day=datetime.fromisoformat(record["date"]).date()
        if not (start.date() <= day <= (end-timedelta(microseconds=1)).date()):
            continue
        path=data_dir/record["filename"]
        if not path.is_file():
            missing.append(record["filename"]);continue
        if path.stat().st_size!=int(record["bytes"]) or sha(path)!=record["sha256"]:
            changed.append(record["filename"])
    if missing or changed:
        raise RuntimeError(
            f"Verified promotion-cache sources are unavailable or changed "
            f"(missing={len(missing)}, changed={len(changed)}); refusing unverified reuse. "
            f"First missing: {missing[:1]}; first changed: {changed[:1]}"
        )


def _baseline_rows_for(label: str, start: datetime, end: datetime, settings: Figure5Settings,
                       data_dir: Path, offline: bool):
    manifest = json.loads((BASELINE_DIR / "window_table_manifest.json").read_text(encoding="utf8"))
    if manifest.get("energy_quartile_method") != ENERGY_QUARTILE_METHOD:
        return None, manifest
    if settings != DEFAULT_SETTINGS:
        return None, None
    try:
        _verify_bound_sources(start,end,data_dir)
    except RuntimeError:
        if offline: raise
        return None, None
    rows, manifest = _load_baseline()
    wanted = {iso_z(value) for value in _schedule(start, end, settings)}
    by_start = {row["window_start_utc"]: row for row in rows}
    if not wanted.issubset(by_start):
        return None, manifest
    selected = [_audited_row(by_start[key], label, settings) for key in sorted(wanted)]
    return selected, manifest


def _verified_index() -> dict[str, dict[str, str]]:
    with (INPUT_DIR / "verified_files.csv").open(newline="", encoding="utf8") as stream:
        return {row["filename"]: row for row in csv.DictReader(stream)}


def _version_tuple(filename: str) -> tuple[int, ...]:
    return tuple(map(int, re.findall(r"\d+", filename.rsplit("_v", 1)[1].removesuffix(".cdf"))))


def _select_official_name(stem: str, listing: str, preferred: str | None) -> str:
    names = set(re.findall(re.escape(stem) + r"[\d.]+\.cdf", listing, flags=re.IGNORECASE))
    if not names:
        raise FileNotFoundError(f"No official product matches {stem}")
    expected = stem + preferred + ".cdf" if preferred else None
    return expected if expected in names else max(names, key=_version_tuple)


def _future_product_spec(product: str, day, listings: dict[str, str], offline: bool, data_dir: Path):
    from .data import daily_spec
    if product == "qtn":
        date = np.datetime_as_string(np.datetime64(day, "D"), unit="D").replace("-", "")
        year = date[:4]
        base = f"https://spdf.gsfc.nasa.gov/pub/data/psp/fields/l3/sqtn_rfs_v1v2/{year}/"
        stem = f"psp_fld_l3_sqtn_rfs_v1v2_{date}_v"
        preferred = None
    else:
        base, stem, preferred = daily_spec("mag" if product == "fields" else "spi", np.datetime64(day))
    cached = list(data_dir.glob(stem + "*.cdf"))
    if offline:
        if not cached:
            raise FileNotFoundError(f"Missing cached {product} input matching {stem}*.cdf")
        name = max((path.name for path in cached), key=_version_tuple)
    else:
        if base not in listings:
            from urllib.request import urlopen
            with urlopen(base, timeout=120) as response:
                listings[base] = response.read().decode("utf8", errors="replace")
        try:
            name = _select_official_name(stem, listings[base], preferred)
        except FileNotFoundError:
            return {"available": False, "filename": None, "version": None, "url": base,
                    "reason": f"No official daily {product} product matches {stem}"}
    version = name.rsplit("_v", 1)[-1].removesuffix(".cdf")
    return {"available": True, "filename": name, "version": version, "url": base + name}


def _source_rows(label: str, start: datetime, end: datetime, data_dir: Path, offline: bool):
    known = json.loads((INPUT_DIR / "cdf_file_manifest.json").read_text(encoding="utf8"))
    by_key = {(row["date"], row["product"]): dict(row) for row in known}
    verified = _verified_index()
    rows = []
    listings: dict[str, str] = {}
    first = start.date()
    last = (end - timedelta(microseconds=1)).date()
    days = (last - first).days + 1
    for offset in range(days):
        day = first + timedelta(days=offset)
        date_text = day.isoformat()
        for product, kind in (("fields", "mag"), ("span", "spi"), ("qtn", "qtn")):
            row = dict(by_key.get((date_text, product), {}))
            if not row:
                selected = _future_product_spec(product, day, listings, offline, data_dir)
                row = {"date": date_text, "product": product, **selected}
            row["encounter"] = label
            if row.get("available"):
                path = data_dir / row["filename"]
                if not path.is_file():
                    if offline:
                        raise FileNotFoundError(f"Missing verified local input: {path}")
                    from urllib.request import urlopen
                    content=urlopen(row["url"],timeout=120).read()
                    temporary=path.with_suffix(path.suffix+'.partial');temporary.write_bytes(content);temporary.replace(path)
                actual = sha(path)
                record = verified.get(row["filename"])
                if record is not None:
                    if (path.stat().st_size != int(record["bytes"]) or record["sha256"] != actual
                            or record["cdf_valid"].lower() != "true"):
                        raise RuntimeError(f"Input failed its verified source binding: {path}")
                elif offline:
                    raise RuntimeError(f"Offline input is not in the verified source inventory: {path}")
                row["sha256"] = actual
            rows.append(row)
    return rows


def _ephemeris(label: str, start: datetime, end: datetime, data_dir: Path, offline: bool):
    # The promoted Horizons table is selected by time, not encounter number.
    epoch, radius, stamps = [], [], []
    with (INPUT_DIR / "ephemeris_15min.csv").open(newline="", encoding="utf8") as stream:
        for row in csv.DictReader(stream):
            stamp = _as_utc(row["utc"])
            if start <= stamp <= end:
                epoch.append(datetime_to_tt2000(stamp)); radius.append(float(row["r_km"])); stamps.append(row["utc"])
    expected = int((end - start).total_seconds() // 900) + 1
    if len(epoch) == expected and epoch[0] == datetime_to_tt2000(start) and epoch[-1] == datetime_to_tt2000(end):
        return EphemerisData(np.asarray(epoch, dtype=np.int64), np.asarray(radius), stamps), {
            "source": "verified_reconstructed_horizons_table",
            "table_sha256": sha(INPUT_DIR / "ephemeris_15min.csv"),
            "start": iso_z(start), "end": iso_z(end), "samples": len(epoch),
        }
    if offline:
        raise FileNotFoundError(
            "The verified 15-minute Horizons table does not cover this interval and offline=True."
        )
    from .horizons import psp_radius
    _, values, _, provenance = psp_radius(start, end, data_dir / "horizons", offline=False)
    # Query times are a regular 15-minute UTC schedule. Keep the engine's existing
    # TT2000 time axis so this source substitution affects no downstream interpolation.
    times = [start + timedelta(minutes=15 * index) for index in range(len(values))]
    return EphemerisData(
        np.asarray([datetime_to_tt2000(value) for value in times], dtype=np.int64),
        values,
        [iso_z(value) for value in times],
    ), provenance


def _scientific_identity(settings: Figure5Settings, sources: Sequence[Mapping[str, Any]],
                         ephemeris_provenance: Mapping[str, Any]) -> str:
    return _json_hash({"method": METHOD, "settings": asdict(settings),
        "dependency_versions": _runtime_versions(),
        "engine_sha256": sha(Path(inspect.getsourcefile(process_window))),
        "ephemeris": dict(ephemeris_provenance),
        "sources": [{"date": row.get("date"), "product": row.get("product"),
                     "filename": row.get("filename"), "version": row.get("version"),
                     "url": row.get("url"), "sha256": row.get("sha256"),
                     "available": row.get("available"), "reason": row.get("reason")} for row in sources]})


def _calculate_interval(label: str, start: datetime, end: datetime, settings: Figure5Settings,
                        data_dir: Path, work_dir: Path, offline: bool, resume: bool,
                        use_verified_promotion_cache: bool = True):
    starts = _schedule(start, end, settings)
    table_path = work_dir / label / "windows.csv"
    receipt_path = work_dir / label / "calculation_manifest.json"
    baseline, baseline_manifest = (None, None)
    if use_verified_promotion_cache:
        baseline, baseline_manifest = _baseline_rows_for(label, start, end, settings, data_dir, offline)
    if baseline is not None:
        identity = _json_hash({"legacy_method": baseline_manifest["survey_method_identity_sha256"],
            "baseline_sha256": baseline_manifest["output"]["sha256"], "settings": asdict(settings),
            "dependency_versions": _runtime_versions(), "starts": [iso_z(value) for value in starts],
            "qtn_audit": "sigma_qtn_samples/span_window_records"})
        fields = list(baseline[0]) if baseline else list(ENGINE_FIELDS)
        _atomic_csv(table_path, baseline, fields)
        _atomic_json(receipt_path, {"status": "complete", "source": "verified_processor_v2_promotion_cache",
            "scientific_identity": identity, "rows": len(baseline), "table_sha256": sha(table_path),
            "baseline_manifest_sha256": sha(BASELINE_DIR / "window_table_manifest.json")})
        return baseline, table_path, identity, "verified-cache"

    sources = _source_rows(label, start, end, data_dir, offline)
    eph, ephemeris_provenance = _ephemeris(label, start, end, data_dir, offline)
    identity = _scientific_identity(settings, sources, ephemeris_provenance)
    if resume and table_path.exists() and receipt_path.exists():
        receipt = json.loads(receipt_path.read_text(encoding="utf8"))
        if receipt.get("scientific_identity") == identity and receipt.get("table_sha256") == sha(table_path):
            with table_path.open(newline="", encoding="utf8") as stream:
                cached = list(csv.DictReader(stream))
            if len(cached) == len(starts):
                return cached, table_path, identity, "resumed"
    configure(settings, data_root=data_dir)
    start_tt, end_tt = datetime_to_tt2000(start), datetime_to_tt2000(end)
    fields_data = load_fields([r for r in sources if r["product"] == "fields"], start_tt, end_tt)
    span_data = load_span([r for r in sources if r["product"] == "span"], start_tt, end_tt)
    qtn_rows = [r for r in sources if r["product"] == "qtn"]
    qtn_data = load_qtn(qtn_rows, start_tt, end_tt)
    cross = prepare_cross_helicity(fields_data, span_data, qtn_data, unavailable_day_intervals(qtn_rows))
    completed = []
    if resume and table_path.exists():
        with table_path.open(newline="", encoding="utf8") as stream:
            completed = list(csv.DictReader(stream))
        if any(row.get("run_fingerprint") != identity for row in completed):
            completed = []
    done = {row["window_start_utc"] for row in completed}
    checkpoint_every = 10
    for index, window_start in enumerate(starts):
        if iso_z(window_start) in done:
            continue
        row = _audited_row(
            process_window(label, index, window_start, identity, fields_data, span_data, eph, cross),
            label, settings,
        )
        completed.append(row)
        completed.sort(key=lambda value: int(value["window_start_tt2000"]))
        if len(completed) % checkpoint_every == 0 or len(completed) == len(starts):
            _atomic_csv(table_path, completed, OUTPUT_FIELDS)
            _atomic_json(receipt_path, {"status": "incomplete", "scientific_identity": identity,
                "rows": len(completed), "expected_rows": len(starts), "table_sha256": sha(table_path),
                "checkpoint_every_windows": checkpoint_every})
    _atomic_json(receipt_path, {"status": "complete", "scientific_identity": identity,
        "rows": len(completed), "expected_rows": len(starts), "table_sha256": sha(table_path)})
    return completed, table_path, identity, "calculated"


def _normalized(row: Mapping[str, Any]) -> dict[str, Any]:
    number = lambda key: None if row.get(key) in (None, "") else float(row[key])
    return {"encounter": row["encounter"], "start_utc": str(row["window_start_utc"]).replace("Z", ""),
        "end_utc_exclusive": str(row["window_end_utc"]).replace("Z", ""),
        "heliocentric_distance_Rsun": number("r_mean_rsun"),
        "advection_hours": None if number("t_adv_mean_seconds") is None else number("t_adv_mean_seconds") / 3600,
        "advection_relative_variability": number("t_adv_relative_std"),
        "midpoint_period_s": number("period_mid_seconds"), "peak_period_s": number("period_peak_seconds"),
        "sigma_c": number("sigma_c"), "passes_t_adv_primary": _bool(row["passes_t_adv_primary"]),
        "passes_abs_sigma_c_primary_qtn": _bool(row["passes_abs_sigma_c_primary_qtn"]),
        "qtn_coverage_fraction": number("qtn_coverage_fraction"), "spectrum_status": row["spectrum_status"],
        "coi_mode": row["coi_mode"], "b_coverage_fraction": number("b_coverage_fraction"),
        "source_window_index": int(row["window_index"])}


def render_figure5(table_path, manifest_path, output_dir, *, highlight_intervals=None,
                   render_config: Figure5Config = Figure5Config()) -> Path:
    """Render a checksum-verified calculation table without recomputation."""
    table_path, manifest_path, output = Path(table_path), Path(manifest_path), Path(output_dir)
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    if manifest.get("status") != "complete" or manifest["combined_table_sha256"] != sha(table_path):
        raise RuntimeError("Calculation table is incomplete or failed its manifest checksum.")
    with table_path.open(newline="", encoding="utf8") as stream:
        raw = list(csv.DictReader(stream))
    if len(raw) != manifest["rows"]:
        raise RuntimeError("Calculation row count differs from its manifest.")
    rows = [_normalized(row) for row in raw]
    primary = [row for row in rows if row["passes_t_adv_primary"]]
    selected = [row for row in rows if row["passes_abs_sigma_c_primary_qtn"]]
    tracks = None
    if highlight_intervals:
        colors = ("#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd")
        tracks = {label: {"start": str(utc(bounds[0])), "end": str(utc(bounds[1])), "color": colors[i % len(colors)]}
                  for i, (label, bounds) in enumerate(highlight_intervals.items())}
    output.mkdir(parents=True, exist_ok=True)
    figure = output / "figure5.png"
    temporary_figure = output / "figure5.partial.png"
    plot(primary, selected, render_config, temporary_figure, track_rows=primary,
         track_intervals=tracks or {}, minimum_bin_count=10)
    _replace_with_retry(temporary_figure, figure)
    pdf = output / "figure5.pdf"
    _replace_with_retry(output / "figure5.partial.pdf", pdf)
    _atomic_json(output / "render_manifest.json", {"status": "complete", "render_method": RENDER_METHOD,
        "render_identity": _json_hash({"method": RENDER_METHOD, "highlights": highlight_intervals,
                                       "config": asdict(render_config), "style_sha256": sha(Path(__file__).with_name("style.py")), "export_sha256": sha(Path(__file__).with_name("figure_export.py"))}),
        "render_config": asdict(render_config),
        "calculation_manifest_sha256": sha(manifest_path), "figure_sha256": sha(figure),
        "pdf_sha256": sha(pdf), "export_width_inches": 7.2,
        "counts": {"initial": len(rows), "cleaned": len(primary), "alfvenic": len(selected)}})
    return figure


def generate_figure5(*, intervals: Sequence[Figure5Interval], data_dir="data", work_dir="work/regression",
                     output_dir="output/regression_custom", offline=True, resume=True,
                     settings: Figure5Settings = DEFAULT_SETTINGS, highlight_intervals=None,
                     use_verified_promotion_cache: bool = True) -> Figure5Result:
    """Calculate and render Figure 5 populations for arbitrary labeled intervals."""
    validated = _validated_intervals(intervals, settings)
    data = Path(data_dir).resolve(); work = Path(work_dir).resolve(); output = Path(output_dir).resolve()
    work.mkdir(parents=True, exist_ok=True); output.mkdir(parents=True, exist_ok=True)
    all_rows, paths, statuses, identities = [], [], [], {}
    for label, start, end in validated:
        expected = len(_schedule(start, end, settings))
        try:
            rows, path, identity, source = _calculate_interval(
                label, start, end, settings, data, work, offline, resume,
                use_verified_promotion_cache=use_verified_promotion_cache,
            )
        except Exception as exc:
            statuses.append(Figure5IntervalStatus(label, iso_z(start), iso_z(end), expected, 0, "unavailable", message=str(exc)))
            _atomic_json(output / "run_status.json", {"status":"failed", "failed_interval":label,
                "requested_start":iso_z(start), "requested_end_exclusive":iso_z(end),
                "expected_windows":expected, "completed_windows":0, "error":str(exc)})
            raise RuntimeError(f"Figure 5 interval {label} failed without shortening its requested range: {exc}") from exc
        all_rows.extend(rows); paths.append(path); identities[label] = identity
        statuses.append(Figure5IntervalStatus(label, iso_z(start), iso_z(end), expected, len(rows), "complete", path, source))
    fields = list(all_rows[0]) if all_rows else list(ENGINE_FIELDS)
    combined = output / "window_table.csv"
    _atomic_csv(combined, all_rows, fields)
    counts = {"initial": len(all_rows),
        "cleaned": sum(_bool(row["passes_t_adv_primary"]) for row in all_rows),
        "alfvenic": sum(_bool(row["passes_abs_sigma_c_primary_qtn"]) for row in all_rows)}
    manifest_path = output / "method_manifest.json"
    manifest = {"status": "complete", "method": METHOD, "scientific_settings": asdict(settings),
        "energy_quartile_method": ENERGY_QUARTILE_METHOD,
        "synthetic_power_law_benchmark": synthetic_power_law_metrics(),
        "scientific_identities": identities, "intervals": [{"label": a, "start": iso_z(b), "end": iso_z(c)} for a,b,c in validated],
        "rows": len(all_rows), "combined_table": str(combined), "combined_table_sha256": sha(combined),
        "population_counts": counts, "qtn_condition": "eta_QTN > 50% (strict, configurable threshold)",
        "rendering_separate_from_calculation": True,
        "used_verified_promotion_cache": bool(use_verified_promotion_cache)}
    _atomic_json(manifest_path, manifest)
    figure = render_figure5(combined, manifest_path, output, highlight_intervals=highlight_intervals)
    validation = {"status": "complete", "all_intervals_complete": all(s.status == "complete" for s in statuses),
        "expected_rows_equal_exported_rows": sum(s.expected_windows for s in statuses) == len(all_rows),
        "plotted_population_counts": counts, "combined_table_sha256": sha(combined), "figure_sha256": sha(figure)}
    validation_path = output / "validation_report.json"; _atomic_json(validation_path, validation)
    _atomic_json(output / "run_status.json", {"status":"complete", "manifest":str(manifest_path),
        "validation_report":str(validation_path)})
    return Figure5Result(figure, tuple(paths), combined, manifest_path, validation_path, counts, tuple(statuses))
