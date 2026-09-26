"""Small, checksum-recorded client for PSP heliocentric radii from JPL Horizons."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np


API_URL = "https://ssd.jpl.nasa.gov/api/horizons.api"
PSP_COMMAND = "-96"
SUN_CENTER = "500@10"


def _iso_minute(value: datetime) -> str:
    return value.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _atomic_bytes(path: Path, value: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _parse_vectors(payload: dict) -> tuple[np.ndarray, np.ndarray, list[str]]:
    signature = payload.get("signature", {})
    if signature.get("source") != "NASA/JPL Horizons API":
        raise RuntimeError(f"Unexpected Horizons API signature: {signature!r}")
    result = payload.get("result", "")
    if "$$SOE" not in result or "$$EOE" not in result:
        raise RuntimeError("Horizons response contains no complete ephemeris table.")
    body = result.split("$$SOE", 1)[1].split("$$EOE", 1)[0]
    epochs, radii, stamps = [], [], []
    for row in csv.reader(io.StringIO(body)):
        if len(row) < 5 or not row[0].strip():
            continue
        try:
            jd = float(row[0])
            xyz = np.asarray([float(row[2]), float(row[3]), float(row[4])], dtype=float)
        except (ValueError, IndexError):
            continue
        # Horizons vector epochs are TDB Julian dates. The numerical engine only
        # interpolates radius, so retain its returned calendar text for provenance
        # and derive a monotonic Unix-like axis from JD without a SPICE dependency.
        unix_seconds = (jd - 2440587.5) * 86400.0
        epochs.append(int(round(unix_seconds * 1e9)))
        radii.append(float(np.linalg.norm(xyz)))
        stamps.append(row[1].strip())
    if not epochs:
        raise RuntimeError("Horizons ephemeris table could not be parsed.")
    return np.asarray(epochs, dtype=np.int64), np.asarray(radii), stamps


def psp_radius(start: datetime, end: datetime, cache_dir: Path, *, offline: bool):
    """Return Horizons epochs, heliocentric radii in km, timestamps, and provenance."""
    params = {
        "format": "json", "COMMAND": f"'{PSP_COMMAND}'", "OBJ_DATA": "'NO'",
        "MAKE_EPHEM": "'YES'", "EPHEM_TYPE": "'VECTORS'", "CENTER": f"'{SUN_CENTER}'",
        "START_TIME": f"'{_iso_minute(start)}'", "STOP_TIME": f"'{_iso_minute(end)}'",
        "STEP_SIZE": "'15 m'", "OUT_UNITS": "'KM-S'", "VEC_TABLE": "'1'",
        "CSV_FORMAT": "'YES'", "VEC_LABELS": "'NO'", "REF_SYSTEM": "'ICRF'",
        "REF_PLANE": "'ECLIPTIC'", "VEC_CORR": "'NONE'", "TIME_DIGITS": "'MINUTES'",
    }
    query = urlencode(params)
    identity = hashlib.sha256(query.encode()).hexdigest()
    raw_path = Path(cache_dir) / f"psp_horizons_{identity}.json"
    if raw_path.is_file():
        raw = raw_path.read_bytes()
    elif offline:
        raise FileNotFoundError(f"No verified Horizons response for requested range: {raw_path}")
    else:
        with urlopen(API_URL + "?" + query, timeout=120) as response:
            raw = response.read()
        # Parse before committing a response to the reusable cache.
        _parse_vectors(json.loads(raw))
        _atomic_bytes(raw_path, raw)
    payload = json.loads(raw)
    epoch, radius, stamps = _parse_vectors(payload)
    provenance = {
        "api": API_URL, "api_version": payload["signature"].get("version"),
        "query_identity": identity, "response_path": str(raw_path),
        "response_sha256": _sha256_bytes(raw), "query_parameters": params,
    }
    return epoch, radius, stamps, provenance
