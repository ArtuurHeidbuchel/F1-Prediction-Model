"""Download past races from OpenF1 (free, no login, 2023 onwards) and cache the raw rows.

Each race is stored once as gzipped JSON in data/openf1/<session_key>/, exactly as the API
returned it. Nothing is interpreted here: that is the adapter's job.
"""
import gzip
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

from .. import config
from ..data import _retry_delay

API_BASE = "https://api.openf1.org/v1"
CACHE_DIR = config.DATA_DIR / "openf1"
ENDPOINTS = ("sessions", "drivers", "laps", "intervals", "position", "pit", "stints",
             "race_control", "weather", "session_result")
REQUIRED = ("sessions", "drivers", "laps", "position")  # without these a race can't be replayed
PAUSE = 2.1  # seconds between requests, to stay under 30 per minute
SETTLE = timedelta(hours=6)  # don't cache a race until its data has stopped changing


def _get(endpoint: str, params: dict, retries: int = 7) -> list[dict]:
    """One API call. OpenF1 answers 404 when a query has no rows, so that means []."""
    error = None
    for attempt in range(retries):
        time.sleep(PAUSE)
        try:
            resp = requests.get(f"{API_BASE}/{endpoint}", params=params, timeout=90)
        except (requests.ConnectionError, requests.Timeout) as e:
            error, delay = e, min(5 * 2**attempt, 60)
        else:
            if resp.status_code == 404:
                return []
            if resp.status_code != 429 and resp.status_code < 500:
                resp.raise_for_status()
                return resp.json()
            error, delay = f"HTTP {resp.status_code}", _retry_delay(resp, attempt)
        if attempt < retries - 1:
            print(f"    {endpoint}: {error}, retrying in {delay:.0f}s...")
            time.sleep(delay)
    raise RuntimeError(f"OpenF1 request kept failing: {endpoint} {params} ({error})")


def _settled(session: dict, now: datetime) -> bool:
    return datetime.fromisoformat(session["date_end"]) + SETTLE < now


def list_races(now: datetime | None = None) -> list[dict]:
    """Every finished Grand Prix (no sprints, no cancelled races), oldest first."""
    now = now or datetime.now(timezone.utc)
    rows = _get("sessions", {"session_name": "Race"})
    return sorted(
        (r for r in rows if not r.get("is_cancelled") and _settled(r, now)),
        key=lambda r: r["date_start"],
    )


def _path(session_key: int, endpoint: str) -> Path:
    return CACHE_DIR / str(session_key) / f"{endpoint}.json.gz"


def load_race(session_key: int) -> dict[str, list[dict]]:
    """Raw rows per endpoint, read from the cache; whatever is missing is downloaded first."""
    raw = {}
    for endpoint in ENDPOINTS:
        path = _path(session_key, endpoint)
        if path.exists():
            with gzip.open(path, "rt", encoding="utf-8") as f:
                raw[endpoint] = json.load(f)
            continue
        rows = _get(endpoint, {"session_key": session_key})
        if not rows and endpoint in REQUIRED:
            raise RuntimeError(f"OpenF1 has no {endpoint} for session {session_key}")
        if endpoint == "sessions" and not _settled(rows[0], datetime.now(timezone.utc)):
            raise RuntimeError(f"Session {session_key} is not finished yet, so it can't be replayed")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")  # an interrupted write must not look like a cached file
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            json.dump(rows, f)
        tmp.replace(path)
        raw[endpoint] = rows
    return raw


def cached_sessions() -> list[int]:
    """Session keys that are fully downloaded."""
    if not CACHE_DIR.exists():
        return []
    return sorted(
        int(d.name) for d in CACHE_DIR.iterdir()
        if d.name.isdigit() and all(_path(int(d.name), e).exists() for e in ENDPOINTS)
    )
