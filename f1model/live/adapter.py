"""OpenF1 rows -> events. The only file that knows OpenF1's field names and quirks.

All protection against leaking the future lives here: each fact gets the time at which it could
first have been known. When that time is uncertain we pick a later one, never an earlier one.
"""
import csv
import re
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Iterator

from .. import config
from . import openf1
from .events import (FINISHED, GREEN, RED, SAFETY_CAR, VSC, Driver, Event, GapUpdated, LapCompleted,
                     PitEntered, PitExited, PositionChanged, RaceInfo, TimePenalty, TrackStatus,
                     TyresFitted, Weather, sort_key)

LAPS_CSV = config.CONFIG_DIR / "race_laps.csv"
PIT_FEED_FROM = datetime(2023, 6, 1, tzinfo=timezone.utc)  # the six races before this have no pit rows
UNKNOWN_TYRE = "UNKNOWN"
CLOCK_NOISE = timedelta(seconds=5)  # lap starts and durations normally agree to within a second


def scheduled_laps(circuit: str) -> int:
    """Planned race distance. Never use the number of laps actually driven: that reveals early
    whether a race will be cut short."""
    with open(LAPS_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["circuit"] == circuit:
                return int(row["laps"])
    raise KeyError(f"No scheduled laps for {circuit!r}: add it to {LAPS_CSV}")


def _time(s: str | None) -> datetime | None:
    return datetime.fromisoformat(s) if s else None


def _race_info(raw: dict) -> RaceInfo:
    s = raw["sessions"][0]
    return RaceInfo(
        session_key=s["session_key"], year=s["year"], circuit=s["circuit_short_name"],
        start=_time(s["date_start"]), scheduled_laps=scheduled_laps(s["circuit_short_name"]),
        drivers={
            d["driver_number"]: Driver(d["driver_number"], d["name_acronym"], d["full_name"], d["team_name"])
            for d in raw["drivers"]
        },
    )


def _track_status(rows: list[dict], scheduled: datetime) -> list[TrackStatus]:
    """Safety cars end at TRACK CLEAR. Under a red flag TRACK CLEAR only means the track is clean;
    racing resumes at the next SESSION STARTED. Messages from before the scheduled start are
    ignored: Mexico City 2026 has a stray SESSION STARTED hours before the race."""
    events, status = [], None
    for r in sorted(rows, key=lambda r: r["date"]):
        if _time(r["date"]) < scheduled:
            continue
        msg, new = (r["message"] or "").strip(), None
        if msg in ("CHEQUERED FLAG", "SESSION FINISHED"):
            new = FINISHED
        elif r.get("flag") == "RED" or msg.startswith("RED FLAG") or msg == "SESSION ABORTED":
            new = RED
        elif msg == "SESSION STARTED":
            new = GREEN
        elif msg == "SAFETY CAR DEPLOYED" and status != RED:
            new = SAFETY_CAR
        elif msg in ("VSC DEPLOYED", "VIRTUAL SAFETY CAR DEPLOYED") and status != RED:
            new = VSC
        elif msg == "TRACK CLEAR" and status in (SAFETY_CAR, VSC):
            new = GREEN
        if new and new != status:
            events.append(TrackStatus(_time(r["date"]), new))
            status = new
        if status == FINISHED:
            break
    return events


PENALTY = re.compile(r"(\d+) SECOND TIME PENALTY FOR CAR (\d+)")


def _penalties(rows: list[dict]) -> list[TimePenalty]:
    """Time penalties only. Drive-throughs are served at once, so the gaps already show them."""
    events = []
    for r in rows:
        if found := PENALTY.search(r["message"] or ""):
            seconds, driver = map(int, found.groups())
            events.append(TimePenalty(_time(r["date"]), driver, seconds, "PENALTY SERVED" in r["message"]))
    return events


def _red_periods(status: list[TrackStatus]) -> list[tuple[datetime, datetime]]:
    periods, since = [], None
    for e in status:
        if e.status == RED:
            since = e.t
        elif since:
            periods.append((since, e.t))
            since = None
    return periods


def _laps(rows: list[dict]) -> list[LapCompleted]:
    """A lap is known at its start + duration. If either is missing, or the whole row is, the
    start of the next lap still proves that this one ended. It also wins when the two clearly
    disagree: after a red flag on lap 1, that lap can be stamped with the time of the restart.
    A lap with neither is left out."""
    by_driver = defaultdict(dict)
    for r in rows:
        by_driver[r["driver_number"]][r["lap_number"]] = r
    events = []
    for driver, laps in by_driver.items():
        for n in range(1, max(laps) + 1):
            row, following = laps.get(n, {}), laps.get(n + 1, {})
            start, duration = _time(row.get("date_start")), row.get("lap_duration")
            end = start + timedelta(seconds=duration) if start and duration else None
            next_start = _time(following.get("date_start"))
            if next_start and (end is None or end - next_start > CLOCK_NOISE):
                end = next_start
            if end:
                events.append(LapCompleted(end, driver, n, duration, bool(row.get("is_pit_out_lap"))))
    return events


def _pit_feed_stops(pit: list[dict], stints: list[dict], red: list[tuple[datetime, datetime]]) -> list[Event]:
    """Stops from the pit feed. `pit.date` is when the car LEFT the pit lane, so it went in at
    date - lane_duration. Its new tyres are known when it leaves."""
    tyres = {(s["driver_number"], s["lap_start"]): s for s in stints if s["stint_number"] > 1}
    events = []
    for r in pit:
        driver, lap, duration = r["driver_number"], r["lap_number"], r["lane_duration"]
        left = _time(r["date"])
        entered = left - timedelta(seconds=duration or 0)
        stoppage = _overlaps(entered, left, red)
        if duration:
            events.append(PitEntered(entered, driver))
        events.append(PitExited(left, driver, duration, stoppage))
        new = tyres.get((driver, lap + 1)) or tyres.get((driver, lap))
        if new:
            events.append(_fitted(left, new))
        elif duration and not stoppage:
            # The tyre feed sometimes gives a stint the wrong first lap. The stop did happen, so
            # assume fresh tyres and admit that we don't know which.
            events.append(TyresFitted(left, driver, UNKNOWN_TYRE, 0, lap + 1))
    return events


def _rebuilt_stops(stints: list[dict], laps: list[LapCompleted], red: list[tuple[datetime, datetime]]) -> list[Event]:
    """Stops for races without a pit feed, rebuilt from the tyre data. Sending them at the end of
    the out-lap is late but safe."""
    lap_end = {(e.driver, e.lap): e.t for e in laps}
    events = []
    for s in stints:
        driver, first = s["driver_number"], s["lap_start"]
        known = lap_end.get((driver, first))
        if s["stint_number"] == 1 or known is None:
            continue
        stoppage = _overlaps(lap_end.get((driver, first - 1), known), known, red)
        events += [PitExited(known, driver, None, stoppage), _fitted(known, s)]
    return events


def _overlaps(begin: datetime, end: datetime, periods: list[tuple[datetime, datetime]]) -> bool:
    return any(begin < p_end and end > p_begin for p_begin, p_end in periods)


def _fitted(t: datetime, stint: dict) -> TyresFitted:
    """Never reads the stint's `lap_end`: it gives away when the next stop comes."""
    return TyresFitted(t, stint["driver_number"], stint["compound"] or UNKNOWN_TYRE,
                       stint["tyre_age_at_start"] or 0, stint["lap_start"])


def _gap(r: dict) -> GapUpdated:
    """Gaps are seconds, or text such as '+1 LAP'."""
    leader, ahead = r["gap_to_leader"], r["interval"]
    lapped = int(leader.strip("+").split()[0]) if isinstance(leader, str) else 0
    return GapUpdated(
        _time(r["date"]), r["driver_number"],
        None if isinstance(leader, str) else leader,
        None if isinstance(ahead, str) else ahead,
        lapped,
    )


def build_events(raw: dict) -> list[Event]:
    scheduled = _time(raw["sessions"][0]["date_start"])
    status = _track_status(raw["race_control"], scheduled)
    laps = _laps(raw["laps"])
    start = next((e.t for e in status if e.status == GREEN), scheduled)
    events: list[Event] = [*status, *laps, *_penalties(raw["race_control"])]
    events += [_fitted(start, s) for s in raw["stints"] if s["stint_number"] == 1]
    red = _red_periods(status)
    if scheduled >= PIT_FEED_FROM:
        events += _pit_feed_stops(raw["pit"], raw["stints"], red)
    else:
        events += _rebuilt_stops(raw["stints"], laps, red)
    events += [PositionChanged(_time(r["date"]), r["driver_number"], r["position"]) for r in raw["position"]]
    events += [_gap(r) for r in raw["intervals"]]
    events += [Weather(_time(r["date"]), r["air_temperature"], r["track_temperature"], bool(r["rainfall"]))
               for r in raw["weather"]]
    return sorted(events, key=sort_key)


class RecordedRace:
    """EventSource for a finished race."""

    def __init__(self, raw: dict):
        self.info = _race_info(raw)
        self._events = build_events(raw)

    @classmethod
    def load(cls, session_key: int) -> "RecordedRace":
        return cls(openf1.load_race(session_key))

    def __iter__(self) -> Iterator[Event]:
        return iter(self._events)
