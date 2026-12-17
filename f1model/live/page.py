"""Write a replay as one self-contained HTML page: no server, no external files."""
import json
import re
from datetime import datetime
from pathlib import Path

from .. import config
from .adapter import RecordedRace
from .events import GREEN, EventSource, TrackStatus
from .state import RaceState, Snapshot

TEMPLATE = Path(__file__).with_name("replay.html")
PAGES_DIR = config.DATA_DIR / "replays"


def _frame(snap: Snapshot) -> dict:
    return {
        "lap": snap.lap, "time": f"{snap.t:%H:%M:%S}", "status": snap.track_status,
        "rain": snap.raining, "track": snap.track_temp, "air": snap.air_temp,
        # One row per car, in running order. The names are listed in "columns" below.
        "cars": [[c.driver, c.gap_to_leader, c.gap_to_ahead, c.laps_down, c.last_lap, c.compound,
                  c.tyre_age, c.stops, int(c.in_pit), int(c.stopped)] for c in snap.cars],
    }


COLUMNS = ["driver", "gap", "ahead", "lapsDown", "last", "tyre", "age", "stops", "pit", "stopped"]


def replay_data(source: EventSource) -> dict:
    """Everything the page shows: frame 0 is the grid, frame n the moment the leader finished lap n."""
    info, state = source.info, RaceState(source.info)
    frames, times, statuses = [], [], []
    for event in source:
        if statuses and not frames and event.t > statuses[0][0]:
            frames.append(_frame(state.snapshot()))  # the grid, with everything known at lights out
            times.append(statuses[0][0])
        lap = state.leader_lap
        state.apply(event)
        if isinstance(event, TrackStatus) and (statuses or event.status == GREEN):
            statuses.append((event.t, event.status))
        if state.leader_lap > lap and frames:
            frames.append(_frame(state.snapshot()))
            times.append(event.t)

    missing = sorted(set(range(state.leader_lap + 1)) - {f["lap"] for f in frames})
    if missing:
        raise ValueError(f"The data for {info.circuit} {info.year} has no lap times for {len(missing)} laps "
                         f"({missing[0]} to {missing[-1]}), so the page can't be drawn. Use --text instead.")

    def as_lap(t: datetime) -> float:
        """A moment as a point on the lap axis, e.g. 12.5 = halfway through lap 13."""
        for i in range(1, len(times)):
            if t < times[i]:
                return round(i - 1 + max(0.0, (t - times[i - 1]) / (times[i] - times[i - 1])), 2)
        return float(len(times) - 1)

    periods = [
        {"status": status, "from": as_lap(t), "to": as_lap(end)}
        for (t, status), (end, _) in zip(statuses, statuses[1:]) if status in ("SC", "VSC", "RED")
    ]
    return {
        "circuit": info.circuit, "year": info.year, "scheduledLaps": info.scheduled_laps,
        "drivers": {d.number: {"code": d.code, "name": d.name, "team": d.team} for d in info.drivers.values()},
        "columns": COLUMNS, "frames": frames, "periods": periods,
    }


def write_page(session_key: int) -> Path:
    race = RecordedRace.load(session_key)
    # "<" is escaped so that no text in the data can close the script tag it sits in.
    data = json.dumps(replay_data(race), separators=(",", ":"), ensure_ascii=False).replace("<", "\\u003c")
    slug = re.sub(r"[^a-z0-9]+", "-", race.info.circuit.lower()).strip("-")
    path = PAGES_DIR / f"{race.info.year}-{slug}.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(TEMPLATE.read_text(encoding="utf-8").replace("__REPLAY_DATA__", data), encoding="utf-8")
    return path
