"""Write a replay as one self-contained HTML page: no server, no external files."""
import json
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

from .. import config
from .adapter import RecordedRace
from .events import EventSource, TrackStatus
from .replay import snapshots
from .state import RaceState, Snapshot

TEMPLATE = Path(__file__).with_name("replay.html")
PAGES_DIR = config.DATA_DIR / "replays"
PREDICTIONS = config.DATA_DIR / "live_predictions.csv.gz"  # written by live-backtest
PAGE_MODEL = "logistic"


COLUMNS = ["driver", "gap", "ahead", "lapsDown", "last", "tyre", "age", "stops", "pit", "stopped", "penalty",
           "win", "podium", "points"]


def load_predictions(session_key: int) -> dict[tuple[int, int], list[float]]:
    """(lap, car number) -> win, podium and points probability, as written by live-backtest. Each
    race was predicted by a model trained on earlier races only. Empty if there are none."""
    if not PREDICTIONS.exists():
        return {}
    p = pd.read_csv(PREDICTIONS)
    p = p[(p["session"] == session_key) & (p["model"] == PAGE_MODEL)]
    return {(lap, car): list(chances) for lap, car, *chances in
            p[["lap", "driver", "p_win", "p_podium", "p_points"]].itertuples(index=False)}


def _frame(snap: Snapshot, chances: dict) -> dict:
    return {
        "lap": snap.lap, "time": f"{snap.t:%H:%M:%S}", "status": snap.track_status,
        "rain": snap.raining, "track": snap.track_temp, "air": snap.air_temp,
        # One row per car, in running order, with the values named in COLUMNS.
        "cars": [[c.driver, c.gap_to_leader, c.gap_to_ahead, c.laps_down, c.last_lap, c.compound,
                  c.tyre_age, c.stops, int(c.in_pit), int(c.stopped), c.penalty,
                  *chances.get((snap.lap, c.driver), [None] * 3)] for c in snap.cars],
    }


def replay_data(source: EventSource, chances: dict | None = None) -> dict:
    """Everything the page shows: frame 0 is the grid, frame n the moment the leader finished lap n."""
    info, state = source.info, RaceState(source.info)
    snaps = list(snapshots(source, state, grid=True))
    times = [s.t for s in snaps]
    frames = [_frame(s, chances or {}) for s in snaps]
    statuses = [(e.t, e.status) for e in source if isinstance(e, TrackStatus) and e.t >= times[0]]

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
        "columns": COLUMNS, "frames": frames, "periods": periods, "hasChances": bool(chances),
    }


def write_page(session_key: int) -> Path:
    race = RecordedRace.load(session_key)
    # "<" is escaped so that no text in the data can close the script tag it sits in.
    data = json.dumps(replay_data(race, load_predictions(session_key)), separators=(",", ":"), ensure_ascii=False).replace("<", "\\u003c")
    slug = re.sub(r"[^a-z0-9]+", "-", race.info.circuit.lower()).strip("-")
    path = PAGES_DIR / f"{race.info.year}-{slug}.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(TEMPLATE.read_text(encoding="utf-8").replace("__REPLAY_DATA__", data), encoding="utf-8")
    return path
