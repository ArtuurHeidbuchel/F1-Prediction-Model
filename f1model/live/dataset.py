"""One row per car per lap: what was known at that moment, plus how the race ended."""
import unicodedata

import pandas as pd

from ..features import add_features
from ..models import XGBoostModel
from . import openf1
from .adapter import RecordedRace
from .events import RaceInfo
from .replay import snapshots
from .state import Snapshot

TARGETS = {"win": 1, "podium": 3, "points": 10}  # name -> best N places
FIRST_SEASON = 2023  # OpenF1 starts here
DRY = {"SOFT", "MEDIUM", "HARD"}


def _plain(name: str) -> str:
    return unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()


def match_drivers(info: RaceInfo, results: pd.DataFrame) -> dict[int, str]:
    """Car number -> Jolpica driver_id, by surname within this race. Car numbers themselves are
    no use: they change hands between seasons."""
    by_surname = {_plain(n).split()[-1]: d for n, d in zip(results["driver_name"], results["driver_id"])}
    matches = {}
    for number, driver in info.drivers.items():
        found = {by_surname[w] for w in _plain(driver.name).split() if w in by_surname}
        if len(found) != 1:
            raise ValueError(f"{info.circuit} {info.year}: no unique match for {driver.name}")
        matches[number] = found.pop()
    return matches


def find_results(info: RaceInfo, history: pd.DataFrame) -> pd.DataFrame:
    """This race's rows in the Jolpica data. Night races can be a day apart because of time zones."""
    days = (pd.to_datetime(history["date"]) - pd.Timestamp(info.start.date())).abs().dt.days
    found = history[days <= 1]
    if found.empty:
        raise ValueError(f"{info.circuit} {info.year} is not in the Jolpica results")
    return found


def prerace_scores(history: pd.DataFrame) -> pd.Series:
    """The existing pre-race model's score (about the finishing position it expects) for every race
    since FIRST_SEASON, each from a model trained only on earlier races. Same walk as backtest.py."""
    df = add_features(history)
    scores = []
    for idx in sorted(df.loc[df["season"] >= FIRST_SEASON, "race_idx"].unique()):
        race = df[df["race_idx"] == idx]
        model = XGBoostModel.from_config()
        model.fit(df[df["race_idx"] < idx])
        scores.append(pd.Series(model.predict(race), index=pd.MultiIndex.from_frame(
            race[["season", "round", "driver_id"]])))
    return pd.concat(scores).astype(float)


def snapshot_rows(snap: Snapshot, info: RaceInfo, prerace: dict[int, float]) -> list[dict]:
    """The cars in one snapshot. Uses nothing but the snapshot and pre-race knowledge, so it
    works the same for a live race."""
    running = [c for c in snap.cars if not c.stopped]
    paces = pd.Series([c.pace for c in running], dtype=float)
    field_pace = paces.median()
    typical_age = pd.Series([c.tyre_age for c in running], dtype=float).median()
    typical_stops = pd.Series([c.stops for c in running], dtype=float).median()
    default = pd.Series(list(prerace.values()), dtype=float).median()

    rows, gap = [], 0.0
    for rank, c in enumerate(snap.cars, 1):
        if c.laps_down:
            known = c.laps_down * (field_pace if pd.notna(field_pace) else 90.0)
        else:
            known = c.gap_to_leader if c.gap_to_leader is not None else gap
        gap = max(gap, known) if snap.lap and rank > 1 else 0.0  # never less than the car ahead
        rows.append({
            "lap": snap.lap, "left": snap.laps_left / info.scheduled_laps, "laps_left": snap.laps_left,
            "driver": c.driver, "code": c.code, "rank": rank, "stopped": c.stopped, "gap": gap,
            "pace": c.pace - field_pace if c.pace and pd.notna(field_pace) else 0.0,
            "tyre_age": c.tyre_age - typical_age if running else 0.0,
            "stops": c.stops - typical_stops if running else 0.0,
            # A dry race requires two different dry compounds.
            "owes_stop": len(c.compounds) < 2 and set(c.compounds) <= DRY,
            "penalty": c.penalty,
            "neutralised": snap.track_status in ("SC", "VSC", "RED"),
            "prerace": prerace.get(c.driver, default),
        })
    return rows


def race_rows(race: RecordedRace, history: pd.DataFrame, scores: pd.Series) -> pd.DataFrame:
    results = find_results(race.info, history)
    ids = match_drivers(race.info, results)
    season, rnd = int(results["season"].iloc[0]), int(results["round"].iloc[0])
    prerace = {n: scores[season, rnd, d] for n, d in ids.items()}
    rows = pd.DataFrame(
        row for snap in snapshots(race, grid=True) for row in snapshot_rows(snap, race.info, prerace))
    official = results.set_index("driver_id")["position"]
    rows["position"] = rows["driver"].map({n: official[d] for n, d in ids.items()})
    for target, places in TARGETS.items():
        rows[target] = rows["position"] <= places
    rows.insert(0, "race", f"{season}-{rnd:02d}")  # sorts in time order
    rows.insert(1, "season", season)
    rows.insert(2, "circuit", race.info.circuit)
    rows.insert(3, "session", race.info.session_key)
    return rows


def build_dataset(history: pd.DataFrame, sessions: list[int] | None = None) -> pd.DataFrame:
    """All downloaded races, oldest first. History is the output of data.load_dataset."""
    scores = prerace_scores(history)
    frames = [race_rows(RecordedRace.load(s), history, scores) for s in sessions or openf1.cached_sessions()]
    return pd.concat(frames, ignore_index=True).sort_values(["race", "lap", "rank"], ignore_index=True)
