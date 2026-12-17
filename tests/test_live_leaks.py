"""Nothing that happens after time T may change what the model sees at T.

The test takes a race, scrambles every raw fact from after T, and replays both versions up to T.
Deciding what counts as "after T" is done here straight from the raw rows, separately from the
adapter, so a mistake in the adapter's timing shows up as a difference.

Run with `python -m unittest`. The small made-up race always runs; downloaded races are added
when they are in data/openf1.
"""
import copy
import random
import unittest
from collections import defaultdict
from datetime import datetime, timedelta, timezone

from f1model.live import openf1
from f1model.live.adapter import RecordedRace
from f1model.live.state import RaceState

T0 = datetime(2026, 3, 1, 13, 0, tzinfo=timezone.utc)


def at(seconds: float) -> str:
    return (T0 + timedelta(seconds=seconds)).isoformat()


def made_up_race() -> dict:
    """Two cars, 6 laps of about 90 s. Car 1 pits at the end of lap 3, during which its time is
    missing from the feed; car 2 retires on lap 5. A virtual safety car runs in lap 2."""
    laps = []
    for car, pace, last in ((1, 90.0, 6), (2, 91.0, 5)):
        for n in range(1, last + 1):
            retired = car == 2 and n == 5
            laps.append({
                "driver_number": car, "lap_number": n, "date_start": at((n - 1) * pace),
                "lap_duration": None if retired or (car, n) == (1, 3) else pace,
                "is_pit_out_lap": (car, n) == (1, 4),
            })
    return {
        "sessions": [{"session_key": 1, "year": 2026, "circuit_short_name": "Sakhir", "date_start": at(0),
                      "date_end": at(7200)}],
        "drivers": [{"driver_number": c, "name_acronym": f"D{c}", "full_name": f"Driver {c}", "team_name": "T"}
                    for c in (1, 2)],
        "laps": laps,
        "intervals": [{"date": at(s), "driver_number": c, "gap_to_leader": 0.0 if c == 1 else s / 90,
                       "interval": 0.0 if c == 1 else s / 90} for s in range(5, 540, 5) for c in (1, 2)],
        "position": [{"date": at(-3000), "driver_number": 1, "position": 2},
                     {"date": at(-3000), "driver_number": 2, "position": 1},
                     {"date": at(90), "driver_number": 1, "position": 1},
                     {"date": at(90), "driver_number": 2, "position": 2}],
        "pit": [{"date": at(290), "driver_number": 1, "lap_number": 3, "lane_duration": 22.0}],
        "stints": [
            {"driver_number": 1, "stint_number": 1, "lap_start": 1, "lap_end": 3, "compound": "SOFT", "tyre_age_at_start": 2},
            {"driver_number": 1, "stint_number": 2, "lap_start": 4, "lap_end": 6, "compound": "HARD", "tyre_age_at_start": 0},
            {"driver_number": 2, "stint_number": 1, "lap_start": 1, "lap_end": 5, "compound": "HARD", "tyre_age_at_start": 0},
        ],
        "race_control": [{"date": at(0), "message": "SESSION STARTED", "flag": None},
                         {"date": at(100), "message": "VSC DEPLOYED", "flag": None},
                         {"date": at(150), "message": "TRACK CLEAR", "flag": "CLEAR"},
                         {"date": at(200), "message": "5 SECOND TIME PENALTY FOR CAR 1 (D1) - SPEEDING", "flag": None},
                         {"date": at(210), "message": "10 SECOND TIME PENALTY FOR CAR 2 (D2) - SPEEDING", "flag": None},
                         {"date": at(540), "message": "CHEQUERED FLAG", "flag": "CHEQUERED"}],
        "weather": [{"date": at(s), "air_temperature": 25.0, "track_temperature": 35.0, "rainfall": 0}
                    for s in range(0, 540, 60)],
        "session_result": [{"driver_number": 1, "position": 1, "number_of_laps": 6, "dnf": False},
                           {"driver_number": 2, "position": None, "number_of_laps": 4, "dnf": True}],
    }


def scramble_after(raw: dict, t: datetime, rng: random.Random) -> dict:
    """A copy of the race in which everything after `t` went differently."""
    raw = copy.deepcopy(raw)

    def when(s):
        return datetime.fromisoformat(s)

    def later() -> str:
        return (t + timedelta(seconds=rng.uniform(0.001, 5000))).isoformat()

    cars = [d["driver_number"] for d in raw["drivers"]]

    # Feeds with a timestamp: future rows are moved about and given other contents.
    for r in raw["position"]:
        if when(r["date"]) > t:
            r.update(date=later(), driver_number=rng.choice(cars), position=rng.randint(1, 20))
    for r in raw["intervals"]:
        if when(r["date"]) > t:
            r.update(date=later(), gap_to_leader=rng.choice([None, "+1 LAP", rng.uniform(0, 90)]), interval=None)
    for r in raw["weather"]:
        if when(r["date"]) > t:
            r.update(date=later(), rainfall=1, track_temperature=rng.uniform(10, 60))
    raw["race_control"] = [r for r in raw["race_control"] if when(r["date"]) <= t] + [
        {"date": later(), "message": m, "flag": None} for m in (
            "RED FLAG", "SAFETY CAR DEPLOYED", "CHEQUERED FLAG", f"10 SECOND TIME PENALTY FOR CAR {cars[0]} (X)")
    ]

    # Laps: not started yet -> gone. Started but unfinished -> other lap time, or none at all.
    # A lap is certainly over once the next one has started, whatever its own clock says.
    begun = {(r["driver_number"], r["lap_number"]) for r in raw["laps"]
             if r["date_start"] and when(r["date_start"]) <= t}
    started, unfinished = [], set()
    for r in raw["laps"]:
        if (r["driver_number"], r["lap_number"] + 1) in begun:
            started.append(r)
            continue
        if r["date_start"] and when(r["date_start"]) > t:
            unfinished.add((r["driver_number"], r["lap_number"]))
            continue
        if r["date_start"] and r["lap_duration"]:
            if when(r["date_start"]) + timedelta(seconds=r["lap_duration"]) > t:
                unfinished.add((r["driver_number"], r["lap_number"]))
                so_far = (t - when(r["date_start"])).total_seconds()
                r["lap_duration"] = rng.choice([None, so_far + rng.uniform(0.1, 60)])
        started.append(r)
    raw["laps"] = started

    # Pit stops: an entry before t stays, but nobody knows yet how long the stop takes.
    has_pit_feed = bool(raw["pit"])
    stops, left_pits = [], defaultdict(set)
    for r in raw["pit"]:
        left = when(r["date"])
        entered = left - timedelta(seconds=r["lane_duration"] or 0)
        if left <= t:
            left_pits[r["driver_number"]].add(r["lap_number"])
        elif entered <= t:
            extra = rng.uniform(0.1, 3000)
            r.update(date=(left + timedelta(seconds=extra)).isoformat(), lane_duration=r["lane_duration"] + extra)
        else:
            continue
        stops.append(r)
    raw["pit"] = stops

    # Tyres: a stint's end is always the future. Its tyres are too until the car has left the
    # pits or, in races without a pit feed, until the out-lap is finished.
    for s in raw["stints"]:
        s["lap_end"] = rng.randint(1, 99)
        car, first = s["driver_number"], s["lap_start"]
        known = {first, first - 1} & left_pits[car] if has_pit_feed else (car, first) not in unfinished
        if s["stint_number"] > 1 and not known:
            s.update(compound="SCRAMBLED", tyre_age_at_start=rng.randint(0, 30))
    raw["session_result"] = []
    return raw


def state_at(raw: dict, t: datetime):
    race = RecordedRace(raw)
    state = RaceState(race.info)
    for e in race:
        if e.t > t:
            break
        state.apply(e)
    return state.snapshot()


class LeakTest(unittest.TestCase):
    def check(self, raw: dict, samples: int) -> None:
        rng = random.Random(0)
        times = [datetime.fromisoformat(r["date_start"]) for r in raw["laps"] if r["date_start"]]
        # Random moments, plus moments just inside a pit stop, where leaks are most likely.
        span = (max(times) - min(times)).total_seconds()
        moments = [min(times) + timedelta(seconds=rng.uniform(1, span)) for _ in range(samples)]
        pits = rng.sample(raw["pit"], min(samples // 2, len(raw["pit"])))
        moments += [datetime.fromisoformat(r["date"]) - timedelta(seconds=1) for r in pits]
        for t in moments:
            with self.subTest(t=t.isoformat()):
                self.assertEqual(state_at(raw, t), state_at(scramble_after(raw, t, rng), t))

    def test_made_up_race(self):
        self.check(made_up_race(), samples=60)

    def test_downloaded_races(self):
        sessions = openf1.cached_sessions()
        if not sessions:
            self.skipTest("no races in data/openf1")
        # Abu Dhabi 2026, plus red flags, rain and a race without pit rows when available.
        chosen = [s for s in (11436, 9523, 9636, 7953) if s in sessions] or sessions[:1]
        for s in chosen:
            with self.subTest(session=s):
                self.check(openf1.load_race(s), samples=8)


if __name__ == "__main__":
    unittest.main()
