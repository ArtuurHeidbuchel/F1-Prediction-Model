"""Does the replay rebuild the race that really happened? Run with `python -m unittest`."""
import unittest
from datetime import timedelta

from f1model.live import openf1
from f1model.live.adapter import RecordedRace
from f1model.live.events import LapCompleted, PitEntered, PitExited
from f1model.live.replay import snapshots
from f1model.live.state import RaceState

from .test_live_leaks import T0, made_up_race


def replay(raw: dict):
    race = RecordedRace(raw)
    state = RaceState(race.info)
    return race, list(snapshots(race, state)), state.snapshot()


class MadeUpRaceTest(unittest.TestCase):
    def setUp(self):
        self.race, self.snaps, self.final = replay(made_up_race())

    def car(self, snap, number):
        return next(c for c in snap.cars if c.driver == number)

    def test_one_snapshot_per_lap(self):
        self.assertEqual([s.lap for s in self.snaps], [1, 2, 3, 4, 5, 6])
        self.assertEqual(self.snaps[0].laps_left, 56)  # scheduled distance, not laps driven

    def test_lap_without_a_time_ends_when_the_next_one_starts(self):
        lap3 = next(e for e in self.race if isinstance(e, LapCompleted) and (e.driver, e.lap) == (1, 3))
        self.assertIsNone(lap3.lap_time)
        self.assertEqual(lap3.t, T0 + timedelta(seconds=270))

    def test_first_lap_stamped_with_the_restart_time(self):
        raw = made_up_race()
        raw["laps"][0]["date_start"] = (T0 + timedelta(seconds=2000)).isoformat()
        lap1 = next(e for e in RecordedRace(raw) if isinstance(e, LapCompleted) and (e.driver, e.lap) == (1, 1))
        self.assertEqual((lap1.t, lap1.lap_time), (T0 + timedelta(seconds=90), 90.0))

    def test_pit_stop_duration_only_known_at_the_exit(self):
        entry = next(e for e in self.race if isinstance(e, PitEntered))
        leave = next(e for e in self.race if isinstance(e, PitExited))
        self.assertEqual((entry.t, leave.t), (T0 + timedelta(seconds=268), T0 + timedelta(seconds=290)))
        self.assertFalse(hasattr(entry, "duration"))
        self.assertTrue(self.car(self.snaps[2], 1).in_pit)  # lap 3 ends in the pit lane

    def test_tyres(self):
        before, after = self.car(self.snaps[2], 1), self.car(self.snaps[4], 1)
        self.assertEqual((before.compound, before.tyre_age, before.stops), ("SOFT", 5, 0))
        self.assertEqual((after.compound, after.tyre_age, after.stops), ("HARD", 2, 1))

    def test_penalty_is_served_at_the_next_stop(self):
        self.assertEqual([self.car(s, 1).penalty for s in self.snaps], [0, 0, 5, 0, 0, 0])
        self.assertEqual([self.car(s, 2).penalty for s in self.snaps], [0, 0, 10, 10, 10, 10])

    def test_pace_ignores_disturbed_laps(self):
        # Lap 1 is a standing start, lap 2 has a VSC, lap 3 no time, lap 4 starts in the pits.
        self.assertEqual([self.car(s, 1).pace for s in self.snaps], [None, None, None, None, 90.0, 90.0])

    def test_track_status(self):
        self.assertEqual([s.track_status for s in self.snaps[:2]], ["GREEN", "GREEN"])
        state = RaceState(self.race.info)
        for e in self.race:
            if e.t > T0 + timedelta(seconds=120):
                break
            state.apply(e)
        self.assertEqual(state.track_status, "VSC")

    def test_retirement_is_noticed(self):
        self.assertFalse(self.car(self.snaps[4], 2).stopped)  # overdue, but not by enough yet
        self.assertTrue(self.car(self.snaps[5], 2).stopped)


# Laps that OpenF1 has no rows for, per session. The replay skips them.
KNOWN_GAPS = {10033: range(1, 24)}  # Miami 2025


class DownloadedRacesTest(unittest.TestCase):
    """Compares the end of every downloaded race with the official result."""

    def test_matches_official_result(self):
        sessions = openf1.cached_sessions()
        if not sessions:
            self.skipTest("no races in data/openf1")
        for session in sessions:
            with self.subTest(session=session):
                self.compare(openf1.load_race(session))

    def compare(self, raw: dict) -> None:
        race, snaps, final = replay(raw)
        official = {r["driver_number"]: r for r in raw["session_result"]}
        cars = {c.driver: c for c in final.cars}
        self.assertEqual([s.lap for s in snaps],
                         [n for n in range(1, final.lap + 1) if n not in KNOWN_GAPS.get(race.info.session_key, ())])

        # The stewards can change the result afterwards. A difference is only accepted if there is
        # evidence of that: an official gap that is larger than the gap on the road or, for lapped
        # cars (whose official gap is just "+1 LAP"), a message from race control.
        crossed = {(e.driver, e.lap): e.t for e in race if isinstance(e, LapCompleted)}
        ranked = sorted((n for n in official if official[n]["position"]), key=lambda n: official[n]["position"])
        winner = ranked[0]

        def in_stewards_messages(n: int) -> bool:
            return any(f"({cars[n].code})" in r["message"] and
                       ("PENALTY FOR" in r["message"] or "AFTER THE RACE" in r["message"])
                       for r in raw["race_control"])

        def penalised(n: int) -> bool:
            gap = official[n]["gap_to_leader"]
            if isinstance(gap, str) or gap is None:
                return in_stewards_messages(n)
            road_gap = crossed[n, cars[n].laps_done] - crossed[winner, cars[winner].laps_done]
            return gap - road_gap.total_seconds() > 4

        for n, r in official.items():
            if r["number_of_laps"] is not None and cars[n].laps_done != r["number_of_laps"]:  # None = disqualified
                self.assertTrue(in_stewards_messages(n), (
                    f"{cars[n].code}: {cars[n].laps_done} laps, officially {r['number_of_laps']}"))
        for i, ahead in enumerate(ranked):
            for behind in ranked[i + 1:]:
                if cars[ahead].position > cars[behind].position:
                    # The position feed already includes penalties, so one that was withdrawn after
                    # the race shows up the other way round (Antonelli, Melbourne 2025).
                    withdrawn = in_stewards_messages(ahead) and (
                        crossed[ahead, cars[ahead].laps_done] < crossed[behind, cars[behind].laps_done])
                    self.assertTrue(penalised(behind) or withdrawn, (
                        f"{cars[ahead].code} is officially ahead of {cars[behind].code}, not on the road"))


if __name__ == "__main__":
    unittest.main()
