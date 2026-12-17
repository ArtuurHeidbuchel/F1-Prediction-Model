"""Dataset and models for the in-race predictions. Run with `python -m unittest`."""
import unittest

import numpy as np
import pandas as pd

from f1model import data
from f1model.live import openf1
from f1model.live.adapter import _race_info
from f1model.live.backtest import summarize, walk_forward
from f1model.live.dataset import TARGETS, find_results, match_drivers
from f1model.live.models import LogisticModel, PositionBaseline, XGBoostLiveModel


def made_up_rows(races=("2023-01", "2023-02", "2024-01"), cars=14, laps=8) -> pd.DataFrame:
    """Races in which the order shuffles a little every lap; the last car stops at half distance."""
    rng, rows = np.random.default_rng(1), []
    for race in races:
        pace = np.arange(cars) + rng.normal(0, 2, cars)
        total = np.zeros(cars)
        history = []
        for lap in range(laps + 1):
            total += pace * 0.3 + rng.normal(0, 1, cars) if lap else 0
            stopped = np.arange(cars) == cars - 1 if lap > laps // 2 else np.zeros(cars, bool)
            history.append((lap, np.lexsort((total, stopped)), total - total[~stopped].min(), stopped))
        final = {car: i + 1 for i, car in enumerate(history[-1][1])}
        for lap, order, gap, stopped in history:
            for rank, car in enumerate(order, 1):
                rows.append({
                    "race": race, "season": int(race[:4]), "circuit": "X", "session": 1, "lap": lap,
                    "left": 1 - lap / laps, "laps_left": laps - lap, "driver": car, "rank": rank,
                    "stopped": bool(stopped[car]), "gap": gap[car], "pace": rng.normal(), "tyre_age": 0.0,
                    "stops": 0.0, "owes_stop": lap < 4, "penalty": 5 if car == 3 else 0,
                    "neutralised": lap == 3, "prerace": float(car + 1), "position": final[car],
                    **{t: final[car] <= n for t, n in TARGETS.items()},
                })
    return pd.DataFrame(rows)


class ModelTest(unittest.TestCase):
    def setUp(self):
        self.rows = made_up_rows()
        self.train, self.test = (self.rows[self.rows["season"] == s] for s in (2023, 2024))

    def test_probabilities_are_consistent(self):
        for factory in (LogisticModel, XGBoostLiveModel):
            with self.subTest(model=factory.name):
                model = factory()
                model.fit(self.train)
                p = model.predict(self.test)
                sums = p.groupby(self.test["lap"]).sum()
                for target, places in TARGETS.items():
                    np.testing.assert_allclose(sums[target], places, atol=0.01)
                self.assertTrue((p["win"] <= p["podium"] + 1e-9).all())
                self.assertTrue((p["podium"] <= p["points"] + 1e-9).all())

    def test_a_lap_is_predicted_without_the_laps_after_it(self):
        for factory in (PositionBaseline, LogisticModel, XGBoostLiveModel):
            with self.subTest(model=factory.name):
                model = factory()
                model.fit(self.train)
                everything = model.predict(self.test)
                until_lap_4 = self.test[self.test["lap"] <= 4]
                pd.testing.assert_frame_equal(everything.loc[until_lap_4.index], model.predict(until_lap_4))

    def test_backtest_never_trains_on_the_future(self):
        rows = made_up_rows(("2023-01", "2024-01", "2024-02"))
        before = walk_forward(rows)
        changed = rows.copy()  # give the last race another outcome
        last = changed["race"] == "2024-02"
        changed.loc[last, list(TARGETS)] = ~changed.loc[last, list(TARGETS)]
        after = walk_forward(changed)
        columns = [f"p_{t}" for t in TARGETS]
        pd.testing.assert_frame_equal(before[columns], after[columns])

    def test_baseline_compared_with_itself_is_zero(self):
        summary = summarize(walk_forward(self.rows), n_boot=50)
        self.assertTrue((summary.loc[summary["model"] == "baseline", "vs_baseline"] == 0).all())


class DriverMatchTest(unittest.TestCase):
    def test_every_driver_matches_and_results_agree(self):
        sessions = openf1.cached_sessions()
        if not sessions or not data.RESULTS_CSV.exists():
            self.skipTest("needs downloaded races and Jolpica results")
        history = data.load_dataset(refresh=False)
        for session in sessions:
            with self.subTest(session=session):
                raw = openf1.load_race(session)
                info = _race_info(raw)
                results = find_results(info, history)
                ids = match_drivers(info, results)
                self.assertEqual(len(set(ids.values())), len(info.drivers))
                position = results.set_index("driver_id")["position"]
                for r in raw["session_result"]:
                    if r["position"]:  # None for cars that were not classified
                        self.assertEqual(position[ids[r["driver_number"]]], r["position"])


if __name__ == "__main__":
    unittest.main()
