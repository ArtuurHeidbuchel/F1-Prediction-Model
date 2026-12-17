"""The visual replay page. Run with `python -m unittest`."""
import json
import unittest

from f1model.live.adapter import RecordedRace
from f1model.live.page import TEMPLATE, replay_data

from .test_live_leaks import made_up_race


class ReplayPageTest(unittest.TestCase):
    def setUp(self):
        self.data = replay_data(RecordedRace(made_up_race()))

    def test_one_frame_for_the_grid_and_each_lap(self):
        self.assertEqual([f["lap"] for f in self.data["frames"]], [0, 1, 2, 3, 4, 5, 6])
        grid = [dict(zip(self.data["columns"], car)) for car in self.data["frames"][0]["cars"]]
        self.assertEqual([(c["driver"], c["tyre"]) for c in grid], [(2, "HARD"), (1, "SOFT")])

    def test_safety_car_periods_are_placed_on_the_lap_axis(self):
        # From 100 s to 150 s in a race with 90 s laps.
        self.assertEqual(self.data["periods"], [{"status": "VSC", "from": 1.11, "to": 1.67}])

    def test_data_is_valid_json_and_fits_the_template(self):
        json.dumps(self.data, allow_nan=False)
        self.assertEqual(TEMPLATE.read_text(encoding="utf-8").count("__REPLAY_DATA__"), 1)


if __name__ == "__main__":
    unittest.main()
