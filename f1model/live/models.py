"""Win, podium and points probabilities from the state of the race after a lap.

Every model has fit(train) and predict(rows), on rows from dataset.py; predict returns one
probability per target. Rows of one race are near copies of each other, so each race gets the
same total weight however many laps it has.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .dataset import TARGETS

EPS = 1e-4  # never claim certainty: one wrong 0 would cost infinite log loss
PIT_LOSS = 22.0  # rough time lost by a pit stop, in seconds
FAR = 400.0  # cap on gaps, in seconds


class PositionBaseline:
    """How often did a car in this position, in this tenth of the race, end up there? Rare
    combinations are pulled towards the average for the position. Stopped cars are one group."""
    name = "baseline"
    PRIOR = 20  # car-laps' worth of trust in that average

    @staticmethod
    def _keys(rows: pd.DataFrame) -> pd.MultiIndex:
        position = rows["rank"].where(~rows["stopped"], 0)
        tenth = ((1 - rows["left"]) * 10).astype(int).clip(upper=9)
        return pd.MultiIndex.from_arrays([position, tenth], names=["position", "tenth"])

    def fit(self, train: pd.DataFrame) -> None:
        self._rates = {}
        for target, places in TARGETS.items():
            y = pd.Series(train[target].to_numpy(dtype=float), index=self._keys(train))
            by_position = y.groupby("position").agg(["sum", "size"])
            average = (by_position["sum"] + 0.5 * places / 20) / (by_position["size"] + 0.5)
            cells = y.groupby(["position", "tenth"]).agg(["sum", "size"])
            prior = average.reindex(cells.index.get_level_values("position")).to_numpy()
            self._rates[target] = average, (cells["sum"] + self.PRIOR * prior) / (cells["size"] + self.PRIOR)

    def predict(self, rows: pd.DataFrame) -> pd.DataFrame:
        keys, out = self._keys(rows), {}
        for target, (average, rates) in self._rates.items():
            fallback = average.reindex(keys.get_level_values("position")).fillna(EPS).to_numpy()
            p = rates.reindex(keys).to_numpy()
            out[target] = np.where(np.isnan(p), fallback, p).clip(EPS, 1 - EPS)
        return pd.DataFrame(out, index=rows.index)


def _laps(rows: pd.DataFrame) -> list[np.ndarray]:
    """Row numbers of each lap of each race."""
    return list(rows.reset_index(drop=True).groupby(["race", "lap"], sort=False).indices.values())


def _margin(gaps: np.ndarray, laps: list[np.ndarray], places: int) -> np.ndarray:
    """Seconds between a car and the cut for the best N places: positive inside it (the lead over
    the first car outside), negative outside (the deficit to the last car inside)."""
    out = np.empty(len(gaps))
    for lap in laps:
        g = gaps[lap]
        ranked = np.sort(g)
        n = min(places, len(g) - 1)
        out[lap] = np.where(g <= ranked[n - 1], ranked[n] - g, ranked[n - 1] - g)
    return out.clip(-FAR, FAR)


def features(rows: pd.DataFrame, places: int) -> pd.DataFrame:
    """Inputs for one target. `x:left` is x times the share of the race left, so an input can
    matter more early on (such as the pre-race prediction) or towards the end."""
    laps, left = _laps(rows), rows["left"]
    gone = rows["stopped"]
    adjusted = rows["gap"] + rows["penalty"] + PIT_LOSS * rows["owes_stop"]
    # A lead is worth more with fewer laps to go. Uncertainty grows roughly with the square root
    # of the laps left; arcsinh keeps huge gaps from dominating.
    scale = np.sqrt(rows["laps_left"] + 1)
    margin = np.arcsinh(_margin(rows["gap"].clip(upper=FAR).where(~gone, 9999).to_numpy(), laps, places) / scale)
    margin_adj_s = _margin(adjusted.clip(upper=FAR).where(~gone, 9999).to_numpy(), laps, places)
    margin_adj = np.arcsinh(margin_adj_s / scale)

    x = pd.DataFrame({
        "position": np.log(rows["rank"]) - np.log(places + 0.5),
        "prerace": rows["prerace"] - places,
        "margin": margin,
        "margin_adjusted": margin_adj,  # as if penalties and the compulsory stop were already taken
        "inside_adjusted": (margin_adj_s > 0).astype(float),
        "pace": rows["pace"].clip(-2, 2),
        "tyre_age": rows["tyre_age"].clip(-25, 25) / 10,
        "stops": rows["stops"].clip(-2, 2),
        "owes_stop": rows["owes_stop"].astype(float),
    }, index=rows.index)
    x = pd.concat([x, x.mul(left, axis=0).add_suffix(":left")], axis=1)
    x["left"] = left
    x["penalty"] = rows["penalty"].clip(upper=10) / 5
    x["margin_adjusted:neutralised"] = margin_adj * rows["neutralised"]
    return x


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-z))


def _rescale(p: np.ndarray, at_least: np.ndarray, total: float) -> np.ndarray:
    """Shift all log-odds by the same amount until the probabilities add up to `total`, without
    letting any drop below `at_least`. Found by bisection."""
    z, low, high = np.log(p / (1 - p)), -30.0, 30.0
    for _ in range(60):
        shift = (low + high) / 2
        if np.maximum(_sigmoid(z + shift), at_least).sum() > total:
            high = shift
        else:
            low = shift
    return np.maximum(_sigmoid(z + shift), at_least)


def make_consistent(raw: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """Per lap: 1 winner, 3 podium and 10 points places, and win <= podium <= points."""
    out = raw.clip(1e-6, 1 - 1e-6).to_numpy(copy=True)
    stopped = rows["stopped"].to_numpy()
    for lap in _laps(rows):
        running, gone = lap[~stopped[lap]], lap[stopped[lap]]
        lower = np.zeros(len(running))
        for i, places in enumerate(TARGETS.values()):
            total = min(places - out[gone, i].sum(), len(running))
            lower = out[running, i] = _rescale(out[running, i], lower, total)
    return pd.DataFrame(out, index=raw.index, columns=raw.columns).clip(EPS, 1 - EPS)


class _PerTarget:
    """One classifier per target for running cars, one small learned rate for stopped ones."""

    def _classifier(self):
        raise NotImplementedError

    def _fit_one(self, x: pd.DataFrame, y: pd.Series, weight: np.ndarray):
        return self._classifier().fit(x, y, sample_weight=weight)

    def fit(self, train: pd.DataFrame) -> None:
        self.classifiers, self._stopped = {}, {}
        running = ~train["stopped"]
        laps = train["race"].map(train.groupby("race")["lap"].nunique())
        weight = (1 / laps)[running].to_numpy()  # a race weighs as much as its number of cars
        for target, places in TARGETS.items():
            x = features(train, places)[running]
            self.classifiers[target] = self._fit_one(x, train.loc[running, target], weight)
            gone = train.loc[~running, target]
            self._stopped[target] = (gone.sum() + places / 20) / (len(gone) + 1)

    def predict(self, rows: pd.DataFrame) -> pd.DataFrame:
        raw = pd.DataFrame({
            target: np.where(rows["stopped"], self._stopped[target],
                             self.classifiers[target].predict_proba(features(rows, places))[:, 1].astype(float))
            for target, places in TARGETS.items()
        }, index=rows.index)
        return make_consistent(raw, rows)


class LogisticModel(_PerTarget):
    """The main model: log-odds are a weighted sum of the inputs, so every weight can be read."""
    name = "logistic"

    def _classifier(self):
        return make_pipeline(StandardScaler(), LogisticRegression(alpha=1 / 0.3, max_iter=1000))

    def _fit_one(self, x, y, weight):
        return self._classifier().fit(x, y, logisticregression__sample_weight=weight)

    def weights(self) -> pd.DataFrame:
        """Change in log-odds when an input goes up by one standard deviation."""
        return pd.DataFrame({t: pd.Series(c[-1].coef_[0], index=c[0].feature_names_in_)
                             for t, c in self.classifiers.items()})


class XGBoostLiveModel(_PerTarget):
    """The challenger: same inputs, but free to find its own interactions."""
    name = "xgboost"

    def _classifier(self):
        return XGBClassifier(n_estimators=150, max_depth=2, learning_rate=0.05, min_child_weight=0.2,
                             subsample=0.5, colsample_bytree=0.6, reg_lambda=5, random_state=42)


def get_live_models() -> list:
    return [PositionBaseline, LogisticModel, XGBoostLiveModel]
