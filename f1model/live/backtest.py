"""Walk forward through the races, score every model after every lap, write output/live_*.csv.

The inputs and settings of the models were chosen on the 2024 races only. 2025 and later were not
looked at until those choices were final, so the "held out" scope is the fairest number.
"""
import numpy as np
import pandas as pd

from .. import config, data
from ..io_utils import write_csv
from .dataset import TARGETS, build_dataset
from .models import LogisticModel, get_live_models
from .page import PREDICTIONS

FIRST_TEST_SEASON = 2024  # 2023 is only used for training
HELD_OUT_FROM = 2025
STAGES = [("first third", 0, 1 / 3), ("middle third", 1 / 3, 2 / 3), ("last third", 2 / 3, 1.01)]


def walk_forward(rows: pd.DataFrame) -> pd.DataFrame:
    """Predictions for every race from FIRST_TEST_SEASON, by models refitted on the races before it."""
    out = []
    for race in sorted(rows.loc[rows["season"] >= FIRST_TEST_SEASON, "race"].unique()):
        train, test = rows[rows["race"] < race], rows[rows["race"] == race]
        for factory in get_live_models():
            model = factory()
            model.fit(train)
            out.append(pd.concat([test, model.predict(test).add_prefix("p_")], axis=1).assign(model=model.name))
        print(f"  {race} {test['circuit'].iloc[0]}")
    return pd.concat(out, ignore_index=True)


def log_loss(y: pd.Series, p: pd.Series) -> pd.Series:
    return -np.log(np.where(y, p, 1 - p))


def race_losses(preds: pd.DataFrame) -> pd.DataFrame:
    """Mean log loss per race, model and target. The grid (lap 0) doesn't count."""
    preds = preds[preds["lap"] > 0]
    losses = pd.DataFrame({t: log_loss(preds[t], preds[f"p_{t}"]) for t in TARGETS}, index=preds.index)
    return losses.groupby([preds["model"], preds["race"], preds["season"]]).mean().reset_index()


def scopes(preds: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    done = 1 - preds["left"]
    return [
        ("all", preds),
        (f"held out ({HELD_OUT_FROM} on)", preds[preds["season"] >= HELD_OUT_FROM]),
        *((str(s), preds[preds["season"] == s]) for s in sorted(preds["season"].unique())),
        *((name, preds[(done >= lo) & (done < hi)]) for name, lo, hi in STAGES),
    ]


def summarize(preds: pd.DataFrame, n_boot: int = 5000) -> pd.DataFrame:
    """Log loss per model, and the difference from the baseline with a 95% interval. Whole races
    are resampled, because the laps of one race are not independent."""
    out = []
    for scope, sub in scopes(preds):
        losses = race_losses(sub)
        for target in TARGETS:
            wide = losses.pivot(index="race", columns="model", values=target)
            pick = np.random.default_rng(0).integers(len(wide), size=(n_boot, len(wide)))
            for model in wide:
                diff = (wide[model] - wide["baseline"]).to_numpy()
                low, high = np.percentile(diff[pick].mean(axis=1), [2.5, 97.5])
                out.append({
                    "scope": scope, "target": target, "model": model, "races": len(wide),
                    "log_loss": round(wide[model].mean(), 4), "vs_baseline": round(diff.mean(), 4),
                    "ci_low": round(low, 4), "ci_high": round(high, 4),
                    "races_better": int((diff < 0).sum()),
                })
    return pd.DataFrame(out)


def calibration(preds: pd.DataFrame) -> pd.DataFrame:
    """When a model says 70%, does it happen 70% of the time? Per bin of predicted probability."""
    edges = [0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1]
    preds, out = preds[preds["lap"] > 0], []
    for target in TARGETS:
        bins = pd.cut(preds[f"p_{target}"], edges)
        for (model, b), g in preds.groupby(["model", bins], observed=True):
            out.append({"target": target, "model": model, "from": b.left, "to": b.right,
                        "predicted": round(g[f"p_{target}"].mean(), 4), "observed": round(g[target].mean(), 4),
                        "car_laps": len(g), "races": g["race"].nunique()})
    return pd.DataFrame(out)


def run_live_backtest(no_fetch: bool = False) -> None:
    print("Loading data...")
    rows = build_dataset(data.load_dataset(refresh=not no_fetch))
    print(f"{rows['race'].nunique()} races, {len(rows)} rows. Walking forward...")
    preds = walk_forward(rows)

    summary = summarize(preds)
    write_csv(summary, config.OUTPUT_DIR / "live_backtest_summary.csv")
    write_csv(calibration(preds), config.OUTPUT_DIR / "live_calibration.csv")
    final = LogisticModel()
    final.fit(rows)
    write_csv(final.weights().round(3).rename_axis("input").reset_index(), config.OUTPUT_DIR / "live_weights.csv")
    keep = ["session", "race", "lap", "driver", "model", *TARGETS, *(f"p_{t}" for t in TARGETS)]
    preds[keep].round(5).to_csv(PREDICTIONS, index=False)
    print(summary[summary["scope"].isin(["all", f"held out ({HELD_OUT_FROM} on)"])].to_string(index=False))
