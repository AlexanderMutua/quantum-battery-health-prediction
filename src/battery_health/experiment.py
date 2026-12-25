"""Train on one battery, test on the other, in both directions."""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from battery_health.data import FEATURES, download, load_battery
from battery_health.models import DETERMINISTIC, MODELS


def evaluate(batteries, seeds=10, models=MODELS):
    """Return one score row per direction, model and seed, plus test predictions."""
    scores, predictions = [], []
    for train_name, test_name in [tuple(batteries), tuple(batteries)[::-1]]:
        train, test = batteries[train_name], batteries[test_name]
        for name, build in models.items():
            for seed in range(1 if name in DETERMINISTIC else seeds):
                model = build(seed).fit(train[FEATURES].to_numpy(), train["soh"].to_numpy())
                predicted = model.predict(test[FEATURES].to_numpy())
                scores.append({
                    "train": train_name, "test": test_name, "model": name, "seed": seed,
                    "rmse": mean_squared_error(test["soh"], predicted) ** 0.5,
                    "mae": mean_absolute_error(test["soh"], predicted),
                    "r2": r2_score(test["soh"], predicted),
                })
                predictions.append(pd.DataFrame({
                    "test": test_name, "model": name, "seed": seed,
                    "cycle": test["cycle"], "soh": test["soh"], "predicted": predicted,
                }))
            print(f"{train_name} -> {test_name}: {name} done", flush=True)
    return pd.DataFrame(scores), pd.concat(predictions, ignore_index=True)


def summarise(scores):
    grouped = scores.groupby(["train", "test", "model"], sort=False)
    table = grouped[["rmse", "mae", "r2"]].agg(["mean", "std"])
    table.columns = ["_".join(c) for c in table.columns]
    return table.fillna(0).reset_index()


def leakage_table(batteries):
    """Correlation of each quantity with capacity, to show what must be excluded."""
    columns = ["time_under_load", *FEATURES]
    return pd.DataFrame({
        name: frame[columns].corrwith(frame["capacity"]) for name, frame in batteries.items()
    })


def plot(predictions, path):
    shown = ["Ridge regression", "Small neural network", "VQNN"]
    tests = predictions["test"].unique()
    fig, axes = plt.subplots(1, len(tests), figsize=(11, 4.2), sharey=True)
    for ax, test in zip(axes, tests):
        part = predictions[predictions["test"] == test]
        truth = part.drop_duplicates("cycle")
        ax.plot(truth["cycle"], truth["soh"], color="black", lw=2, label="Measured")
        for name, colour in zip(shown, ["#0072B2", "#E69F00", "#CC79A7"]):
            runs = part[part["model"] == name].groupby("cycle")["predicted"]
            mean, spread = runs.mean(), runs.std().fillna(0)
            ax.plot(mean.index, mean, color=colour, lw=1.4, label=name)
            ax.fill_between(mean.index, mean - spread, mean + spread, color=colour, alpha=0.18, lw=0)
        ax.set(title=f"Tested on {test}", xlabel="Discharge cycle")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("State of health")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--figures", type=Path, default=Path("figures"))
    parser.add_argument("--seeds", type=int, default=10)
    args = parser.parse_args()

    names = ("B0005", "B0006")
    if not all((args.data / f"{n}.mat").exists() for n in names):
        print("Downloading the NASA battery dataset ...")
        download(args.data, names)
    batteries = {n: load_battery(args.data / f"{n}.mat") for n in names}

    args.results.mkdir(parents=True, exist_ok=True)
    leakage_table(batteries).to_csv(args.results / "capacity_correlations.csv")
    scores, predictions = evaluate(batteries, args.seeds)
    scores.to_csv(args.results / "scores.csv", index=False)
    summary = summarise(scores)
    summary.to_csv(args.results / "summary.csv", index=False)
    plot(predictions, args.figures / "predictions.png")
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    np.set_printoptions(precision=4)
    main()
