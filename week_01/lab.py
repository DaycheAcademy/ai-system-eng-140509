"""Audit the elevator archive and fit a churn logistic regression by hand."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mlsystem.data import DATA, audit, read_archive
from mlsystem.model import write_json

COLUMNS = ["customer_support_calls", "maximum_days_inactive", "weekly_mins_watched",
           "no_of_days_subscribed"]


def sigmoid(logits):
    return 1 / (1 + np.exp(-np.clip(logits, -40, 40)))


def log_loss(x, y, weights):
    margins = x @ weights
    return float(np.mean(np.logaddexp(0, margins) - y * margins))


def run(out):
    churn = read_archive(DATA / "p015" / "Data.zip", "Data/data_regression.csv",
                         usecols=[*COLUMNS, "churn"]).dropna(subset=["churn"])
    x_train, x_test, y_train, y_test = train_test_split(
        churn[COLUMNS], churn["churn"].to_numpy(), random_state=23,
        test_size=0.25, stratify=churn["churn"],
    )
    scale = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(x_train)
    x_train = np.column_stack([np.ones(len(x_train)), scale.transform(x_train)])
    x_test = np.column_stack([np.ones(len(x_test)), scale.transform(x_test)])
    weights = np.zeros(x_train.shape[1])
    start = log_loss(x_train, y_train, weights)
    for _ in range(4000):
        gradient = x_train.T @ (sigmoid(x_train @ weights) - y_train) / len(y_train)
        weights -= 0.1 * gradient
    end = log_loss(x_train, y_train, weights)
    if end >= start:
        raise RuntimeError("The training loss did not decrease")
    report = {
        "elevator_data_card": audit(),
        "always_normal_missed_events": 1,
        "churn": {"rows": len(churn), "initial_train_loss": start, "final_train_loss": end,
                  "test_average_precision": average_precision_score(y_test, sigmoid(x_test @ weights))},
    }
    write_json(out / "baseline.json", report)
    print(f"Churn training loss {start:.3f} -> {end:.3f}. Report {out / 'baseline.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/week_01"))
    run(parser.parse_args().out)
