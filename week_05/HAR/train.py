"""Train and evaluate the HAR model from the three UCI training files."""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
import yaml
from matplotlib import pyplot as plt
from mlflow.models import infer_signature
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
INPUTS = ("X_train.txt", "y_train.txt", "subject_train.txt")
ACTIVITIES = [
    "Walking",
    "Walking upstairs",
    "Walking downstairs",
    "Sitting",
    "Standing",
    "Lying down",
]


def load_data():
    features = np.loadtxt(ROOT / INPUTS[0], dtype=np.float32, ndmin=2)
    codes = np.loadtxt(ROOT / INPUTS[1], dtype=int, ndmin=1)
    subjects = np.loadtxt(ROOT / INPUTS[2], dtype=int, ndmin=1)
    if codes.ndim != 1 or features.shape != (codes.size, 561) or subjects.shape != codes.shape:
        raise ValueError("Expected 561 features, one label and one subject per window.")
    if not np.isfinite(features).all() or set(codes) != set(range(1, 7)):
        raise ValueError("Expected finite features and activity codes 1 through 6.")
    return features, codes - 1, subjects


def split_by_subject(features, labels, subjects, settings):
    splitter = GroupShuffleSplit(n_splits=1, **settings)
    train, test = next(splitter.split(features, labels, groups=subjects))
    if np.intersect1d(subjects[train], subjects[test]).size:
        raise ValueError("A subject appears in both splits.")
    if any(np.unique(labels[rows]).size != len(ACTIVITIES) for rows in (train, test)):
        raise ValueError("Each split must contain all six activities.")
    return train, test


def evaluate(model, features, labels, train, test):
    scores = {}
    predictions = {"train": model.predict(features[train]), "test": model.predict(features[test])}
    for name, rows in (("train", train), ("test", test)):
        scores[f"{name}_accuracy"] = accuracy_score(labels[rows], predictions[name])
        scores[f"{name}_macro_f1"] = f1_score(labels[rows], predictions[name], average="macro")

    actual = labels[test]
    predicted = predictions["test"]
    report = classification_report(actual, predicted, target_names=ACTIVITIES, output_dict=True)
    mlflow.log_dict(report, "classification_report.json")
    metrics = ROOT / "metrics"
    metrics.mkdir(exist_ok=True)
    (metrics / "scores.json").write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    names = np.asarray(ACTIVITIES)
    pd.DataFrame({"actual": names[actual], "predicted": names[predicted]}).to_csv(
        metrics / "predictions.csv", index=False
    )
    fig, ax = plt.subplots(figsize=(9, 6))
    ConfusionMatrixDisplay.from_predictions(
        actual, predicted, display_labels=ACTIVITIES, cmap="Blues",
        colorbar=False, values_format="d", xticks_rotation=35, ax=ax,
    )
    ax.set_title("Activity predictions for held-out subjects")
    fig.tight_layout()
    fig.savefig(metrics / "confusion_matrix.png", dpi=140)
    plt.close(fig)
    mlflow.log_metrics(scores)
    for filename in ("scores.json", "predictions.csv", "confusion_matrix.png"):
        mlflow.log_artifact(str(metrics / filename), artifact_path="evaluation")
    return scores


def main():
    config = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
    features, labels, subjects = load_data()
    train, test = split_by_subject(features, labels, subjects, config["split"])
    settings = {**config["model"], "random_state": config["split"]["random_state"]}
    model = XGBClassifier(**settings)

    mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
    mlflow.set_experiment(config["mlflow"]["experiment_name"])
    with mlflow.start_run() as run:
        mlflow.log_params({**settings, "test_size": config["split"]["test_size"]})
        mlflow.log_dict({
            "train_subjects": np.unique(subjects[train]).tolist(),
            "test_subjects": np.unique(subjects[test]).tolist(),
            "train_windows": len(train),
            "test_windows": len(test),
            "activity_codes": dict(enumerate(ACTIVITIES, start=1)),
            "input_md5": {
                name: hashlib.md5((ROOT / name).read_bytes()).hexdigest()
                for name in INPUTS
            },
        }, "dataset.json")
        mlflow.log_artifact(str(ROOT / "params.yaml"))
        model.fit(features[train], labels[train])
        scores = evaluate(model, features, labels, train, test)
        output = ROOT / "models" / "har.ubj"
        output.parent.mkdir(exist_ok=True)
        model.save_model(output)
        example = features[train[:3]]
        logged = mlflow.xgboost.log_model(
            model, name="har-xgboost", input_example=example,
            signature=infer_signature(example, model.predict(example)),
            pip_requirements=[
                f"{package}=={version(package)}"
                for package in ("mlflow", "xgboost", "numpy", "pandas", "scikit-learn", "scipy")
            ],
        )
        print(f"MLflow run {run.info.run_id} | {logged.model_uri}")
        print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
