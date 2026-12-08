"""Dataset-specific contracts and evaluation helpers for the practical track."""

import numpy as np
from scipy import stats
from sklearn.model_selection import train_test_split

from .data import SEED, load


def mean_difference(treatment, control, confidence=0.95):
    a, b = np.asarray(treatment, dtype=float), np.asarray(control, dtype=float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    dof = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    width = stats.t.ppf((1 + confidence) / 2, dof) * se
    effect = a.mean() - b.mean()
    return {
        "effect": effect,
        "lower": effect - width,
        "upper": effect + width,
        "se": se,
    }


def adult_data():
    frame = load("adult")
    train = frame.loc[frame["partition"].eq("train")].sample(6500, random_state=SEED)
    test = frame.loc[frame["partition"].eq("test")].sample(4000, random_state=SEED)
    features = [
        "age",
        "workclass",
        "education_num",
        "marital_status",
        "occupation",
        "relationship",
        "capital_gain",
        "capital_loss",
        "hours_per_week",
        "native_country",
    ]
    return (
        train[features],
        test[features],
        train["income"].eq(">50K").astype(int),
        test["income"].eq(">50K").astype(int),
        test[["sex", "race", "fnlwgt"]],
    )


def shopper_data():
    data = load("shoppers").drop_duplicates()
    # PageValues can incorporate transaction attribution. It is not a pre-checkout feature.
    X = data.drop(columns=["Revenue", "PageValues"])
    return train_test_split(
        X,
        data["Revenue"].astype(int),
        stratify=data["Revenue"],
        test_size=0.25,
        random_state=SEED,
    )


def conformal_quantile(scores, alpha=0.1):
    scores = np.asarray(scores, dtype=float)
    if not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Calibration scores must be nonempty and finite")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    rank = int(np.ceil((len(scores) + 1) * (1 - alpha)))
    if rank > len(scores):
        return float("inf")
    return float(np.partition(scores, rank - 1)[rank - 1])


def hillstrom_binary():
    data = load("hillstrom")
    data = data.loc[data["segment"].isin(["Womens E-Mail", "No E-Mail"])].copy()
    data["treatment"] = data["segment"].eq("Womens E-Mail").astype(int)
    features = ["recency", "history", "mens", "womens", "zip_code", "newbie", "channel"]
    return data, features
