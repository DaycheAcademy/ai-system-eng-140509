"""Training-only catalog selection and full-catalog recommendation evaluation."""

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from .data import load


@dataclass
class RecommendationData:
    train: pd.DataFrame
    targets: pd.DataFrame
    users: np.ndarray
    items: np.ndarray
    positive: csr_matrix
    seen: csr_matrix
    movies: pd.DataFrame
    heldout_catalog_coverage: float


def recommendation_data(n_users=350, n_items=700):
    ratings = load("ml1m_ratings").sort_values("timestamp")
    cutoff = ratings["timestamp"].quantile(0.8)
    earlier = ratings.loc[ratings["timestamp"] <= cutoff]
    later = ratings.loc[ratings["timestamp"] > cutoff]
    # Catalog and user eligibility use training evidence only.
    items = earlier["movieId"].value_counts().head(n_items).index.to_numpy()
    users = (
        earlier.loc[earlier["movieId"].isin(items), "userId"]
        .value_counts()
        .head(n_users)
        .index.to_numpy()
    )
    train = earlier.loc[
        earlier["userId"].isin(users) & earlier["movieId"].isin(items)
    ].copy()
    u = {value: i for i, value in enumerate(users)}
    v = {value: i for i, value in enumerate(items)}
    train["u"] = train["userId"].map(u)
    train["i"] = train["movieId"].map(v)
    shape = (len(users), len(items))
    seen = csr_matrix((np.ones(len(train)), (train["u"], train["i"])), shape=shape)
    seen.data[:] = 1.0
    positive_rows = train.loc[train["rating"] >= 4]
    positive = csr_matrix(
        (np.ones(len(positive_rows)), (positive_rows["u"], positive_rows["i"])),
        shape=shape,
    )
    positive.data[:] = 1.0
    future = later.loc[later["userId"].isin(users) & later["rating"].ge(4)].copy()
    future = future.merge(
        train[["userId", "movieId"]].drop_duplicates().assign(already_seen=True),
        on=["userId", "movieId"],
        how="left",
        validate="many_to_one",
    )
    future = future.loc[future["already_seen"].isna()]
    last = future.sort_values("timestamp").groupby("userId", as_index=False).tail(1)
    coverage = last["movieId"].isin(items).mean() if len(last) else 0.0
    targets = last.loc[last["movieId"].isin(items)].copy()
    targets["u"] = targets["userId"].map(u)
    targets["i"] = targets["movieId"].map(v)
    if not len(targets):
        raise ValueError(
            "No eligible chronological targets; increase the declared catalog/user budget"
        )
    return RecommendationData(
        train,
        targets,
        users,
        items,
        positive,
        seen,
        load("ml1m_movies").set_index("movieId").reindex(items),
        float(coverage),
    )


def ranking_metrics(scores, data, k=10):
    scores = np.asarray(scores, dtype=float).copy()
    if scores.shape != data.positive.shape:
        raise ValueError("Scores must cover every selected user and catalog item")
    rows, columns = data.seen.nonzero()
    scores[rows, columns] = -np.inf
    order = np.argsort(-scores, axis=1)[:, :k]
    hits, reciprocal, discounted = [], [], []
    for row in data.targets.itertuples():
        positions = np.flatnonzero(order[row.u] == row.i)
        rank = int(positions[0]) + 1 if len(positions) else None
        hits.append(rank is not None)
        reciprocal.append(1 / rank if rank else 0.0)
        discounted.append(1 / np.log2(rank + 1) if rank else 0.0)
    return {
        f"hit_rate@{k}": float(np.mean(hits)),
        f"precision@{k}": float(np.mean(hits) / k),
        f"MRR@{k}": float(np.mean(reciprocal)),
        f"NDCG@{k}": float(np.mean(discounted)),
        "catalog_coverage": len(np.unique(order)) / len(data.items),
        "evaluated_users": len(hits),
        "heldout_target_catalog_coverage": data.heldout_catalog_coverage,
    }


def popularity_scores(data):
    counts = np.asarray(data.positive.sum(axis=0)).ravel()
    return np.broadcast_to(counts, data.positive.shape).copy()


def implicit_als(
    matrix, factors=16, alpha=15.0, regularization=0.2, iterations=3, seed=42
):
    rng = np.random.default_rng(seed)
    users = rng.normal(0, 0.05, (matrix.shape[0], factors))
    items = rng.normal(0, 0.05, (matrix.shape[1], factors))
    identity = np.eye(factors)

    def update(interactions, fixed):
        gram = fixed.T @ fixed
        result = np.empty((interactions.shape[0], factors))
        for row in range(interactions.shape[0]):
            selected = fixed[interactions[row].indices]
            A = gram + alpha * (selected.T @ selected) + regularization * identity
            b = (1 + alpha) * selected.sum(axis=0)
            result[row] = np.linalg.solve(A, b)
        return result

    for _ in range(iterations):
        users = update(matrix, items)
        items = update(matrix.T.tocsr(), users)
    return users, items
