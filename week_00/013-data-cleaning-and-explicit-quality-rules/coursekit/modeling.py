"""Reusable preprocessing with all learned state fitted inside a pipeline."""

import numpy as np
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split

from .data import SEED, load


def preprocessor(*, scale=True):
    numeric = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        numeric.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(numeric),
                make_column_selector(dtype_include=np.number),
            ),
            (
                "category",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
                make_column_selector(dtype_exclude=np.number),
            ),
        ],
        verbose_feature_names_out=False,
    )


def classifier_data():
    """Wisconsin diagnostic dataset: remove patient ID and encode M as positive."""
    data = load("cancer").drop_duplicates()
    X = data.drop(columns=["id", "diagnosis"])
    y = data["diagnosis"].eq("M").astype(int)
    return train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)


def regression_data():
    """Fixed feature whitelist avoids accidental identifiers and target leakage."""
    data = load("melbourne").dropna(subset=["Price"])
    columns = [
        "Rooms",
        "Distance",
        "Bedroom2",
        "Bathroom",
        "Car",
        "Landsize",
        "Type",
        "Regionname",
    ]
    return train_test_split(
        data[columns], data["Price"], test_size=0.25, random_state=SEED
    )
