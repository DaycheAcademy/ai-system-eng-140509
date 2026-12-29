"""Transparent shared recipes used by the advanced application notebooks."""

from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from coursekit import ROOT, SEED, load, artifact_path

CREDIT_COLUMNS = ["LIMIT_BAL", "AGE", "PAY_0", "BILL_AMT1"]


def credit():
    frame = load("compact_credit_default")
    X = frame[CREDIT_COLUMNS].astype(float)
    y = frame["default.payment.next.month"].astype(int)
    train, test = train_test_split(
        np.arange(len(frame)), test_size=0.2, stratify=y, random_state=SEED
    )
    train, valid = train_test_split(
        train, test_size=0.25, stratify=y.iloc[train], random_state=SEED
    )
    return X, y, train, valid, test


def credit_pipeline(C=1.0):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=C, max_iter=400),
    )


def save_json(name, value):
    def convert(item):
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, Path):
            return str(item)
        raise TypeError(type(item).__name__)

    target = artifact_path(name)
    target.write_text(
        json.dumps(value, indent=2, default=convert) + "\n", encoding="utf-8"
    )
    return target


def file_hash(filename):
    h = hashlib.sha256()
    with Path(filename).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def model_dir(name):
    result = (ROOT / "assets/pretrained" / name).resolve()
    if (
        not result.is_relative_to((ROOT / "assets/pretrained").resolve())
        or not result.is_dir()
    ):
        raise FileNotFoundError("Restore this lesson's local pretrained assets")
    return result


def sms():
    from coursekit import path

    frame = pd.read_csv(path("compact_sms"), encoding="latin-1")
    text = frame.iloc[:, 1:].apply(
        lambda row: " ".join(str(v) for v in row if pd.notna(v)), axis=1
    )
    return text, frame.v1.map({"ham": 0, "spam": 1}).to_numpy(dtype=np.int64)
