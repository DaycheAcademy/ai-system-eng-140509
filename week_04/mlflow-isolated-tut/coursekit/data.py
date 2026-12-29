"""Read this lesson's own inputs and keep generated files in this folder."""

from pathlib import Path
import json

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
SEED = 42


def path(key: str) -> Path:
    """Resolve a named dataset from the checked-in provenance manifest."""
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    if key not in manifest:
        raise KeyError(f"Unknown dataset {key!r}. Available: {', '.join(manifest)}")
    result = ROOT / manifest[key]["destination"]
    if not result.exists():
        raise FileNotFoundError(
            f"Missing {result}. Restore the data directory supplied with this lesson."
        )
    return result


def load(key: str, **kwargs) -> pd.DataFrame:
    """Load documented formats; keyword arguments are forwarded to read_csv."""
    options = {}
    if key == "cancer":
        options = {
            "header": None,
            "names": ["id", "diagnosis"] + [f"feature_{i:02}" for i in range(30)],
        }
    elif key == "diabetes":
        options = {
            "header": None,
            "names": [
                "pregnancies",
                "glucose",
                "blood_pressure",
                "skin",
                "insulin",
                "bmi",
                "pedigree",
                "age",
                "target",
            ],
        }
    elif key == "bank":
        options = {"sep": ";"}
    elif key == "sms":
        options = {"sep": "\t", "header": None, "names": ["label", "text"]}
    elif key == "air_quality":
        options = {"sep": ";", "decimal": ",", "na_values": [-200]}
    elif key == "market_basket":
        options = {"header": None}
    options.update(kwargs)
    frame = pd.read_csv(path(key), **options)
    return frame.loc[:, ~frame.columns.astype(str).str.startswith("Unnamed:")]


def artifact_path(name: str) -> Path:
    """Keep generated outputs inside this lesson's artifacts directory."""
    root = (ROOT / "artifacts").resolve()
    destination = (root / name).resolve()
    if not destination.is_relative_to(root):
        raise ValueError("Artifacts must stay inside this lesson's artifacts directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    return destination
