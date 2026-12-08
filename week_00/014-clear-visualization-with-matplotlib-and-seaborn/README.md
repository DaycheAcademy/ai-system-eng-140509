# 014 · Clear visualization with Matplotlib and seaborn

**Part:** Visualization and statistical foundations

This folder includes its notebook, matching Python script, helper code, requirements, data, and assets. It can be copied elsewhere and run independently of DSLearnV2 and the original project.

## Run

With Python 3.13 and this folder as your current directory:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe lesson.py
```

For the interactive version, open `lesson.ipynb` and select that environment, or run:

```powershell
.\.venv\Scripts\python.exe -m jupyter lab lesson.ipynb
```

When using the course's existing environment, run `..\.venv\Scripts\python.exe lesson.py` from this folder. On macOS/Linux replace the Windows Python path with `.venv/bin/python`.

## Folder contents

- `lesson.ipynb` and `lesson.py`: the same worked examples, practice, and solutions.
- `coursekit/`: this lesson's own helper code; no parent package is imported.
- `data/raw/`: the datasets/media needed by this lesson (when applicable).
- `data/manifest.json`: local dataset keys, original sources, hashes, and sampling details.
- `assets/`: exported example figures and other packaged visual assets.
- `artifacts/`: this lesson's generated models, reports, figures, or databases.
- `reports/`: execution logs and an executed notebook copy when available.

Restart the kernel before changing lessons. Generated files stay in this folder. No dataset downloads are performed by the examples.

## Inputs

- `height_weight` → `data/raw/height_weight.csv`
- `melbourne` → `data/raw/melbourne.csv`
- `titanic` → `data/raw/titanic.csv`

See [DATASETS.md](DATASETS.md) for provenance and [MIGRATION.md](MIGRATION.md) for API updates.
