# 028 · Problem framing splits and baseline models

**Part:** Supervised machine learning

This folder includes its notebook, matching Python script, helper code, requirements, data, and assets. It can be copied elsewhere and run independently of DSLearnV2 and the original project.

## Run with the Dayche course environment

Run from the `tutorials` folder with the course virtual environment active.

```powershell
python run_auxiliary.py 1 28
python -m jupyterlab week_01/supplement/028/lesson.ipynb
```

The runner checks the packaged datasets and executes in a fresh workspace. Use its working
copy for edits and restart the notebook kernel before switching lessons.

[Six-hour teaching plan](../../CLASS.md) · [Course environment](../../../README.md)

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

- `cancer` → `data/raw/cancer.data`
- `melbourne` → `data/raw/melbourne.csv`
- `mobile` → `data/raw/mobile.csv`

See [DATASETS.md](DATASETS.md) for provenance and [MIGRATION.md](MIGRATION.md) for API updates.
