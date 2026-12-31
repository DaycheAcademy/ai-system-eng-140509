# Human activity recognition with XGBoost

Run these commands from `week_05/HAR` in a Python 3.13 environment. The [UCI Smartphone HAR dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) is licensed under CC BY 4.0. This project uses its training split and holds out five of the 21 participants for testing.

## Train and inspect

```powershell
python -m pip install -r requirements.txt
python -m dvc repro
python -m dvc metrics show
python -m dvc plots show
mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1
```

Open [MLflow](http://127.0.0.1:5000) and select **HAR-XGBoost**. Each training run logs parameters, split IDs, input hashes, class metrics, predictions, the confusion matrix and a loadable XGBoost model. The local file store is in `./mlruns`.

Edit `params.yaml` and run `python -m dvc repro` to train with changed settings. DVC skips unchanged stages. Use `python -m dvc repro --force` for a fresh MLflow run with the same settings. Running `python train.py` directly trains immediately. Use DVC to update the lock file before publishing.

If Windows denies access to the system DVC cache, set this in the current PowerShell session before running DVC.

```powershell
$env:DVC_SITE_CACHE_DIR = Join-Path $PWD ".dvc/tmp/site-cache"
```

## Restore or publish data and models

The default DVC remote is `dayche` at `s3://dayche/har` on ArvanCloud. On a new machine, supply credentials through the AWS credential chain or a local `.dvc/config.local` with the `dayche` remote credentials. The local config, cache, datasets, model and MLflow runs are Git-ignored.

```powershell
python -m dvc pull
python -m dvc status
```

For just the three training inputs, use `python -m dvc pull X_train.txt.dvc y_train.txt.dvc subject_train.txt.dvc`. The nine optional signal files are tracked separately.

Load the published model and predict UCI activity codes for the first three windows.

```python
from xgboost import XGBClassifier
from train import load_data

model = XGBClassifier()
model.load_model("models/har.ubj")
features, _, _ = load_data()
print(model.predict(features[:3]) + 1)
```

After changing data, use `python -m dvc add` on the changed inputs. Then run `python -m dvc repro`, review `python -m dvc metrics diff` and publish with `python -m dvc push`. Commit the changed DVC pointers, lock file, parameters, code and evaluation files to a feature branch. Push the branch to GitHub after the DVC upload succeeds.

## GitHub Actions

The [workflow](../../.github/workflows/har.yml) checks the pipeline with generated data on pushes and pull requests. It compares the saved DVC and MLflow models and uploads the evaluation as a workflow artifact. For a real-data run, configure read-only repository Actions secrets `ARVAN_ACCESS_KEY_ID` and `ARVAN_SECRET_ACCESS_KEY` for the HAR prefix. Once the workflow is on the default branch, select **Actions → HAR classification → Run workflow**.
