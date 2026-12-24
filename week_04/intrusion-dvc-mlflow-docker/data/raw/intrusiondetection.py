# %% [markdown]
# # Network Traffic Attack Classification (with MLflow)
# Auto-detects a usable target: prefers `attackType`, falls back to `class`
# when `attackType` is degenerate (single class).
# Tracks everything in `file:./mlruns`.

# %% Imports & config
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
sns.set_style("whitegrid")

# --- runtime knobs ---
FILE = "data/raw/intrusion.csv"
FAST_MODE = True            # True: subsample + skip slow models for quick iteration
MAX_TRAIN_ROWS = 30_000     # cap on rows used when FAST_MODE is True
TEST_SIZE = 0.30

mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("attack-type-classification")
print("Tracking URI:", mlflow.get_tracking_uri())

# %% Load data
df = pd.read_csv(FILE)
print("Shape:", df.shape)

# %% Cleaning helpers
def clean_strings(frame):
    """Strip whitespace from every string/object column."""
    for c in frame.select_dtypes(include=["object"]).columns:
        frame[c] = frame[c].astype(str).str.strip()
    return frame

def parse_size(val):
    """Convert strings like '2.1 M', '5 K', '1200' into floats."""
    if pd.isna(val):
        return np.nan
    s = str(val).strip().replace(",", "")
    if s == "" or s.lower() in {"nan", "---"}:
        return np.nan
    mult = 1.0
    if s[-1] in "Kk":   mult, s = 1e3, s[:-1]
    elif s[-1] in "Mm": mult, s = 1e6, s[:-1]
    elif s[-1] in "Gg": mult, s = 1e9, s[:-1]
    try:
        return float(s) * mult
    except ValueError:
        return np.nan

def sanitize(name):
    """Make a safe artifact filename."""
    return "".join(ch if ch.isalnum() else "_" for ch in name)

df = clean_strings(df)

# %% Pick target — prefer attackType, fall back to class
PREFERRED = "attackType"
FALLBACK  = "class"

n_pref = df[PREFERRED].nunique()
n_fb   = df[FALLBACK].nunique()
print(f"'{PREFERRED}' unique values: {n_pref}  -> {df[PREFERRED].value_counts().to_dict()}")
print(f"'{FALLBACK}'  unique values: {n_fb}  -> {df[FALLBACK].value_counts().to_dict()}")

if n_pref >= 2:
    TARGET = PREFERRED
elif n_fb >= 2:
    TARGET = FALLBACK
    print(f"[warn] '{PREFERRED}' is degenerate (only {n_pref} class). Falling back to '{FALLBACK}'.")
    print("       Labels lost upstream? Check the raw CSV; re-run with real attackType later —")
    print("       the script switches back automatically once attackType has >=2 classes.")
else:
    raise RuntimeError(
        f"Neither '{PREFERRED}' nor '{FALLBACK}' has >=2 classes. "
        "Nothing to classify — get a labelled dataset."
    )

print(f"\n>>> Using TARGET = '{TARGET}'")
print(df[TARGET].value_counts())

# %% Time + Bytes features
df["Date first seen"] = pd.to_datetime(df["Date first seen"], errors="coerce")
df["hour"]   = df["Date first seen"].dt.hour
df["minute"] = df["Date first seen"].dt.minute
df["second"] = df["Date first seen"].dt.second

df["Bytes_num"] = df["Bytes"].apply(parse_size)

for col in ["Duration", "Src Pt", "Dst Pt", "Packets", "Flows", "Tos"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# %% Feature engineering (target excluded to avoid leakage)
DROP_COLS = ["Date first seen", "Bytes", "attackID", "attackDescription"]

# 1) Build the feature frame FIRST — drop target + drop-list
data = df.drop(columns=DROP_COLS + [TARGET]).copy()

# 2) THEN discover categoricals on what actually remains
CAT_COLS = data.select_dtypes(include=["object"]).columns.tolist()
print("Categoricals to one-hot:", CAT_COLS)

# guard: every column we're about to encode must exist
missing = set(CAT_COLS) - set(data.columns)
if missing:
    raise RuntimeError(f"CAT_COLS not in frame after drop: {missing}")

# 3) One-hot those
data = pd.get_dummies(data, columns=CAT_COLS, drop_first=True)
data = data.select_dtypes(include=[np.number])

# 4) Drop constant features (nothing to learn from them)
constant_cols = [c for c in data.columns if data[c].nunique(dropna=False) <= 1]
if constant_cols:
    print("Dropping constant features:", constant_cols)
    data = data.drop(columns=constant_cols)

# 5) Fill any NaNs from parse_size failures on '---' etc.
data = data.fillna(0)

# Target
le = LabelEncoder()
y  = le.fit_transform(df[TARGET].astype(str).str.strip())
X  = data

print("Feature matrix:", X.shape)
print("Classes:", list(le.classes_))
print("Class counts:", dict(zip(le.classes_, np.bincount(y))))

# %% Train / test split (subsample in FAST_MODE)
if FAST_MODE and len(X) > MAX_TRAIN_ROWS:
    print(f"FAST_MODE: subsampling {len(X)} -> {MAX_TRAIN_ROWS} rows (stratified)")
    X_sub, _, y_sub, _ = train_test_split(
        X, y, train_size=MAX_TRAIN_ROWS,
        random_state=RANDOM_STATE, stratify=y,
    )
    X_use, y_use = X_sub, y_sub
else:
    X_use, y_use = X, y

class_counts = np.bincount(y_use)
use_stratify = y_use if class_counts.min() >= 2 else None

X_train, X_test, y_train, y_test = train_test_split(
    X_use, y_use,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=use_stratify,
)
print("Train:", X_train.shape, "Test:", X_test.shape)
print("Train classes:", np.bincount(y_train))
print("Test  classes:", np.bincount(y_test))

# %% Candidate models
models = {
    "Logistic Regression":  LogisticRegression(max_iter=2000),
    "Decision Tree":        DecisionTreeClassifier(random_state=RANDOM_STATE),
    "Random Forest":        RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
    "Extra Trees":          ExtraTreesClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
    "Gaussian Naive Bayes": GaussianNB(),
}

if not FAST_MODE:
    # These are slow on 100k+ rows — only run when FAST_MODE=False
    models.update({
        "Gradient Boosting":   GradientBoostingClassifier(random_state=RANDOM_STATE),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "SVM (RBF)":           SVC(kernel="rbf"),   # O(n^2) — expect hours on 120k rows
    })
else:
    print("FAST_MODE=True: skipping GradientBoosting, KNN, SVM. "
          "Set FAST_MODE=False to include them.")

# %% Train & evaluate — one MLflow run per model
results, fitted_models = [], {}

for name, clf in models.items():
    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tag("classifier", name)
        mlflow.set_tag("dataset", FILE)
        mlflow.set_tag("target_column", TARGET)
        mlflow.set_tag("fast_mode", str(FAST_MODE))

        # dataset params
        mlflow.log_param("n_train",      X_train.shape[0])
        mlflow.log_param("n_test",       X_test.shape[0])
        mlflow.log_param("n_features",   X_train.shape[1])
        mlflow.log_param("n_classes",    len(le.classes_))
        mlflow.log_param("test_size",    TEST_SIZE)
        mlflow.log_param("random_state", RANDOM_STATE)

        # hyperparams
        for k, v in clf.get_params().items():
            try:
                if v is None or isinstance(v, (int, float, str, bool)):
                    mlflow.log_param(k, v)
                else:
                    mlflow.log_param(k, str(v)[:250])
            except Exception:
                pass

        # fit
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        # metrics
        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec  = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1   = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        mlflow.log_metric("accuracy",           acc)
        mlflow.log_metric("precision_weighted", prec)
        mlflow.log_metric("recall_weighted",    rec)
        mlflow.log_metric("f1_weighted",        f1)

        # model artifact
        try:
            mlflow.sklearn.log_model(pipe, "model")
        except Exception as e:
            print(f"[warn] {name}: could not log model — {e}")

        # confusion matrix artifact
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(max(6, len(le.classes_) + 1),
                                         max(5, len(le.classes_))))
        sns.heatmap(cm, annot=True, fmt="d",
                    xticklabels=le.classes_, yticklabels=le.classes_,
                    cmap="Blues", ax=ax)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_title(f"Confusion Matrix — {name}")
        plt.tight_layout()
        cm_path = f"cm_{sanitize(name)}.png"
        fig.savefig(cm_path, bbox_inches="tight"); plt.close(fig)
        mlflow.log_artifact(cm_path)

        # text report artifact
        rep = classification_report(y_test, y_pred,
                                    target_names=le.classes_, zero_division=0)
        rep_path = f"report_{sanitize(name)}.txt"
        with open(rep_path, "w") as fh:
            fh.write(rep)
        mlflow.log_artifact(rep_path)

        results.append({"Model": name, "Accuracy": acc, "Precision": prec,
                        "Recall": rec, "F1": f1})
        fitted_models[name] = pipe
        print(f"[done] {name:22s} | acc={acc:.4f} f1={f1:.4f} | run={run.info.run_id[:8]}")

# %% Results table + summary run
results_df = pd.DataFrame(results).sort_values("F1", ascending=False).reset_index(drop=True)
print("\n", results_df.to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 5))
results_df.set_index("Model")[["Accuracy", "Precision", "Recall", "F1"]] \
          .plot(kind="bar", ax=ax, rot=45)
ax.set_ylim(0, 1.05)
ax.set_title(f"Model comparison — target='{TARGET}'")
ax.legend(loc="lower right")
plt.tight_layout()
comp_path = "model_comparison.png"
fig.savefig(comp_path, bbox_inches="tight")
plt.show()

with mlflow.start_run(run_name="summary"):
    mlflow.set_tag("run_type", "summary")
    best_name = results_df.iloc[0]["Model"]
    mlflow.log_param("best_model",    best_name)
    mlflow.log_param("target_column", TARGET)
    mlflow.log_metric("best_f1",  float(results_df.iloc[0]["F1"]))
    mlflow.log_metric("best_acc", float(results_df.iloc[0]["Accuracy"]))
    mlflow.log_artifact(comp_path)
    results_df.to_csv("results_summary.csv", index=False)
    mlflow.log_artifact("results_summary.csv")
    print(f"Summary logged. Best: {best_name}")

# %% Best model report
best_name  = results_df.iloc[0]["Model"]
best_model = fitted_models[best_name]
y_pred     = best_model.predict(X_test)
print(f"\n=== Best model: {best_name} ===")
print(classification_report(y_test, y_pred, target_names=le.classes_, zero_division=0))

# %% Feature importances for the best model
if hasattr(best_model.named_steps["clf"], "feature_importances_"):
    imp = pd.Series(best_model.named_steps["clf"].feature_importances_,
                    index=X.columns).sort_values(ascending=False).head(20)
    plt.figure(figsize=(8, 6)); imp.plot(kind="barh")
    plt.gca().invert_yaxis()
    plt.title(f"Top 20 feature importances — {best_name}")
    plt.tight_layout()
    fi_path = "feature_importances.png"
    plt.savefig(fi_path, bbox_inches="tight"); plt.show()
    with mlflow.start_run(run_name=f"attach_fi_{sanitize(best_name)}"):
        mlflow.set_tag("run_type", "feature_importances")
        mlflow.log_artifact(fi_path)
else:
    print(f"{best_name} does not expose feature_importances_.")

# %% View
print("\n" + "=" * 64)
print("MLflow tracking data written to: ./mlruns")
print("Launch the UI with:  mlflow ui --backend-store-uri ./mlruns")
print("Open:                http://127.0.0.1:5000")
print("=" * 64)