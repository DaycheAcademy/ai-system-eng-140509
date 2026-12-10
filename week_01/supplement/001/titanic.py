"""
Titanic survival classification
Target column: Survived
"""
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ------------------------------------------------------------------
# 1. Load data
# ------------------------------------------------------------------
df = pd.read_csv("data/raw/titanic.csv")

# ------------------------------------------------------------------
# 2. Light feature engineering
# ------------------------------------------------------------------
# Extract passenger title from Name (Mr, Mrs, Miss, Master, Dr, ...)
df["Title"] = df["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()

# Group rare titles so the model doesn't overfit to them
rare_titles = ["Lady", "Countess", "Capt", "Col", "Don", "Dr",
               "Major", "Rev", "Sir", "Jonkheer", "Dona"]
df["Title"] = df["Title"].replace(rare_titles, "Rare")
df["Title"] = df["Title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
df["Title"] = df["Title"].fillna("Rare")

# First letter of Cabin = deck (missing -> "Unknown")
df["Deck"] = df["Cabin"].str[0].fillna("Unknown")

# Family features
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

# ------------------------------------------------------------------
# 3. Define features & target
# ------------------------------------------------------------------
target = "Survived"

numeric_features = ["Age", "Fare", "SibSp", "Parch", "FamilySize"]
categorical_features = ["Pclass", "Sex", "Embarked", "Title", "Deck", "IsAlone"]

X = df[numeric_features + categorical_features]
y = df[target]

# ------------------------------------------------------------------
# 4. Train / test split (stratified to keep class balance)
# ------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ------------------------------------------------------------------
# 5. Preprocessing
# ------------------------------------------------------------------
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features),
])

# ------------------------------------------------------------------
# 6. Model pipeline
# ------------------------------------------------------------------
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=300,
        max_depth=6,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )),
])

# ------------------------------------------------------------------
# 7. Train & evaluate
# ------------------------------------------------------------------
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print(f"Test accuracy: {accuracy_score(y_test, y_pred):.4f}\n")
print("Classification report:")
print(classification_report(y_test, y_pred, target_names=["Died", "Survived"]))
print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred))

# Cross-validation for a more robust estimate
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
print(f"\n5-fold CV accuracy: {scores.mean():.4f} +/- {scores.std():.4f}")

# ------------------------------------------------------------------
# 8. Feature importance (optional)
# ------------------------------------------------------------------
feature_names = model.named_steps["preprocessor"].get_feature_names_out()
importances = model.named_steps["classifier"].feature_importances_
fi = (pd.Series(importances, index=feature_names)
        .sort_values(ascending=False)
        .head(15))
print("\nTop 15 features:")
print(fi.to_string())