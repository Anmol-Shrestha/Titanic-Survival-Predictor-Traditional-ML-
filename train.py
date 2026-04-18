"""
Part 1 & 2: Data prep, EDA, model training, and pipeline saving.
Dataset: Titanic (fetched directly from GitHub)
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)

# ── 1. Load data ──────────────────────────────────────────────────────────────
URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(URL)
print("Shape:", df.shape)
print(df.head())

# ── 2. Data Cleaning ──────────────────────────────────────────────────────────
df = df.drop(columns=["PassengerId", "Name", "Ticket", "Cabin"])
print("\nMissing values:\n", df.isnull().sum())

# ── 3. EDA ────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle("Titanic EDA", fontsize=16, fontweight="bold")

# Survival count
df["Survived"].value_counts().plot(kind="bar", ax=axes[0,0], color=["#e74c3c","#2ecc71"])
axes[0,0].set_title("Survival Count"); axes[0,0].set_xlabel(""); axes[0,0].set_xticklabels(["Died","Survived"], rotation=0)

# Survival by Sex
df.groupby("Sex")["Survived"].mean().plot(kind="bar", ax=axes[0,1], color=["#3498db","#e91e63"])
axes[0,1].set_title("Survival Rate by Sex"); axes[0,1].set_ylim(0,1); axes[0,1].set_xticklabels(["Female","Male"], rotation=0)

# Age distribution
df["Age"].dropna().plot(kind="hist", bins=30, ax=axes[1,0], color="#9b59b6", edgecolor="white")
axes[1,0].set_title("Age Distribution")

# Survival by Pclass
df.groupby("Pclass")["Survived"].mean().plot(kind="bar", ax=axes[1,1], color=["#f39c12","#1abc9c","#e74c3c"])
axes[1,1].set_title("Survival Rate by Pclass"); axes[1,1].set_ylim(0,1); axes[1,1].set_xticklabels(["1st","2nd","3rd"], rotation=0)

plt.tight_layout()
plt.savefig("/output/eda.png", dpi=120, bbox_inches="tight")
plt.close()
print("\nEDA plot saved → eda.png")

# ── 4. Feature Selection & Splits ─────────────────────────────────────────────
FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
TARGET   = "Survived"

X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── 5. Preprocessing Pipeline ─────────────────────────────────────────────────
num_features = ["Age", "Fare", "SibSp", "Parch"]
cat_features  = ["Sex", "Embarked", "Pclass"]

num_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler",  StandardScaler()),
])

cat_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

preprocessor = ColumnTransformer([
    ("num", num_transformer, num_features),
    ("cat", cat_transformer, cat_features),
])

# ── 6. Train Two Models ───────────────────────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=200, random_state=42),
}

results = {}
for name, clf in models.items():
    pipe = Pipeline([("preprocessor", preprocessor), ("model", clf)])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred)
    cv  = cross_val_score(pipe, X_train, y_train, cv=5, scoring="accuracy").mean()

    results[name] = {"pipeline": pipe, "acc": acc, "f1": f1, "cv": cv}
    print(f"\n{'='*40}")
    print(f"Model: {name}")
    print(f"  Test Accuracy : {acc:.4f}")
    print(f"  F1-Score      : {f1:.4f}")
    print(f"  CV Accuracy   : {cv:.4f}")
    print(classification_report(y_test, y_pred, target_names=["Died","Survived"]))

# ── 7. Pick Best & Save Pipeline ─────────────────────────────────────────────
best_name = max(results, key=lambda k: results[k]["f1"])
best_pipe  = results[best_name]["pipeline"]
print(f"\nBest model: {best_name}  (F1={results[best_name]['f1']:.4f})")

joblib.dump(best_pipe, "/output/model_pipeline.pkl")
print("Pipeline saved → model_pipeline.pkl")

# Confusion matrix
y_pred_best = best_pipe.predict(X_test)
cm = confusion_matrix(y_test, y_pred_best)
disp = ConfusionMatrixDisplay(cm, display_labels=["Died","Survived"])
fig, ax = plt.subplots(figsize=(5,4))
disp.plot(ax=ax, colorbar=False, cmap="Blues")
ax.set_title(f"Confusion Matrix – {best_name}")
plt.tight_layout()
plt.savefig("/output/confusion_matrix.png", dpi=120)
plt.close()
print("Confusion matrix saved → confusion_matrix.png")

# ── 8. Feature importances (RF only) ─────────────────────────────────────────
rf_pipe = results["Random Forest"]["pipeline"]
feature_names = (
    num_features
    + list(rf_pipe.named_steps["preprocessor"]
           .named_transformers_["cat"]
           .named_steps["encoder"]
           .get_feature_names_out(cat_features))
)
importances = rf_pipe.named_steps["model"].feature_importances_
feat_df = pd.DataFrame({"feature": feature_names, "importance": importances})
feat_df = feat_df.sort_values("importance", ascending=True).tail(10)

fig, ax = plt.subplots(figsize=(7,5))
ax.barh(feat_df["feature"], feat_df["importance"], color="#3498db")
ax.set_title("Top Feature Importances (Random Forest)")
ax.set_xlabel("Importance")
plt.tight_layout()
plt.savefig("/output/feature_importance.png", dpi=120)
plt.close()
print("Feature importance chart saved → feature_importance.png")
print("\nDone! ✅")
