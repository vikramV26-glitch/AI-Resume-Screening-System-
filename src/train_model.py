"""
train_model.py
----------------
End-to-end training pipeline for the resume category classifier:

    raw resumes -> preprocess -> TF-IDF -> Logistic Regression
    -> evaluate -> save model + vectorizer to disk

Run:
    python src/train_model.py
"""

import pickle
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score, f1_score
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from preprocess import preprocess

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "resumes.csv")
    df["clean_text"] = df["resume_text"].apply(preprocess)
    return df


def train():
    df = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["category"],
        test_size=0.2, random_state=42, stratify=df["category"]
    )

    vectorizer = TfidfVectorizer(
        max_features=3000, ngram_range=(1, 2), min_df=2, max_df=0.9
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000, C=5.0)
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")
    report = classification_report(y_test, y_pred)

    print(f"Accuracy: {acc:.3f}")
    print(f"Weighted F1: {f1:.3f}")
    print("\nClassification report:\n", report)

    # ---- Confusion matrix plot ----
    labels = sorted(df["category"].unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Resume Category Classifier — Confusion Matrix")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    # ---- Save metrics report ----
    with open(OUTPUT_DIR / "classification_report.txt", "w") as f:
        f.write(f"Accuracy: {acc:.3f}\nWeighted F1: {f1:.3f}\n\n{report}")

    # ---- Persist model + vectorizer ----
    with open(MODEL_DIR / "resume_classifier.pkl", "wb") as f:
        pickle.dump(model, f)
    with open(MODEL_DIR / "tfidf_vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    print(f"\nModel + vectorizer saved to {MODEL_DIR}")
    print(f"Confusion matrix + report saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    train()
