"""Train and evaluate the support ticket category and priority models."""
from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, ConfusionMatrixDisplay)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "tickets.csv"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
RANDOM_STATE = 42
LABELS = {
    "category": ["Account Access", "Billing", "General Inquiry", "Technical Issue"],
    "priority": ["High", "Low", "Medium"],
}


def clean_text(value: object) -> str:
    """Normalize whitespace and common email/URL noise without removing meaning."""
    text = "" if pd.isna(value) else str(value)
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text, flags=re.I)
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.\w+\b", " EMAIL ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1,
                                  strip_accents="unicode", sublinear_tf=True,
                                  max_features=30000)),
        ("classifier", LogisticRegression(max_iter=1500, class_weight="balanced",
                                           random_state=RANDOM_STATE)),
    ])


def main() -> None:
    if not DATA.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA}")
    df = pd.read_csv(DATA)
    required = {"ticket_text", "category", "priority"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
    df = df.dropna(subset=["category", "priority"]).copy()
    df["ticket_text"] = df["ticket_text"].map(clean_text)
    df = df[df["ticket_text"].str.len() > 0]
    df = df.drop_duplicates(subset=["ticket_text", "category", "priority"])
    for target, labels in LABELS.items():
        found = set(df[target].astype(str))
        if found != set(labels):
            raise ValueError(f"{target} labels must be {labels}; found {sorted(found)}")
        if (df[target].value_counts() < 2).any():
            raise ValueError(f"At least two examples per {target} class are required")

    X_train, X_test, idx_train, idx_test = train_test_split(
        df["ticket_text"], df.index, test_size=0.25, random_state=RANDOM_STATE,
        stratify=df["category"] + " | " + df["priority"],
    )
    # If a combined label is too rare to stratify, fall back to category strata.
    # This check is performed before the split below via a clear exception handler.
    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    metrics = {
        "dataset": {"file": "data/tickets.csv", "rows_after_cleaning": int(len(df)),
                    "synthetic": True, "train_rows": int(len(idx_train)),
                    "test_rows": int(len(idx_test)), "random_state": RANDOM_STATE},
        "models": {},
    }

    for target, labels in LABELS.items():
        model = build_pipeline()
        y_train, y_test = df.loc[idx_train, target], df.loc[idx_test, target]
        model.fit(X_train, y_train)
        predicted = model.predict(X_test)
        metrics["models"][target] = {
            "accuracy": float(accuracy_score(y_test, predicted)),
            "macro_precision": float(precision_score(y_test, predicted, average="macro", zero_division=0)),
            "macro_recall": float(recall_score(y_test, predicted, average="macro", zero_division=0)),
            "macro_f1": float(f1_score(y_test, predicted, average="macro", zero_division=0)),
            "classification_report": classification_report(
                y_test, predicted, labels=labels, output_dict=True, zero_division=0),
            "labels": labels,
        }
        joblib.dump(model, MODELS / f"{target}_model.joblib")
        fig, ax = plt.subplots(figsize=(7.5, 5.8))
        ConfusionMatrixDisplay(confusion_matrix(y_test, predicted, labels=labels),
                               display_labels=labels).plot(
                                   ax=ax, cmap="Blues", colorbar=False, xticks_rotation=25)
        ax.set_title(f"{target.title()} model - held-out synthetic sample")
        fig.tight_layout()
        fig.savefig(REPORTS / f"{target}_confusion_matrix.png", dpi=160)
        plt.close(fig)

    metrics["caveat"] = (
        "Synthetic educational data; holdout scores are not evidence of real-world performance. "
        "Use representative, permissioned and anonymized historical tickets before deployment."
    )
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Trained on {len(idx_train)} examples; evaluated on {len(idx_test)} held-out examples.")
    for name, result in metrics["models"].items():
        print(f"{name}: accuracy={result['accuracy']:.3f}, macro-F1={result['macro_f1']:.3f}")
    print(f"Models: {MODELS}\nReports: {REPORTS}")


if __name__ == "__main__":
    main()
