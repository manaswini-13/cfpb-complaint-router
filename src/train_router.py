import argparse
from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TF-IDF + LinearSVC complaint router.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/complaints_sample.parquet"),
        help="Path to sampled Parquet file",
    )
    parser.add_argument(
        "--model-out",
        type=Path,
        default=Path("models/router_tfidf_linsvc.joblib"),
        help="Where to save trained routing pipeline",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of data held out for testing",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for split and reproducibility",
    )
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Sample file not found at: {args.input}")

    df = pd.read_parquet(args.input)
    df = df.dropna(subset=["text", "product"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["product"] = df["product"].astype(str).str.strip()
    df = df[(df["text"] != "") & (df["product"] != "")]

    X = df["text"]
    y = df["product"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=y,
    )

    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, 2),
                    max_features=25000,
                    sublinear_tf=True,
                ),
            ),
            ("clf", LinearSVC(class_weight="balanced", random_state=args.seed)),
        ]
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    macro_f1 = f1_score(y_test, y_pred, average="macro")
    weighted_f1 = f1_score(y_test, y_pred, average="weighted")
    labels = sorted(y.unique())

    print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")
    print(f"Macro F1:    {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, labels=labels, digits=4))
    print("Confusion Matrix (rows = actual, cols = predicted):")
    print(f"Labels order: {labels}")
    print(confusion_matrix(y_test, y_pred, labels=labels))

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, args.model_out)
    print(f"\nSaved trained router pipeline to {args.model_out}")


if __name__ == "__main__":
    main()