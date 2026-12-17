import argparse
from pathlib import Path
import pandas as pd


TEXT_CANDIDATES = [
    "consumer_complaint_narrative",
    "complaint_what_happened",
    "narrative",
    "text",
]
LABEL_CANDIDATES = [
    "product",
    "category",
    "label",
]


def find_column(columns: list[str], candidates: list[str]) -> str | None:
    lower_map = {col.strip().lower().replace(" ", "_"): col for col in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Load and sample a local CFPB CSV.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/complaints.csv"),
        help="Path to local CSV file",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/complaints_sample.parquet"),
        help="Path to save sampled Parquet file",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5000,
        help="Maximum number of valid rows to keep",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling",
    )
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input CSV not found at: {args.input}")

    df = pd.read_csv(args.input, low_memory=False)
    text_col = find_column(list(df.columns), TEXT_CANDIDATES)
    label_col = find_column(list(df.columns), LABEL_CANDIDATES)

    if not text_col or not label_col:
        raise ValueError(
            f"Could not auto-detect text/label columns. Found columns: {list(df.columns)}"
        )

    clean_df = pd.DataFrame(
        {
            "text": df[text_col].astype(str).str.strip(),
            "product": df[label_col].astype(str).str.strip(),
        }
    )

    # Keep optional useful columns if present
    col_lookup = {c.strip().lower().replace(" ", "_"): c for c in df.columns}
    for opt in ["issue", "sub_issue", "company", "date_received", "complaint_id"]:
        if opt in col_lookup:
            clean_df[opt] = df[col_lookup[opt]]

    # Filter out empty/null text and product labels
    clean_df = clean_df[
        clean_df["text"].notna()
        & (clean_df["text"] != "")
        & (clean_df["text"].str.lower() != "nan")
        & clean_df["product"].notna()
        & (clean_df["product"] != "")
        & (clean_df["product"].str.lower() != "nan")
    ].copy()

    if len(clean_df) > args.limit:
        clean_df = clean_df.sample(n=args.limit, random_state=args.seed)

    clean_df = clean_df.reset_index(drop=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    try:
        clean_df.to_parquet(args.output, index=False)
    except ImportError as exc:
        raise ImportError(
            "Parquet support requires `pyarrow` or `fastparquet`. Install with: pip install pyarrow"
        ) from exc

    print(f"Saved {len(clean_df)} rows to {args.output}")
    print("\nTop product counts:")
    print(clean_df["product"].value_counts().head(10))


if __name__ == "__main__":
    main()