from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from datasets import load_dataset
from datasets.exceptions import DatasetNotFoundError
from sklearn.model_selection import train_test_split

RANDOM_SEED = 42

HF_DATASET_NAME = "Ateeqq/Amazon-Product-Description"
DEFAULT_SAMPLE_SIZE = 12000
DEFAULT_LOCAL_DATA_PATH = "data/raw/amazon_product_description_full.csv"

TRAIN_SIZE = 0.7
VAL_SIZE = 0.15
TEST_SIZE = 0.15


@dataclass(frozen=True)
class DatasetSchema:
    feature_column: str
    target_column: str


FEATURE_CANDIDATES = (
    "features",
    "characteristics",
    "product_features",
    "bullet_points",
    "highlights",
    "title",
    "input_text",
)

TARGET_CANDIDATES = (
    "description",
    "product_description",
    "target_text",
    "output_text",
)


def _pick_existing_column(columns: list[str], candidates: tuple[str, ...]) -> str:
    lower_to_original = {column.lower(): column for column in columns}
    for candidate in candidates:
        if candidate.lower() in lower_to_original:
            return lower_to_original[candidate.lower()]
    raise ValueError(
        f"Could not find any of expected columns {candidates}. "
        f"Available columns are: {columns}"
    )


def infer_schema(df: pd.DataFrame) -> DatasetSchema:
    feature_column = _pick_existing_column(df.columns.tolist(), FEATURE_CANDIDATES)
    target_column = _pick_existing_column(df.columns.tolist(), TARGET_CANDIDATES)
    return DatasetSchema(feature_column=feature_column, target_column=target_column)


def load_hf_dataset_as_dataframe(dataset_name: str, split: str = "train", sample_size: int | None = None) -> pd.DataFrame:
    try:
        if sample_size and sample_size > 0:
            dataset_stream = load_dataset(dataset_name, split=split, streaming=True)
            rows = []
            for index, row in enumerate(dataset_stream):
                rows.append(row)
                if index + 1 >= sample_size:
                    break
            if not rows:
                raise RuntimeError("No rows were read from the streaming dataset.")
            return pd.DataFrame(rows)

        dataset = load_dataset(dataset_name, split=split)
    except DatasetNotFoundError as error:
        message = str(error)
        if "gated dataset" in message.lower() or "must be authenticated" in message.lower():
            raise RuntimeError(
                "The dataset is gated. Authenticate with Hugging Face first: "
                "run `huggingface-cli login` or set `HF_TOKEN` in environment."
            ) from error
        raise

    return dataset.to_pandas()


def load_local_csv_as_dataframe(file_path: str) -> pd.DataFrame:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Local data file does not exist: {file_path}")
    return pd.read_csv(path)


def export_full_dataset_to_csv(
    dataset_name: str = HF_DATASET_NAME,
    split: str = "train",
    output_path: str = DEFAULT_LOCAL_DATA_PATH,
) -> Path:
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(dataset_name, split=split)
    dataframe = dataset.to_pandas()
    dataframe.to_csv(out_path, index=False)
    return out_path


def normalize_text(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text).strip()
    return normalized


@dataclass(frozen=True)
class PreprocessingStats:
    initial_rows: int
    empty_rows_removed: int
    rows_after_empty_filter: int
    duplicate_rows_removed: int
    final_rows: int


def build_modeling_frame_with_stats(
    df: pd.DataFrame,
    feature_column: str,
    target_column: str,
) -> tuple[pd.DataFrame, PreprocessingStats]:
    frame = df[[feature_column, target_column]].copy()
    frame.columns = ["input_text", "target_text"]

    initial_rows = len(frame)

    frame["input_text"] = frame["input_text"].astype(str).map(normalize_text)
    frame["target_text"] = frame["target_text"].astype(str).map(normalize_text)

    non_empty_mask = (frame["input_text"] != "") & (frame["target_text"] != "")
    frame_non_empty = frame[non_empty_mask].copy()

    rows_after_empty_filter = len(frame_non_empty)
    empty_rows_removed = initial_rows - rows_after_empty_filter

    duplicate_rows_removed = int(frame_non_empty.duplicated(subset=["input_text", "target_text"]).sum())
    frame_final = frame_non_empty.drop_duplicates(subset=["input_text", "target_text"]).reset_index(drop=True)

    stats = PreprocessingStats(
        initial_rows=initial_rows,
        empty_rows_removed=empty_rows_removed,
        rows_after_empty_filter=rows_after_empty_filter,
        duplicate_rows_removed=duplicate_rows_removed,
        final_rows=len(frame_final),
    )

    return frame_final, stats


def build_modeling_frame(
    df: pd.DataFrame,
    feature_column: str,
    target_column: str,
) -> pd.DataFrame:
    frame, _ = build_modeling_frame_with_stats(df, feature_column, target_column)
    return frame


def make_train_val_test_split(
    frame: pd.DataFrame,
    train_size: float,
    val_size: float,
    test_size: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if round(train_size + val_size + test_size, 6) != 1.0:
        raise ValueError("train_size + val_size + test_size must be equal to 1.0")

    train_df, temp_df = train_test_split(
        frame,
        train_size=train_size,
        random_state=RANDOM_SEED,
        shuffle=True,
    )

    relative_val_size = val_size / (val_size + test_size)
    val_df, test_df = train_test_split(
        temp_df,
        train_size=relative_val_size,
        random_state=RANDOM_SEED,
        shuffle=True,
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def _token_count(text: str) -> int:
    return len(str(text).split())


def generate_eda_artifacts(
    processed_dir: str = "data/processed",
    output_dir: str = "report/images",
) -> Path:
    processed_path = Path(processed_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(processed_path / "train.csv")
    train_df["input_tokens"] = train_df["input_text"].map(_token_count)
    train_df["target_tokens"] = train_df["target_text"].map(_token_count)

    plt.figure(figsize=(8, 5))
    plt.hist(train_df["input_tokens"], bins=40)
    plt.title("Input Length Distribution (train)")
    plt.xlabel("Tokens")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(output_path / "input_length_hist.png", dpi=140)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.hist(train_df["target_tokens"], bins=40)
    plt.title("Target Length Distribution (train)")
    plt.xlabel("Tokens")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(output_path / "target_length_hist.png", dpi=140)
    plt.close()

    plt.figure(figsize=(7, 6))
    plt.scatter(train_df["input_tokens"], train_df["target_tokens"], s=8, alpha=0.3)
    plt.title("Input vs Target Length")
    plt.xlabel("Input tokens")
    plt.ylabel("Target tokens")
    plt.tight_layout()
    plt.savefig(output_path / "input_target_length_scatter.png", dpi=140)
    plt.close()

    summary = train_df[["input_tokens", "target_tokens"]].describe().round(2)
    summary.to_csv(output_path / "length_stats.csv")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocessing utilities for CP1")
    parser.add_argument("--action", choices=["export", "eda"], required=True)
    parser.add_argument("--dataset-name", type=str, default=HF_DATASET_NAME)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--output-path", type=str, default=DEFAULT_LOCAL_DATA_PATH)
    parser.add_argument("--processed-dir", type=str, default="data/processed")
    parser.add_argument("--images-dir", type=str, default="report/images")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.action == "export":
        out = export_full_dataset_to_csv(
            dataset_name=args.dataset_name,
            split=args.split,
            output_path=args.output_path,
        )
        print(f"Done. Saved dataset to {out}")
    elif args.action == "eda":
        out = generate_eda_artifacts(processed_dir=args.processed_dir, output_dir=args.images_dir)
        print(f"Saved EDA plots and stats to {out}")


if __name__ == "__main__":
    main()
