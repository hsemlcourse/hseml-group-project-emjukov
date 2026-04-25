import pandas as pd
import pytest

from src.modeling import evaluate_text_generation
from src.preprocessing import build_modeling_frame
from src.preprocessing import build_modeling_frame_with_stats
from src.preprocessing import make_train_val_test_split
from src.preprocessing import normalize_text


def test_normalize_text_trims_extra_spaces() -> None:
	source = "  hello    world   from   test  "
	assert normalize_text(source) == "hello world from test"


def test_build_modeling_frame_removes_empty_rows_and_duplicates() -> None:
	raw_df = pd.DataFrame(
		{
			"features": ["a b", "a b", "", "x y"],
			"description": ["desc", "desc", "text", "  good   text "],
		}
	)

	frame = build_modeling_frame(raw_df, feature_column="features", target_column="description")

	assert len(frame) == 2
	assert frame.columns.tolist() == ["input_text", "target_text"]
	assert frame.loc[1, "target_text"] == "good text"


def test_build_modeling_frame_with_stats_returns_expected_counts() -> None:
	raw_df = pd.DataFrame(
		{
			"TITLE": ["a b", "a b", "", "x y"],
			"DESCRIPTION": ["desc", "desc", "text", "good text"],
		}
	)

	frame, stats = build_modeling_frame_with_stats(raw_df, feature_column="TITLE", target_column="DESCRIPTION")

	assert len(frame) == 2
	assert stats.initial_rows == 4
	assert stats.empty_rows_removed == 1
	assert stats.duplicate_rows_removed == 1
	assert stats.final_rows == 2


def test_make_train_val_test_split_preserves_full_size() -> None:
	frame = pd.DataFrame(
		{
			"input_text": [f"input {i}" for i in range(100)],
			"target_text": [f"target {i}" for i in range(100)],
		}
	)

	train_df, val_df, test_df = make_train_val_test_split(frame, 0.7, 0.15, 0.15)
	assert len(train_df) + len(val_df) + len(test_df) == len(frame)


def test_metrics_raise_for_size_mismatch() -> None:
	with pytest.raises(ValueError):
		evaluate_text_generation(["a"], ["a", "b"])


def test_metrics_have_expected_keys() -> None:
	scores = evaluate_text_generation(["small text"], ["small text"])
	assert set(scores.keys()) == {"bleu", "rougeL"}
