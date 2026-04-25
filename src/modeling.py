from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig
from peft import TaskType
from peft import get_peft_model
from rouge_score import rouge_scorer
from sacrebleu.metrics import BLEU
from transformers import AutoModelForSeq2SeqLM
from transformers import AutoTokenizer
from transformers import DataCollatorForSeq2Seq
from transformers import Seq2SeqTrainer
from transformers import Seq2SeqTrainingArguments

from src.preprocessing import DEFAULT_LOCAL_DATA_PATH
from src.preprocessing import DEFAULT_SAMPLE_SIZE
from src.preprocessing import HF_DATASET_NAME
from src.preprocessing import RANDOM_SEED
from src.preprocessing import TEST_SIZE
from src.preprocessing import TRAIN_SIZE
from src.preprocessing import VAL_SIZE
from src.preprocessing import build_modeling_frame_with_stats
from src.preprocessing import infer_schema
from src.preprocessing import load_hf_dataset_as_dataframe
from src.preprocessing import load_local_csv_as_dataframe
from src.preprocessing import make_train_val_test_split


@dataclass(frozen=True)
class LLMModelConfig:
    name: str
    model_id: str
    local_dir: str
    learning_rate: float = 2e-4
    max_input_length: int = 128
    max_target_length: int = 192


CP1_LLM_MODELS: tuple[LLMModelConfig, ...] = (
    LLMModelConfig(
        name="flan_t5_small",
        model_id="google/flan-t5-small",
        local_dir="models/flan_t5_small",
        learning_rate=2e-4,
    ),
    LLMModelConfig(
        name="t5_small",
        model_id="t5-small",
        local_dir="models/t5_small",
        learning_rate=2e-4,
    ),
    LLMModelConfig(
        name="flan_t5_base",
        model_id="google/flan-t5-base",
        local_dir="models/flan_t5_base",
        learning_rate=1e-4,
    ),
    LLMModelConfig(
        name="bart_base",
        model_id="facebook/bart-base",
        local_dir="models/bart_base",
        learning_rate=1e-4,
    ),
    LLMModelConfig(
        name="distilbart_cnn",
        model_id="sshleifer/distilbart-cnn-12-6",
        local_dir="models/distilbart_cnn",
        learning_rate=1e-4,
    ),
)


def resolve_model_source(config: LLMModelConfig) -> str:
    local_path = Path(config.local_dir)
    if local_path.exists():
        return str(local_path)
    return config.model_id


def get_cp1_model_configs(model_names: list[str] | None = None) -> list[LLMModelConfig]:
    if not model_names:
        return list(CP1_LLM_MODELS)

    by_name = {config.name: config for config in CP1_LLM_MODELS}
    resolved = []
    for model_name in model_names:
        if model_name not in by_name:
            available = ", ".join(sorted(by_name.keys()))
            raise ValueError(f"Unknown model '{model_name}'. Available models: {available}")
        resolved.append(by_name[model_name])
    return resolved


def evaluate_text_generation(y_true: list[str], y_pred: list[str]) -> dict[str, float]:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")

    bleu = BLEU()
    bleu_score = bleu.corpus_score(y_pred, [y_true]).score

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_l_scores = [scorer.score(reference, prediction)["rougeL"].fmeasure for reference, prediction in zip(y_true, y_pred)]
    rouge_l = sum(rouge_l_scores) / len(rouge_l_scores) if rouge_l_scores else 0.0

    return {
        "bleu": round(bleu_score, 4),
        "rougeL": round(rouge_l * 100, 4),
    }


def _build_prompt(text: str) -> str:
    return f"Generate a concise product description in English: {text}"


def _subset_frame(df: pd.DataFrame, max_samples: int | None) -> pd.DataFrame:
    if max_samples is None or max_samples <= 0 or len(df) <= max_samples:
        return df
    return df.head(max_samples).reset_index(drop=True)


def _to_hf_dataset(df: pd.DataFrame) -> Dataset:
    return Dataset.from_pandas(df[["input_text", "target_text"]], preserve_index=False)


def _choose_lora_targets(model: AutoModelForSeq2SeqLM) -> list[str] | None:
    module_names = {name.split(".")[-1] for name, _ in model.named_modules()}
    if {"q", "v"}.issubset(module_names):
        return ["q", "v"]
    if {"q_proj", "v_proj"}.issubset(module_names):
        return ["q_proj", "v_proj"]
    if {"query", "value"}.issubset(module_names):
        return ["query", "value"]
    return None


def _tokenize_function(tokenizer, config: LLMModelConfig):
    def _tokenize(batch: dict[str, list[str]]) -> dict[str, list[list[int]]]:
        model_inputs = tokenizer(
            [_build_prompt(text) for text in batch["input_text"]],
            max_length=config.max_input_length,
            truncation=True,
        )

        labels = tokenizer(
            text_target=batch["target_text"],
            max_length=config.max_target_length,
            truncation=True,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    return _tokenize


def train_and_evaluate_llm(
    config: LLMModelConfig,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: Path,
    num_train_epochs: int,
    per_device_train_batch_size: int,
    per_device_eval_batch_size: int,
    gradient_accumulation_steps: int,
    max_train_samples: int | None,
    max_val_samples: int | None,
    max_test_samples: int | None,
    use_lora: bool,
) -> dict[str, float | str | int | bool]:
    run_dir = output_dir / config.name
    run_dir.mkdir(parents=True, exist_ok=True)

    train_subset = _subset_frame(train_df, max_train_samples)
    val_subset = _subset_frame(val_df, max_val_samples)
    test_subset = _subset_frame(test_df, max_test_samples)

    model_source = resolve_model_source(config)

    tokenizer = AutoTokenizer.from_pretrained(model_source)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForSeq2SeqLM.from_pretrained(model_source)

    lora_applied = False
    if use_lora:
        target_modules = _choose_lora_targets(model)
        if target_modules is not None:
            lora_cfg = LoraConfig(
                task_type=TaskType.SEQ_2_SEQ_LM,
                r=8,
                lora_alpha=16,
                lora_dropout=0.1,
                target_modules=target_modules,
            )
            model = get_peft_model(model, lora_cfg)
            lora_applied = True

    tokenized_train = _to_hf_dataset(train_subset).map(
        _tokenize_function(tokenizer, config),
        batched=True,
        remove_columns=["input_text", "target_text"],
    )
    tokenized_val = _to_hf_dataset(val_subset).map(
        _tokenize_function(tokenizer, config),
        batched=True,
        remove_columns=["input_text", "target_text"],
    )

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(run_dir),
        learning_rate=config.learning_rate,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        predict_with_generate=True,
        generation_max_length=config.max_target_length,
        fp16=torch.cuda.is_available(),
        logging_steps=25,
        save_strategy="no",
        eval_strategy="epoch",
        report_to=[],
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        data_collator=data_collator,
    )

    train_result = trainer.train()

    test_inputs = [_build_prompt(text) for text in test_subset["input_text"].tolist()]
    encoded = tokenizer(
        test_inputs,
        max_length=config.max_input_length,
        truncation=True,
        padding=True,
        return_tensors="pt",
    )
    encoded = {key: value.to(model.device) for key, value in encoded.items()}

    with torch.no_grad():
        generated = model.generate(
            **encoded,
            max_length=config.max_target_length,
        )

    predictions = tokenizer.batch_decode(generated, skip_special_tokens=True)
    references = test_subset["target_text"].tolist()
    metrics = evaluate_text_generation(references, predictions)

    predictions_df = pd.DataFrame(
        {
            "input_text": test_subset["input_text"].tolist(),
            "target_text": references,
            "prediction": predictions,
        }
    )
    predictions_df.to_csv(run_dir / "predictions.csv", index=False)

    result = {
        "model": config.name,
        "model_id": config.model_id,
        "model_source": model_source,
        "lora_applied": lora_applied,
        "train_samples": len(train_subset),
        "val_samples": len(val_subset),
        "test_samples": len(test_subset),
        "train_runtime_sec": round(float(train_result.metrics.get("train_runtime", 0.0)), 3),
        **metrics,
    }

    pd.DataFrame([asdict(config)]).to_csv(run_dir / "model_config.csv", index=False)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run CP1 pipeline for product description generation")
    parser.add_argument("--dataset-name", type=str, default=HF_DATASET_NAME)
    parser.add_argument(
        "--local-data-path",
        type=str,
        default=DEFAULT_LOCAL_DATA_PATH,
        help="Path to local CSV snapshot. By default the project uses local full dataset CSV.",
    )
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE)
    parser.add_argument("--output-dir", type=str, default="data/processed")
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Subset of model names from CP1 registry. If omitted, all 5 models are trained.",
    )
    parser.add_argument("--num-train-epochs", type=int, default=1)
    parser.add_argument("--per-device-train-batch-size", type=int, default=2)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--max-train-samples", type=int, default=1200)
    parser.add_argument("--max-val-samples", type=int, default=400)
    parser.add_argument("--max-test-samples", type=int, default=400)
    parser.add_argument("--disable-lora", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.local_data_path and Path(args.local_data_path).exists():
        raw_df = load_local_csv_as_dataframe(file_path=args.local_data_path)
        if args.sample_size > 0 and len(raw_df) > args.sample_size:
            raw_df = raw_df.sample(n=args.sample_size, random_state=RANDOM_SEED).reset_index(drop=True)
    else:
        raw_df = load_hf_dataset_as_dataframe(dataset_name=args.dataset_name, sample_size=args.sample_size)

    schema = infer_schema(raw_df)
    frame, preprocessing_stats = build_modeling_frame_with_stats(
        raw_df,
        feature_column=schema.feature_column,
        target_column=schema.target_column,
    )

    train_df, val_df, test_df = make_train_val_test_split(
        frame,
        train_size=TRAIN_SIZE,
        val_size=VAL_SIZE,
        test_size=TEST_SIZE,
    )

    train_df.to_csv(output_dir / "train.csv", index=False)
    val_df.to_csv(output_dir / "val.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)

    model_configs = get_cp1_model_configs(args.models)
    experiments_records: list[dict[str, float | str | int | bool]] = []
    runs_dir = output_dir / "llm_runs"

    for config in model_configs:
        record = train_and_evaluate_llm(
            config=config,
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            output_dir=runs_dir,
            num_train_epochs=args.num_train_epochs,
            per_device_train_batch_size=args.per_device_train_batch_size,
            per_device_eval_batch_size=args.per_device_eval_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            max_train_samples=args.max_train_samples,
            max_val_samples=args.max_val_samples,
            max_test_samples=args.max_test_samples,
            use_lora=not args.disable_lora,
        )
        experiments_records.append(record)

    experiments_df = pd.DataFrame.from_records(experiments_records).sort_values(
        by=["rougeL", "bleu"],
        ascending=False,
    )
    experiments_df.to_csv(output_dir / "cp1_experiments.csv", index=False)

    processing_table = pd.DataFrame.from_records(
        [
            {"step": "initial_rows", "rows": preprocessing_stats.initial_rows, "removed": 0},
            {
                "step": "remove_empty_input_or_target",
                "rows": preprocessing_stats.rows_after_empty_filter,
                "removed": preprocessing_stats.empty_rows_removed,
            },
            {
                "step": "drop_duplicate_input_target_pairs",
                "rows": preprocessing_stats.final_rows,
                "removed": preprocessing_stats.duplicate_rows_removed,
            },
        ]
    )
    processing_table.to_csv(output_dir / "cp1_processing_steps.csv", index=False)

    metadata = {
        "dataset_name": args.dataset_name,
        "local_data_path": args.local_data_path,
        "sample_size": args.sample_size,
        "models": [config.name for config in model_configs],
        "fine_tuning_type": "LoRA" if not args.disable_lora else "full_finetune",
        "source_rows_after_sampling": len(raw_df),
        "initial_rows_before_cleaning": preprocessing_stats.initial_rows,
        "empty_rows_removed": preprocessing_stats.empty_rows_removed,
        "duplicate_rows_removed": preprocessing_stats.duplicate_rows_removed,
        "rows_after_cleaning": len(frame),
        "feature_column": schema.feature_column,
        "target_column": schema.target_column,
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "test_rows": len(test_df),
        "random_seed": RANDOM_SEED,
    }
    with (output_dir / "cp1_metadata.json").open("w", encoding="utf-8") as output_file:
        json.dump(metadata, output_file, ensure_ascii=False, indent=2)

    print("Saved splits and LLM experiment table to", output_dir)
    print(experiments_df)


if __name__ == "__main__":
    main()
