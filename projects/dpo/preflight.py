"""Preflight checks for a DPO preference dataset.

Runs ``prepare_dpo_dataset`` and TRL's tokenisation over a slice of the real
dataset and reports prompt/response lengths, TRL's trimmed-prompt share,
identical chosen/rejected pairs, audio durations, and rows whose prompt would
be dropped by ``max_length`` in ``keep_start`` truncation. It also prints the
first row's prompt and chosen completion, decoded from the token ids.

Usage:
    python projects/dpo/preflight.py --config projects/dpo/dpo.yaml \\
        --model.ckpt /path/to/checkpoint --dataset /path/to/dataset --rows 500
"""

import argparse
import sys
from pathlib import Path

from trl.data_utils import _tokenize, common_prefix_length

from melt.modeling import MELTProcessor
from melt.training.config import expand_env_vars
from melt.training.dpo import DPOSection, _decode_audio, load_dpo_dataset, prepare_dpo_dataset
from melt.training.setup import prepare_processor
from melt.training.train_self_distill import load_layered_config


def _prompt_and_responses(processor: MELTProcessor, row: dict) -> tuple[list[int], list[int], list[int]]:
    """Tokenise a prepared row the way TRL does for plain strings."""
    tokenizer = processor.tokenizer
    chosen = row["chosen"]
    rejected = row["rejected"]
    eos = tokenizer.eos_token or ""
    if not chosen.endswith(eos):
        chosen = chosen + eos
    if not rejected.endswith(eos):
        rejected = rejected + eos
    prompt_ids = _tokenize(tokenizer, row["prompt"])["input_ids"]
    prompt_chosen_ids = _tokenize(tokenizer, row["prompt"] + chosen)["input_ids"]
    prompt_rejected_ids = _tokenize(tokenizer, row["prompt"] + rejected)["input_ids"]
    return prompt_ids, prompt_chosen_ids, prompt_rejected_ids


def decoded_first_row(dataset, processor: MELTProcessor) -> dict[str, str]:
    """Decode the first row's prompt and chosen completion from the ids TRL trains on."""
    row = prepare_dpo_dataset(dataset.select(range(1)), processor)[0]
    prompt_ids, prompt_chosen_ids, _ = _prompt_and_responses(processor, row)
    prompt_len = common_prefix_length(prompt_ids, prompt_chosen_ids)
    return {
        "first_row_prompt": processor.tokenizer.decode(prompt_ids[:prompt_len]),
        "first_row_chosen": processor.tokenizer.decode(prompt_chosen_ids[prompt_len:]),
    }


def preflight(dataset, processor: MELTProcessor, max_length: int | None) -> dict[str, float | int]:
    """Run the dataset checks and return the report dictionary."""
    prepared = prepare_dpo_dataset(dataset, processor)
    rows = len(prepared)
    trimmed_prompt_rows = 0
    identical_pairs = 0
    max_prompt_tokens = 0
    max_total_tokens = 0
    truncated_audio_rows = 0
    min_audio_seconds = float("inf")
    max_audio_seconds = float("-inf")

    for row in prepared:
        prompt_ids, prompt_chosen_ids, prompt_rejected_ids = _prompt_and_responses(processor, row)
        prompt_len = min(
            common_prefix_length(prompt_ids, prompt_chosen_ids),
            common_prefix_length(prompt_ids, prompt_rejected_ids),
        )
        if prompt_len < len(prompt_ids):
            trimmed_prompt_rows += 1
        if row["chosen"] == row["rejected"]:
            identical_pairs += 1
        max_prompt_tokens = max(max_prompt_tokens, len(prompt_ids))
        max_total_tokens = max(
            max_total_tokens,
            len(prompt_ids),
            len(prompt_chosen_ids),
            len(prompt_rejected_ids),
        )
        if max_length is not None and len(prompt_ids) >= max_length:
            truncated_audio_rows += 1
        samples, sampling_rate = _decode_audio(row["audio"])
        seconds = len(samples) / sampling_rate
        min_audio_seconds = min(min_audio_seconds, seconds)
        max_audio_seconds = max(max_audio_seconds, seconds)

    if rows == 0:
        min_audio_seconds = 0.0
        max_audio_seconds = 0.0

    return {
        "rows": rows,
        "trimmed_prompt_rows": trimmed_prompt_rows,
        "identical_pairs": identical_pairs,
        "max_prompt_tokens": max_prompt_tokens,
        "max_total_tokens": max_total_tokens,
        "min_audio_seconds": float(min_audio_seconds),
        "max_audio_seconds": float(max_audio_seconds),
        "truncated_audio_rows": truncated_audio_rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--rows", type=int, default=200)
    args, overrides = parser.parse_known_args(argv)

    cfg = load_layered_config(["--config", args.config, *overrides])
    section = DPOSection.from_config(cfg.get("dpo"))
    dataset_path = args.dataset or section.path
    max_length = cfg.dpo.get("max_length", None)

    ckpt = cfg.model.get("ckpt", None)
    if ckpt is not None and Path(expand_env_vars(str(ckpt))).is_dir():
        processor = MELTProcessor.from_pretrained(expand_env_vars(str(ckpt)))
    else:
        processor = prepare_processor(cfg)

    dataset = load_dpo_dataset(dataset_path, section.train_split)
    if dataset is None:
        raise ValueError("a dataset split is required for the preflight")
    if len(dataset) > args.rows:
        dataset = dataset.select(range(args.rows))

    report = preflight(dataset, processor, max_length)
    for key, value in report.items():
        print(f"{key}: {value}")
    if len(dataset) > 0:
        for key, value in decoded_first_row(dataset, processor).items():
            print(f"{key}: {value!r}")
    return 1 if report["truncated_audio_rows"] > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
