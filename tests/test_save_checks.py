"""Tests for post-save verification: weights (issue #91) and the saved tokenizer's `legacy` flag.

A run that finishes under FSDP with SHARDED_STATE_DICT writes config and
tokenizer files but no weights, and reports success.  These cover the check
that catches that, and -- just as important -- that it does not cry wolf on a
correctly saved run whose weights are sharded across several safetensors files.
"""

import json
import logging

import pytest

from melt.modeling import MELTProcessor
from melt.training import save_checks
from melt.training.save_checks import (
    FSDP_SHARD_DIRNAME,
    TOKENIZER_LEGACY_PR,
    TOKENIZER_LEGACY_WARNING_FILENAME,
    find_saved_weights,
    find_sharded_checkpoint,
    find_tokenizer_drift,
    format_missing_weights_message,
    transformers_drops_tokenizer_legacy,
    verify_saved_processor,
    verify_saved_weights,
    warn_if_transformers_drops_tokenizer_legacy,
    write_tokenizer_legacy,
)
from transformers import LlamaTokenizer, WhisperFeatureExtractor


def _make_run_dir(tmp_path, weight_files=(), checkpoint_steps=()):
    """Build a run directory that always has the non-weight files a run writes."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    for name in (
        "config.json",
        "preprocessor_config.json",
        "chat_template.jinja",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "training_config.yaml",
        "resolved_config.json",
    ):
        (run_dir / name).write_text("{}")
    for name in weight_files:
        (run_dir / name).write_bytes(b"\0")
    for step in checkpoint_steps:
        shard_dir = run_dir / f"checkpoint-{step}" / FSDP_SHARD_DIRNAME
        shard_dir.mkdir(parents=True)
        (shard_dir / "__0_0.distcp").write_bytes(b"\0")
    return run_dir


class TestFindSavedWeights:
    def test_the_reported_failure_finds_nothing(self, tmp_path):
        """The exact directory listing from issue #91: config yes, weights no."""
        run_dir = _make_run_dir(tmp_path, checkpoint_steps=(4000, 5000, 6000, 6250))
        assert find_saved_weights(run_dir) == []

    def test_single_file_save_is_found(self, tmp_path):
        run_dir = _make_run_dir(tmp_path, weight_files=("model.safetensors",))
        assert [p.name for p in find_saved_weights(run_dir)] == ["model.safetensors"]

    def test_sharded_save_is_found(self, tmp_path):
        """A 9.8 GB model is split past max_shard_size; that is a GOOD save.

        Checking for the literal name "model.safetensors" would report this
        healthy run as broken, which is the failure mode that matters most --
        a false alarm here would train people to ignore the message.
        """
        run_dir = _make_run_dir(
            tmp_path,
            weight_files=(
                "model-00001-of-00003.safetensors",
                "model-00002-of-00003.safetensors",
                "model-00003-of-00003.safetensors",
                "model.safetensors.index.json",
            ),
        )
        assert len(find_saved_weights(run_dir)) == 4

    def test_legacy_bin_save_is_found(self, tmp_path):
        run_dir = _make_run_dir(tmp_path, weight_files=("pytorch_model.bin",))
        assert [p.name for p in find_saved_weights(run_dir)] == ["pytorch_model.bin"]

    def test_weights_inside_a_checkpoint_do_not_count(self, tmp_path):
        """Sharded checkpoint weights are what we are checking for the absence of."""
        run_dir = _make_run_dir(tmp_path, checkpoint_steps=(6250,))
        (run_dir / "checkpoint-6250" / "model.safetensors").write_bytes(b"\0")
        assert find_saved_weights(run_dir) == []

    def test_missing_directory_is_not_an_error(self, tmp_path):
        assert find_saved_weights(tmp_path / "nope") == []


class TestFindShardedCheckpoint:
    def test_picks_highest_step_numerically_not_lexicographically(self, tmp_path):
        """checkpoint-6250 must beat checkpoint-900; string sort gets this wrong."""
        run_dir = _make_run_dir(tmp_path, checkpoint_steps=(900, 6250))
        assert find_sharded_checkpoint(run_dir).name == "checkpoint-6250"

    def test_ignores_checkpoints_without_shards(self, tmp_path):
        run_dir = _make_run_dir(tmp_path, checkpoint_steps=(1000,))
        (run_dir / "checkpoint-2000").mkdir()
        assert find_sharded_checkpoint(run_dir).name == "checkpoint-1000"

    def test_returns_none_when_there_is_nothing(self, tmp_path):
        run_dir = _make_run_dir(tmp_path)
        assert find_sharded_checkpoint(run_dir) is None


class TestMessage:
    def test_names_the_checkpoint_and_the_command(self, tmp_path):
        run_dir = _make_run_dir(tmp_path, checkpoint_steps=(4000, 6250))
        message = format_missing_weights_message(run_dir)

        assert "utils/merge_fsdp_weight.py" in message
        assert str(run_dir / "checkpoint-6250" / FSDP_SHARD_DIRNAME) in message
        assert str(run_dir) in message
        # The login-node cgroup kill is silent and costs a debugging session.
        assert "BATCH job" in message
        assert "#91" in message

    def test_says_so_when_there_is_nothing_to_merge(self, tmp_path):
        run_dir = _make_run_dir(tmp_path)
        message = format_missing_weights_message(run_dir)
        assert "nothing to consolidate" in message
        assert "utils/merge_fsdp_weight.py" not in message


class TestVerifySavedWeights:
    def test_missing_weights_log_an_error_and_return_false(self, tmp_path, caplog):
        run_dir = _make_run_dir(tmp_path, checkpoint_steps=(6250,))
        with caplog.at_level(logging.ERROR):
            assert verify_saved_weights(run_dir) is False
        errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
        assert len(errors) == 1
        assert "NOT loadable" in errors[0].getMessage()

    def test_present_weights_log_no_error(self, tmp_path, caplog):
        run_dir = _make_run_dir(tmp_path, weight_files=("model.safetensors",))
        with caplog.at_level(logging.INFO):
            assert verify_saved_weights(run_dir) is True
        assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []

    def test_never_raises_even_with_no_directory(self, tmp_path):
        """The run completed; the check must not be what kills the job."""
        assert verify_saved_weights(tmp_path / "does-not-exist") is False


_CHATML = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def _legacy_processor() -> MELTProcessor:
    """A tiny ChatML processor built like prepare_processor's, on a legacy=True LlamaTokenizer (as EuroLLM's is).

    Characters only, no merges: enough to see whether a ``▁`` follows a special token.
    """
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2, "▁": 3}
    for char in sorted(set("abcdefghijklmnopqrstuvwxyzAHT.,:?\n ")):
        vocab.setdefault(char, len(vocab))
    audio_tokens = {"audio_token": "<|audio|>", "audio_bos_token": "<|audio_bos|>", "audio_eos_token": "<|audio_eos|>"}
    tokenizer = LlamaTokenizer(vocab=vocab, merges=[], legacy=True, extra_special_tokens=audio_tokens)
    tokenizer.add_special_tokens(
        {
            "extra_special_tokens": [*audio_tokens.values(), "<|im_start|>"],
            "eos_token": "<|im_end|>",
            "pad_token": "</s>",
        }
    )
    tokenizer.chat_template = _CHATML
    return MELTProcessor(feature_extractor=WhisperFeatureExtractor(), tokenizer=tokenizer)


def _set_saved_legacy(output_dir, value: bool | None) -> None:
    path = output_dir / "tokenizer_config.json"
    config = json.loads(path.read_text())
    config.pop("legacy", None)
    if value is not None:
        config["legacy"] = value
    path.write_text(json.dumps(config))


class TestSavedTokenizerLegacy:
    """transformers < 5.28.0 leaves ``legacy`` out of tokenizer_config.json (huggingface/transformers#51737)."""

    def test_a_saved_config_without_legacy_reloads_with_different_tokens(self, tmp_path):
        """The bug itself: the missing flag reloads as legacy=False and drops the ▁ after special tokens."""
        processor = _legacy_processor()
        processor.save_pretrained(tmp_path)
        _set_saved_legacy(tmp_path, None)  # what transformers < 5.28.0 writes

        reloaded = MELTProcessor.from_pretrained(tmp_path).tokenizer
        assert reloaded.legacy is False
        assert find_tokenizer_drift(processor.tokenizer, reloaded)
        probe = "<|im_start|>user\n"
        assert processor.tokenizer.tokenize(probe) == ["<|im_start|>", "▁", "u", "s", "e", "r", "\n"]
        assert reloaded.tokenize(probe) == ["<|im_start|>", "u", "s", "e", "r", "\n"]

    def test_writing_legacy_makes_the_saved_processor_tokenize_like_training(self, tmp_path):
        processor = _legacy_processor()
        processor.save_pretrained(tmp_path)
        _set_saved_legacy(tmp_path, None)

        assert write_tokenizer_legacy(processor.tokenizer, tmp_path) is True
        assert json.loads((tmp_path / "tokenizer_config.json").read_text())["legacy"] is True
        verify_saved_processor(processor, tmp_path)  # does not raise
        assert write_tokenizer_legacy(processor.tokenizer, tmp_path) is False  # already there

    def test_a_saved_legacy_that_disagrees_with_training_is_overwritten(self, tmp_path):
        processor = _legacy_processor()
        processor.save_pretrained(tmp_path)
        _set_saved_legacy(tmp_path, False)

        assert write_tokenizer_legacy(processor.tokenizer, tmp_path) is True
        verify_saved_processor(processor, tmp_path)

    def test_tokenizers_without_legacy_are_left_alone(self, tmp_path):
        (tmp_path / "tokenizer_config.json").write_text("{}")
        assert write_tokenizer_legacy(object(), tmp_path) is False
        assert (tmp_path / "tokenizer_config.json").read_text() == "{}"

    def test_verify_raises_and_shows_both_tokenizations_on_drift(self, tmp_path):
        processor = _legacy_processor()
        processor.save_pretrained(tmp_path)
        _set_saved_legacy(tmp_path, False)

        with pytest.raises(RuntimeError, match="does not tokenize like the one used in training") as excinfo:
            verify_saved_processor(processor, tmp_path)
        assert "training: ['<|im_start|>', '▁', 'u'" in str(excinfo.value)
        assert "saved:    ['<|im_start|>', 'u'" in str(excinfo.value)


class TestTransformersLegacyWarning:
    @pytest.mark.parametrize(
        ("version", "affected"),
        [("5.16.1", True), ("5.27.1", True), ("5.28.0.dev0", True), ("5.28.0", False), ("5.30.2", False)],
    )
    def test_versions_before_5_28_0_are_affected(self, version, affected):
        assert transformers_drops_tokenizer_legacy(version) is affected

    def test_affected_version_warns_and_writes_the_notice(self, tmp_path, monkeypatch, caplog):
        monkeypatch.setattr(save_checks.transformers, "__version__", "5.16.1")
        with caplog.at_level(logging.WARNING):
            assert warn_if_transformers_drops_tokenizer_legacy(tmp_path) is True
        notice = (tmp_path / TOKENIZER_LEGACY_WARNING_FILENAME).read_text()
        assert "transformers 5.16.1" in notice
        assert TOKENIZER_LEGACY_PR in notice
        assert any(TOKENIZER_LEGACY_PR in r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)

    def test_fixed_version_is_silent(self, tmp_path, monkeypatch, caplog):
        monkeypatch.setattr(save_checks.transformers, "__version__", "5.28.0")
        with caplog.at_level(logging.WARNING):
            assert warn_if_transformers_drops_tokenizer_legacy(tmp_path) is False
        assert not (tmp_path / TOKENIZER_LEGACY_WARNING_FILENAME).exists()
        assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []
