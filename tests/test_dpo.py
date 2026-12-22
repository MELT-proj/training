"""Tests for DPO training (``melt/training/dpo.py`` and the entrypoint).

Everything builds a tiny MELT model and tokenizer in-process, so nothing reaches
the HuggingFace Hub.
"""

import copy
import importlib.util
import inspect
import io
import json
import logging
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pytest
import soundfile as sf
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors

from datasets import Audio, Dataset, DatasetInfo, Features, Value
from omegaconf import OmegaConf
from transformers import (
    LlamaConfig,
    PreTrainedTokenizerFast,
    SeamlessM4TFeatureExtractor,
    Wav2Vec2BertConfig,
)
from trl import DPOConfig
from melt.modeling import MELTConfig, MELTForCausalLM, MELTProcessor
from melt.training.dpo import (
    DPOSection,
    MELTDPOCollator,
    MELTDPOModel,
    MELTDPOTrainer,
    build_dpo_config,
    load_dpo_dataset,
    prepare_dpo_dataset,
)
from melt.training.save_checks import verify_saved_processor, verify_saved_weights
from trl.trainer.dpo_trainer import DPOTrainer


REPO_ROOT = Path(__file__).resolve().parents[1]

VOCAB, LIMIT = 72, 64
AUDIO, AUDIO_BOS, AUDIO_EOS = 64, 65, 66
PAD, BOS, EOS = 0, 1, 2
FEATURE_DIM = 80

CHAT_TEMPLATE = (
    "{%- for message in messages -%}"
    "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}{{ '<|im_start|>assistant\\n' }}{%- endif -%}"
)


def _tiny_model(seed: int = 0, adapter_type: str = "mlp") -> MELTForCausalLM:
    """A frozen tiny MELT model whose adapter is the only trainable module."""
    torch.manual_seed(seed)
    encoder = Wav2Vec2BertConfig(
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        feature_projection_input_dim=FEATURE_DIM,
        output_hidden_size=32,
    )
    decoder = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        pad_token_id=PAD,
        bos_token_id=BOS,
        eos_token_id=EOS,
    )
    decoder.audio_token_id = AUDIO
    if adapter_type == "mlp":
        adapter_config = {"_type": "mlp", "stack_factor": 2}
    elif adapter_type == "moe":
        adapter_config = {
            "_type": "moe",
            "stack_factor": 2,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 32,
            "router_aux_loss_coef": 0.1,
        }
    else:
        raise ValueError(f"unknown adapter_type {adapter_type!r}")
    config = MELTConfig(
        audio_encoder_config=encoder,
        text_decoder_config=decoder,
        adapter_config=adapter_config,
    )
    config.audio_encoder_config.max_audio_seq_len = 1500
    model = MELTForCausalLM(config, load_backbones=False)
    for module, trainable in (
        (model.audio_stack.encoder, False),
        (model.text_decoder, False),
        (model.audio_stack.adapter, True),
    ):
        for param in module.parameters():
            param.requires_grad = trainable
    model.eval()
    return model


def _tokenizer() -> PreTrainedTokenizerFast:
    """A tiny stand-in for a checkpoint tokenizer.

    As in the real one, a normal call prepends BOS and ``eos_token`` is the end-of-turn token.
    """
    words = ["user", "assistant", "Transcribe", ".", "hello", "world", "there"]
    vocab = {"<pad>": PAD, "<s>": BOS, "</s>": EOS, **{word: i for i, word in enumerate(words, 3)}}
    vocab.update({f"w{i}": i for i in range(len(vocab), LIMIT)})
    assert len(vocab) == LIMIT
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<pad>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.post_processor = processors.TemplateProcessing(single="<s> $A", special_tokens=[("<s>", BOS)])
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
        chat_template=CHAT_TEMPLATE,
        extra_special_tokens={
            "audio_token": "<|audio|>",
            "audio_bos_token": "<|audio_bos|>",
            "audio_eos_token": "<|audio_eos|>",
            "im_start_token": "<|im_start|>",
            "im_end_token": "<|im_end|>",
        },
    )
    # Set afterwards: passed to the constructor, it would be added first and take the AUDIO id.
    tokenizer.eos_token = "<|im_end|>"
    return tokenizer


def _processor() -> MELTProcessor:
    # w2v-BERT's feature extractor is SeamlessM4TFeatureExtractor; feature_size=40
    # with stride=2 keeps its output feature width at FEATURE_DIM=80 and its
    # attention mask non-empty.
    return MELTProcessor(
        feature_extractor=SeamlessM4TFeatureExtractor(feature_size=40, num_mel_bins=40, stride=2),
        tokenizer=_tokenizer(),
    )


def _audio(seconds: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    return {"array": rng.standard_normal(int(seconds * 16000)).astype(np.float32), "sampling_rate": 16000}


def _features(seconds: list[float], seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    frames = [int(s * 16000 / 320) for s in seconds]
    max_frames = max(frames)
    gen = torch.Generator().manual_seed(seed)
    features = torch.randn(len(seconds), max_frames, FEATURE_DIM, generator=gen)
    mask = torch.zeros(len(seconds), max_frames, dtype=torch.long)
    for i, n in enumerate(frames):
        mask[i, :n] = 1
        features[i, n:] = 0.0
    return features, mask


def _fused(policy, input_ids, attention_mask, completion_mask, **audio):
    """Per-token log-probs of the completion tokens through TRL's fused head."""
    from trl.trainer.utils import add_fused_lm_head

    add_fused_lm_head(policy, outputs=("log_probs",))
    labels = input_ids.masked_fill(completion_mask == 0, -100)
    return policy(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        fused_lm_head=True,
        use_cache=False,
        **audio,
    ).log_probs


def _brute_force(model, input_ids, completion_mask, **audio):
    """The same numbers one row at a time, from full logits.

    MELT's forward returns logits over the merged width (text + audio frames);
    the last ``input_ids.shape[1]`` columns line up with the token grid, so the
    completion tokens (which follow the audio) are scored from there.
    """
    out = []
    for r in range(input_ids.shape[0]):
        row = input_ids[r : r + 1]
        logits = model(
            input_ids=row,
            attention_mask=torch.ones_like(row),
            use_cache=False,
            **{k: v[r : r + 1] for k, v in audio.items()},
        ).logits
        width = input_ids.shape[1]
        logits = logits[:, -width:]
        lp = logits[:, :-1].float().log_softmax(-1).gather(-1, row[:, 1:, None]).squeeze(-1)
        out.append(lp * (completion_mask[r : r + 1, 1:] != 0))
    return torch.cat(out, dim=0)


def test_fused_log_probs_match_full_logits_with_audio():
    ids = torch.tensor(
        [[BOS, 5, AUDIO_BOS, AUDIO, AUDIO_EOS, 6, 7, 20, 21], [BOS, 5, AUDIO_BOS, AUDIO, AUDIO_EOS, 6, 7, 20, PAD]]
    )
    mask = torch.tensor([[1] * 9, [1] * 8 + [0]])
    done = torch.tensor([[0] * 7 + [1, 1], [0] * 7 + [1, 0]])
    feats, fmask = _features([1.0, 0.5])
    model = _tiny_model()
    policy = MELTDPOModel(model)
    fused = _fused(policy, ids, mask, done, input_features=feats, features_attention_mask=fmask)
    ref = _brute_force(model, ids, done, input_features=feats, features_attention_mask=fmask)
    assert torch.allclose(fused, ref, atol=1e-4)
    assert fused[0, -2:].abs().sum() > 0  # the completion tokens were scored


def test_fused_log_probs_match_full_logits_without_audio():
    ids = torch.tensor([[BOS, 5, 6, 20, 21], [BOS, 5, 6, 20, PAD]])
    mask = torch.tensor([[1] * 5, [1] * 4 + [0]])
    done = torch.tensor([[0] * 3 + [1, 1], [0] * 3 + [1, 0]])
    model = _tiny_model()
    policy = MELTDPOModel(model)
    fused = _fused(policy, ids, mask, done)
    ref = _brute_force(model, ids, done)
    assert torch.allclose(fused, ref, atol=1e-4)
    assert fused[0, -2:].abs().sum() > 0


def test_log_probs_do_not_depend_on_batch_neighbours():
    row_ids = torch.tensor([BOS, 5, AUDIO_BOS, AUDIO, AUDIO_EOS, 6, 7, 20, 21])
    row_done = torch.tensor([0] * 7 + [1, 1])
    feats, fmask = _features([1.0, 2.0])

    alone_policy = MELTDPOModel(_tiny_model())
    alone = _fused(
        alone_policy,
        row_ids[None],
        torch.ones_like(row_ids[None]),
        row_done[None],
        input_features=feats[:1],
        features_attention_mask=fmask[:1],
    )

    long_ids = torch.tensor(
        [[BOS, 5, 6, 7, 8, 9, AUDIO_BOS, AUDIO, AUDIO_EOS, 10, 11, 12, 13, 14, 15, 20, 21, 22, PAD]]
    )
    long_done = torch.tensor([[0] * 15 + [1, 1, 1, 0]])
    # Pad the first row (shorter) to the batch width on the right.
    pad = torch.full((1, long_ids.shape[1] - row_ids.shape[0]), PAD)
    batch_ids = torch.cat([torch.cat([row_ids[None], pad], dim=1), long_ids], dim=0)
    batch_mask = torch.cat(
        [
            torch.tensor([[1] * len(row_ids) + [0] * pad.shape[1]]),
            torch.tensor([[1] * 18 + [0]]),
        ],
        dim=0,
    )
    batch_done = torch.cat(
        [
            torch.tensor([[0] * 7 + [1, 1] + [0] * pad.shape[1]]),
            long_done,
        ],
        dim=0,
    )
    batch_policy = MELTDPOModel(_tiny_model())
    batched = _fused(
        batch_policy,
        batch_ids,
        batch_mask,
        batch_done,
        input_features=feats,
        features_attention_mask=fmask,
    )
    assert torch.allclose(batched[0, 6:8], alone[0, 6:8], atol=1e-4)


def test_unmerged_audio_placeholders_change_the_numbers():
    ids = torch.tensor([[BOS, 5, AUDIO_BOS, AUDIO, AUDIO_EOS, 6, 7, 20, 21]])
    mask = torch.ones_like(ids)
    done = torch.tensor([[0] * 7 + [1, 1]])
    feats, fmask = _features([1.0])
    with_audio = _fused(
        MELTDPOModel(_tiny_model()),
        ids,
        mask,
        done,
        input_features=feats,
        features_attention_mask=fmask,
    )
    without_audio = _fused(MELTDPOModel(_tiny_model()), ids, mask, done)
    assert not torch.allclose(with_audio, without_audio, atol=1e-4)


def test_base_model_realigns_to_the_token_grid():
    ids = torch.tensor(
        [[BOS, 5, AUDIO_BOS, AUDIO, AUDIO_EOS, 6, 7, 20, 21], [BOS, 5, AUDIO_BOS, AUDIO, AUDIO_EOS, 6, 7, 20, PAD]]
    )
    mask = torch.tensor([[1] * 9, [1] * 8 + [0]])
    feats, fmask = _features([1.0, 0.5])
    policy = MELTDPOModel(_tiny_model())
    out = policy.base_model(input_ids=ids, attention_mask=mask, input_features=feats, features_attention_mask=fmask)
    assert out.last_hidden_state.shape == (2, 9, 32)


def test_moe_adapter_exposes_its_aux_loss_only_under_grad():
    ids = torch.tensor(
        [[BOS, 5, AUDIO_BOS, AUDIO, AUDIO_EOS, 6, 7, 20, 21], [BOS, 5, AUDIO_BOS, AUDIO, AUDIO_EOS, 6, 7, 20, PAD]]
    )
    mask = torch.tensor([[1] * 9, [1] * 8 + [0]])
    feats, fmask = _features([1.0, 0.5])
    model = _tiny_model(adapter_type="moe")
    policy = MELTDPOModel(model)
    with torch.no_grad():
        policy.base_model(input_ids=ids, attention_mask=mask, input_features=feats, features_attention_mask=fmask)
    assert policy.last_aux_loss is None
    policy.base_model(input_ids=ids, attention_mask=mask, input_features=feats, features_attention_mask=fmask)
    assert policy.last_aux_loss is not None and policy.last_aux_loss.requires_grad


def test_forward_without_fused_head_raises_clearly():
    ids = torch.tensor([[BOS, 5, AUDIO_BOS, AUDIO, AUDIO_EOS, 6, 7, 20, 21]])
    mask = torch.ones_like(ids)
    with pytest.raises(RuntimeError, match="fused_lm_head"):
        MELTDPOModel(_tiny_model())(input_ids=ids, attention_mask=mask)


def test_attributes_read_through_to_the_melt_model():
    policy = MELTDPOModel(m := _tiny_model())
    assert policy.config is m.config and policy.text_decoder is m.text_decoder


def _examples():
    return [
        {
            "prompt_ids": [BOS, AUDIO_BOS, AUDIO, AUDIO_EOS, 5],
            "chosen_ids": [20, EOS],
            "rejected_ids": [21, 22, EOS],
            "audio": _audio(1.0, 0),
        },
        {
            "prompt_ids": [BOS, AUDIO_BOS, AUDIO, AUDIO_EOS, 5, 6],
            "chosen_ids": [23, EOS],
            "rejected_ids": [24, EOS],
            "audio": _audio(0.5, 1),
        },
    ]


def test_batch_order_is_chosen_then_rejected():
    batch = MELTDPOCollator(_processor(), PAD)(examples := _examples())
    assert batch["input_ids"].shape[0] == 4
    assert batch["input_ids"][0, :7].tolist() == examples[0]["prompt_ids"] + examples[0]["chosen_ids"]
    assert batch["input_ids"][2, :8].tolist() == examples[0]["prompt_ids"] + examples[0]["rejected_ids"]


def test_audio_is_duplicated_in_batch_order():
    collator = MELTDPOCollator(_processor(), PAD)
    batch = collator(_examples())
    feats, _ = collator.processor._process_audio(
        [[e["audio"]["array"]] for e in _examples()],
        True,
        {"sampling_rate": 16000, "return_attention_mask": True, "return_tensors": "pt"},
    )
    assert torch.equal(batch["input_features"][:2], feats["input_features"]) and torch.equal(
        batch["input_features"][2:], feats["input_features"]
    )
    assert batch["input_features"].shape[0] == batch["input_ids"].shape[0]


def test_only_tensors_remain_in_the_batch():
    batch = MELTDPOCollator(_processor(), PAD)(_examples())
    assert set(batch) == {"input_ids", "attention_mask", "completion_mask", "input_features", "features_attention_mask"}
    assert all(torch.is_tensor(v) for v in batch.values())


def test_wrong_sampling_rate_raises():
    examples = _examples()
    examples[1]["audio"]["sampling_rate"] = 8000
    with pytest.raises(ValueError, match="row 1.*8000"):
        MELTDPOCollator(_processor(), PAD)(examples)


def test_missing_audio_raises_naming_the_row():
    examples = _examples()
    examples[1]["audio"] = None
    with pytest.raises(ValueError, match="row 1"):
        MELTDPOCollator(_processor(), PAD)(examples)


def test_row_with_fully_truncated_completion_raises():
    examples = _examples()
    with pytest.raises(ValueError, match="row 0"):
        MELTDPOCollator(_processor(), PAD, max_length=5)(examples)  # prompt alone is 5 tokens


def test_batch_with_missing_audio_placeholder_raises():
    examples = _examples()
    examples[1]["prompt_ids"] = [BOS, AUDIO_BOS, AUDIO_EOS, 5, 6]
    with pytest.raises(ValueError, match="row 1"):
        MELTDPOCollator(_processor(), PAD)(examples)


def _flac_audio(seconds: float, seed: int) -> dict:
    buffer = io.BytesIO()
    sf.write(buffer, _audio(seconds, seed)["array"], 16000, format="FLAC")
    return {"bytes": buffer.getvalue(), "path": None}


def test_collator_decodes_embedded_audio_bytes():
    examples = _examples()
    for example, (seconds, seed) in zip(examples, [(1.0, 0), (0.5, 1)]):
        example["audio"] = _flac_audio(seconds, seed)
    batch = MELTDPOCollator(_processor(), PAD)(examples)
    assert batch["input_features"].shape[0] == 4
    assert batch["features_attention_mask"].shape[0] == 4


def test_load_keeps_embedded_audio_undecoded(tmp_path):
    audio = _flac_audio(0.25, 0)
    audio_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    table = pa.table(
        {
            "prompt": pa.array(["<|audio|> a"], type=pa.string()),
            "chosen": pa.array(["x"], type=pa.string()),
            "rejected": pa.array(["y"], type=pa.string()),
            "audio": pa.array([audio], type=audio_type),
        }
    )
    info = DatasetInfo(
        features=Features(
            {
                "prompt": Value("string"),
                "chosen": Value("string"),
                "rejected": Value("string"),
                "audio": Audio(sampling_rate=16000),
            }
        )
    )
    Dataset(table, info=info).save_to_disk(tmp_path / "ds")
    loaded = load_dpo_dataset(tmp_path / "ds", "train")
    assert loaded.features["audio"].decode is False
    assert loaded[0]["audio"]["bytes"] == audio["bytes"]


def _rows():
    return [
        {
            "prompt": [{"role": "user", "content": "<|audio|> Transcribe."}],
            "chosen": "hello world",
            "rejected": "hello there",
            "audio": _audio(0.5, 0),
        },
        {
            "prompt": "<|audio|> Transcribe.",
            "chosen": "hello world",
            "rejected": "hello there",
            "audio": _audio(0.5, 1),
        },
    ]


RENDERED_PROMPT = (
    "<|im_start|>user\n<|audio_bos|><|audio|><|audio_eos|> Transcribe.<|im_end|>\n<|im_start|>assistant\n"
)


def test_conversational_prompt_is_rendered_to_strings():
    rows = _rows()[:1]
    rows[0]["chosen"] = "  hello world \n"
    ds = prepare_dpo_dataset(Dataset.from_list(rows), _processor())
    assert ds[0]["prompt"] == RENDERED_PROMPT
    assert ds[0]["chosen"] == "hello world<|im_end|>"
    assert ds[0]["rejected"] == "hello there<|im_end|>"
    assert "chat_template_kwargs" not in ds.column_names


def test_string_prompt_is_rendered_as_one_user_turn():
    ds = prepare_dpo_dataset(Dataset.from_list(_rows()[1:]), _processor())
    assert ds[0]["prompt"] == RENDERED_PROMPT
    assert (ds[0]["chosen"], ds[0]["rejected"]) == ("hello world<|im_end|>", "hello there<|im_end|>")
    assert "chat_template_kwargs" not in ds.column_names


def test_already_wrapped_prompt_is_left_alone():
    rows = _rows()[:1]
    rows[0]["prompt"][0]["content"] = "<|audio_bos|><|audio|><|audio_eos|> Transcribe."
    assert prepare_dpo_dataset(Dataset.from_list(rows), _processor())[0]["prompt"] == RENDERED_PROMPT


def _sft_input_ids(processor: MELTProcessor, text: str) -> list[int]:
    """The ids SFT feeds the model for one cut with this transcript and the ``_rows()`` instruction."""
    from lhotse import CutSet, MonoCut, Recording, SupervisionSegment

    from melt.training.data.audio.lhotse.dataset import SpeechToTextDataset

    buffer = io.BytesIO()
    sf.write(buffer, _audio(0.5, 0)["array"], 16000, format="WAV")
    cut = MonoCut(
        id="cut",
        start=0.0,
        duration=0.5,
        channel=0,
        recording=Recording.from_bytes(buffer.getvalue(), recording_id="cut"),
        supervisions=[SupervisionSegment(id="cut", recording_id="cut", start=0.0, duration=0.5, text=text)],
        custom={"tags": {"task": "asr", "lang": "en"}},
    )
    config = OmegaConf.create(
        {
            "apply_chat_template": True,
            "prompt_template_selection": "custom",
            "prompt_template": "{audio_token} Transcribe.",
        }
    )
    dataset = SpeechToTextDataset(processor, config, is_train=False, return_labels=False)
    return dataset[CutSet.from_cuts([cut])]["input_ids"][0].tolist()


def _trl_tokenise(prompt: str | list, processor: MELTProcessor) -> dict:
    """Prepare one row, then run TRL's own dataset tokenisation on it."""
    row = {"prompt": prompt, "chosen": "Hello World.", "rejected": "hello there", "audio": _audio(0.5, 0)}
    prepared = prepare_dpo_dataset(Dataset.from_list([row]), processor)
    args = SimpleNamespace(dataset_num_proc=None, max_length=512, truncation_mode="keep_start")
    trainer = SimpleNamespace(_tokenizer=processor.tokenizer)
    return DPOTrainer._prepare_dataset(trainer, prepared, processor.tokenizer, args, "train")[0]


ONE_TURN_PROMPTS = pytest.mark.parametrize(
    "prompt",
    ["<|audio|> Transcribe.", [{"role": "user", "content": "<|audio|> Transcribe."}]],
    ids=["string", "messages"],
)


@ONE_TURN_PROMPTS
def test_dpo_tokens_match_what_sft_trains_on(prompt):
    processor = _processor()
    tokenised = _trl_tokenise(prompt, processor)
    sft_ids = _sft_input_ids(processor, "hello there")
    turn_end = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    last_turn_end = max(i for i, token in enumerate(sft_ids) if token == turn_end)
    assert tokenised["prompt_ids"] + tokenised["rejected_ids"] == sft_ids[: last_turn_end + 1]


@ONE_TURN_PROMPTS
def test_dpo_sample_has_one_bos_and_one_turn_end(prompt):
    processor = _processor()
    tokenised = _trl_tokenise(prompt, processor)
    turn_end = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    for column in ("chosen_ids", "rejected_ids"):
        sample = tokenised["prompt_ids"] + tokenised[column]
        assert sample[0] == BOS and sample.count(BOS) == 1
        assert tokenised[column].count(turn_end) == 1 and tokenised[column][-1] == turn_end


def test_without_chat_template_string_rows_pass_through_with_one_warning(caplog):
    processor = _processor()
    processor.tokenizer.chat_template = None
    with caplog.at_level(logging.WARNING, logger="melt.training.dpo"):
        ds = prepare_dpo_dataset(Dataset.from_list(_rows()[1:] * 2), processor)
    assert ds[0]["prompt"] == "<|audio_bos|><|audio|><|audio_eos|> Transcribe."
    assert (ds[0]["chosen"], ds[0]["rejected"]) == ("hello world", "hello there")
    assert sum("no chat template" in record.getMessage() for record in caplog.records) == 1


def test_without_chat_template_a_conversational_prompt_raises():
    processor = _processor()
    processor.tokenizer.chat_template = None
    with pytest.raises(ValueError, match="row 0.*chat template"):
        prepare_dpo_dataset(Dataset.from_list(_rows()[:1]), processor)


def test_generation_prompt_unlike_the_assistant_turn_raises():
    processor = _processor()
    processor.tokenizer.chat_template = CHAT_TEMPLATE.replace(
        "assistant\\n' }}{%- endif", "assistant\\nthink\\n' }}{%- endif"
    )
    with pytest.raises(ValueError, match="row 0.*generation prompt"):
        prepare_dpo_dataset(Dataset.from_list(_rows()[:1]), processor)


def test_assistant_turn_that_does_not_end_with_eos_raises():
    processor = _processor()
    processor.tokenizer.eos_token = "</s>"
    with pytest.raises(ValueError, match="row 0.*eos_token"):
        prepare_dpo_dataset(Dataset.from_list(_rows()[:1]), processor)


@pytest.mark.parametrize(
    "bad, message",
    [
        (
            {"prompt": "<|audio|> a <|audio|> b", "chosen": "x", "rejected": "y", "audio": _audio(0.1, 0)},
            "exactly one",
        ),
        (
            {"prompt": "no placeholder", "chosen": "x", "rejected": "y", "audio": _audio(0.1, 0)},
            "exactly one",
        ),
        ({"prompt": "<|audio|>", "chosen": "", "rejected": "y", "audio": _audio(0.1, 0)}, "row 0"),
        ({"prompt": [{"content": "no role"}], "chosen": "x", "rejected": "y", "audio": _audio(0.1, 0)}, "row 0"),
        ({"prompt": "<|audio|>", "chosen": "x", "rejected": "y"}, "row 0"),
    ],
)
def test_bad_rows_raise_naming_the_row(bad, message):
    with pytest.raises(ValueError, match=message):
        prepare_dpo_dataset(Dataset.from_list([bad]), _processor())


def test_missing_split_raises_naming_path_and_split(tmp_path):
    Dataset.from_list(_rows()[1:]).save_to_disk(tmp_path / "ds")
    with pytest.raises(FileNotFoundError, match="nosuch"):
        load_dpo_dataset(tmp_path / "ds", "nosuch")


def test_load_returns_none_for_no_split(tmp_path):
    Dataset.from_list(_rows()[1:]).save_to_disk(tmp_path / "ds")
    assert load_dpo_dataset(tmp_path / "ds", None) is None


def _cfg(trainer=None, model=None):
    return OmegaConf.create(
        {
            "trainer": {"output_dir": "/tmp/out", "learning_rate": 1e-5, **(trainer or {})},
            "model": {"lora": {"enabled": False}, **(model or {})},
        }
    )


def test_section_reads_dataset_block_and_pass_through_keys():
    section = DPOSection.from_config({"dataset": {"path": "/d", "eval_split": "val"}, "beta": 0.1, "loss_type": "ipo"})
    assert (section.path, section.train_split, section.eval_split) == ("/d", "train", "val")
    assert section.config == {"beta": 0.1, "loss_type": "ipo"}


def test_unknown_dpo_key_raises():
    with pytest.raises(ValueError, match="btta"):
        DPOSection.from_config({"dataset": {"path": "/d"}, "btta": 0.1})


def test_non_dpo_config_key_in_pass_through_raises():
    with pytest.raises(ValueError, match="nope"):
        build_dpo_config(_cfg(), DPOSection.from_config({"dataset": {"path": "/d"}, "nope": 1}))


def test_config_fields_reach_dpo_config():
    args = build_dpo_config(
        _cfg(), DPOSection.from_config({"dataset": {"path": "/d"}, "beta": 0.1, "loss_type": "ipo", "max_length": 512})
    )
    assert (args.output_dir, args.beta, args.loss_type, args.max_length, args.learning_rate) == (
        "/tmp/out",
        0.1,
        ["ipo"],
        512,
        1e-5,
    )


def test_keys_of_other_entrypoints_are_dropped_silently():
    trainer = {k: True for k in ("predict_with_generate", "overwrite_output_dir", "ddp_gradient_as_bucket_view")}
    trainer.update(generation_max_length=8, generation_num_beams=1)
    assert (
        build_dpo_config(_cfg(trainer), DPOSection.from_config({"dataset": {"path": "/d"}})).remove_unused_columns
        is False
    )


def test_unknown_trainer_key_raises():
    with pytest.raises(ValueError, match="fake_knob"):
        build_dpo_config(_cfg({"fake_knob": 1}), DPOSection.from_config({"dataset": {"path": "/d"}}))


@pytest.mark.parametrize("trainer", [{"remove_unused_columns": True}, {"precompute_ref_log_probs": True}])
def test_refused_trainer_settings_raise(trainer):
    with pytest.raises(ValueError, match=next(iter(trainer))):
        build_dpo_config(_cfg(trainer), DPOSection.from_config({"dataset": {"path": "/d"}}))


def test_lora_raises():
    with pytest.raises(ValueError, match="lora"):
        build_dpo_config(_cfg(model={"lora": {"enabled": True}}), DPOSection.from_config({"dataset": {"path": "/d"}}))


@pytest.mark.parametrize("where", ["trainer", "dpo"])
def test_keep_end_truncation_is_refused(where):
    if where == "trainer":
        cfg = _cfg({"truncation_mode": "keep_end"})
        section = DPOSection.from_config({"dataset": {"path": "/d"}})
    else:
        cfg = _cfg()
        section = DPOSection.from_config({"dataset": {"path": "/d"}, "truncation_mode": "keep_end"})
    with pytest.raises(ValueError, match="keep_start"):
        build_dpo_config(cfg, section)


def test_same_key_in_trainer_and_dpo_raises():
    with pytest.raises(ValueError, match="max_length"):
        build_dpo_config(
            _cfg({"max_length": 1024}),
            DPOSection.from_config({"dataset": {"path": "/d"}, "max_length": 512}),
        )


def _dpo_args(tmp_path, **over):
    return DPOConfig(
        output_dir=str(tmp_path),
        use_cpu=True,
        report_to=[],
        remove_unused_columns=False,
        dataset_num_proc=1,
        gradient_checkpointing=False,
        per_device_train_batch_size=2,
        max_steps=2,
        save_strategy="steps",
        save_steps=1,
        **over,
    )


def _trainer(tmp_path, adapter_type="mlp", **over):
    processor = _processor()
    cfg = OmegaConf.create({"optimization": {"adapter_lr": 1e-3, "adam_beta1": 0.9, "adam_beta2": 0.95}})
    rows = _rows()
    ds = prepare_dpo_dataset(Dataset.from_list([rows[0], rows[0] | {"audio": _audio(0.25, 3)}]), processor)
    policy, reference = MELTDPOModel(_tiny_model(adapter_type=adapter_type)), None
    reference = copy.deepcopy(policy)
    return MELTDPOTrainer(
        model=policy,
        ref_model=reference,
        args=_dpo_args(tmp_path, **over),
        config=cfg,
        processor=processor,
        train_dataset=ds,
        data_collator=MELTDPOCollator(processor, PAD),
        processing_class=processor.tokenizer,
    )


def test_optimizer_has_one_group_per_trainable_component(tmp_path):
    trainer = _trainer(tmp_path)
    trainer.create_optimizer()
    assert [g["lr"] for g in trainer.optimizer.param_groups] == [1e-3]  # only the adapter trains


def test_trainer_requires_explicit_ref_model(tmp_path):
    processor = _processor()
    cfg = OmegaConf.create({"optimization": {"adapter_lr": 1e-3, "adam_beta1": 0.9, "adam_beta2": 0.95}})
    rows = _rows()
    ds = prepare_dpo_dataset(Dataset.from_list([rows[0]]), processor)
    with pytest.raises(ValueError, match="ref_model"):
        MELTDPOTrainer(
            model=MELTDPOModel(_tiny_model()),
            ref_model=None,
            args=_dpo_args(tmp_path),
            config=cfg,
            processor=processor,
            train_dataset=ds,
            data_collator=MELTDPOCollator(processor, PAD),
            processing_class=processor.tokenizer,
        )


def test_loss_source_is_trl():
    import melt.training.dpo as module

    assert issubclass(MELTDPOTrainer, DPOTrainer)
    code = "\n".join(line for line in inspect.getsource(module).splitlines() if not line.strip().startswith("#"))
    assert "logsigmoid" not in code


def test_training_runs_and_loss_is_finite(tmp_path):
    trainer = _trainer(tmp_path)
    assert math.isfinite(trainer.train().training_loss)


def test_moe_adapter_adds_its_balancing_term(tmp_path):
    plain = _trainer(tmp_path, adapter_type="moe")
    policy = plain.model
    inputs = plain.data_collator([plain.train_dataset[0]])
    loss = plain.compute_loss(plain.model, dict(inputs))
    aux = policy.last_aux_loss
    assert aux is not None
    trl_only = DPOTrainer.compute_loss(plain, plain.model, dict(inputs))
    assert torch.allclose(loss, trl_only + 0.1 * aux, atol=1e-6)


def test_moe_router_stats_accumulate_reduce_and_log(tmp_path, monkeypatch):
    trainer = _trainer(tmp_path, adapter_type="moe")
    adapter = trainer._get_moe_adapter()
    assert adapter is trainer.model.melt.audio_stack.adapter.adapter

    inputs = dict(trainer.data_collator([trainer.train_dataset[0]]))
    trainer.current_gradient_accumulation_steps = 1
    trainer.training_step(trainer.model, inputs)
    aux, entropy = adapter.aux_loss.detach().clone(), adapter.router_entropy.detach().clone()
    assert aux is not None and entropy is not None
    assert trainer._router_stats_count.item() == 1
    assert torch.allclose(trainer._router_stats_sum[0], aux)
    assert torch.allclose(trainer._router_stats_sum[1], entropy)

    # Simulate two identical ranks: all_reduce doubles both sum and count, so
    # the mean is unchanged, and the accumulators must be zeroed afterwards.
    ops = []
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)

    def fake_all_reduce(tensor, op=torch.distributed.ReduceOp.SUM, group=None, async_op=False):
        ops.append(op)
        tensor.mul_(2)

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    logs = {"loss": 1.0}
    trainer.log(logs)
    assert ops == [torch.distributed.ReduceOp.SUM, torch.distributed.ReduceOp.SUM]
    assert logs["train_router/aux_loss"] == pytest.approx(aux.item(), rel=1e-5)
    assert logs["train_router/entropy"] == pytest.approx(entropy.item(), rel=1e-5)
    assert trainer._router_stats_sum.tolist() == [0.0, 0.0]
    assert trainer._router_stats_count.item() == 0
    eval_logs = {"eval_loss": 0.5}
    trainer.log(eval_logs)
    assert not any(k.startswith("train_router/") for k in eval_logs)


def test_training_rows_include_router_stats_and_trl_metrics(tmp_path):
    trainer = _trainer(tmp_path, adapter_type="moe", logging_steps=1)
    trainer.train()
    rows = [row for row in trainer.state.log_history if "loss" in row]
    assert rows
    for row in rows:
        assert "train_router/aux_loss" in row and "train_router/entropy" in row
        assert "rewards/accuracies" in row


def test_mlp_adapter_logs_no_router_stats(tmp_path):
    trainer = _trainer(tmp_path)
    assert getattr(trainer._get_moe_adapter(), "router_entropy", None) is None
    trainer.current_gradient_accumulation_steps = 1
    trainer.training_step(trainer.model, dict(trainer.data_collator([trainer.train_dataset[0]])))
    assert trainer._router_stats_sum is None and trainer._router_stats_count is None
    logs = {"loss": 1.0}
    trainer.log(logs)
    assert not any(k.startswith("train_router/") for k in logs)


def test_moe_step_without_valid_frames_logs_no_router_stats(tmp_path):
    trainer = _trainer(tmp_path, adapter_type="moe")
    adapter = trainer._get_moe_adapter()
    with torch.no_grad():
        adapter(
            torch.zeros(1, 4, adapter.router.in_features // adapter.stack_factor),
            attention_mask=torch.zeros(1, 4, dtype=torch.long),
        )
    assert adapter.aux_loss is None and adapter.router_entropy is None
    trainer._accumulate_router_stats()
    assert trainer._router_stats_sum is None and trainer._router_stats_count is None
    logs = {"loss": 1.0}
    trainer.log(logs)
    assert not any(k.startswith("train_router/") for k in logs)


def test_gpu_peak_gb_is_logged_on_training_rows_and_peak_reset(tmp_path, monkeypatch):
    trainer = _trainer(tmp_path)
    resets = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 2 * 1024**3)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: resets.append(True))

    logs = {"loss": 1.0}
    trainer.log(logs)
    assert logs["gpu_peak_gb"] == pytest.approx(2.0)
    assert len(resets) == 1

    eval_logs = {"eval_loss": 0.5}
    trainer.log(eval_logs)
    assert "gpu_peak_gb" not in eval_logs
    assert len(resets) == 1


def test_mlp_adapter_adds_nothing(tmp_path):
    trainer = _trainer(tmp_path)
    inputs = trainer.data_collator([trainer.train_dataset[0]])
    ours = trainer.compute_loss(trainer.model, dict(inputs))
    trl_only = DPOTrainer.compute_loss(trainer, trainer.model, dict(inputs))
    assert torch.equal(ours, trl_only)


def test_saved_model_loads_back_identically(tmp_path):
    trainer = _trainer(tmp_path)
    out = tmp_path / "final"
    trainer.save_model(str(out))
    assert verify_saved_weights(out)
    verify_saved_processor(trainer.processor, out)
    assert (out / "training_config.yaml").is_file()
    reloaded = MELTForCausalLM.from_pretrained(out)
    reloaded_state = reloaded.state_dict()
    for name, param in trainer.model.melt.named_parameters():
        assert torch.equal(reloaded_state[name], param.detach())


def test_resume_restores_the_weights(tmp_path):
    trainer = _trainer(tmp_path)
    trainer.train()
    ckpt = sorted(tmp_path.glob("checkpoint-*"))[-1]
    saved = next(p for p in trainer.model.melt.audio_stack.adapter.parameters()).detach().clone()
    with torch.no_grad():
        next(p for p in trainer.model.melt.audio_stack.adapter.parameters()).add_(1.0)
    fresh = _trainer(tmp_path)
    fresh._load_from_checkpoint(str(ckpt))
    assert torch.equal(next(p for p in fresh.model.melt.audio_stack.adapter.parameters()), saved)


def test_dry_run_prints_config_and_touches_no_model(monkeypatch, capsys):
    from melt.training import train_dpo

    monkeypatch.setenv("OUTPUT_DIR", "/tmp/out")
    monkeypatch.setattr(train_dpo, "main", lambda cfg: pytest.fail("main must not run"))
    cfg = train_dpo.load_layered_config(
        ["--config", str(REPO_ROOT / "projects/dpo/dpo.yaml"), "--run.dry_run", "true"]
    )
    train_dpo.run(cfg)
    assert "exp_name" in capsys.readouterr().out


def test_run_refuses_a_config_without_a_checkpoint(monkeypatch):
    from melt.training import train_dpo

    monkeypatch.setenv("OUTPUT_DIR", "/tmp/out")
    cfg = train_dpo.load_layered_config(
        ["--config", str(REPO_ROOT / "projects/dpo/dpo.yaml"), "--dpo.dataset.path", "/nonexistent"]
    )
    with pytest.raises(ValueError, match="model.ckpt"):
        train_dpo.run(cfg)


def test_shipped_config_parses_and_is_accepted(monkeypatch):
    from melt.training import train_dpo

    monkeypatch.setenv("OUTPUT_DIR", "/tmp/out")
    cfg = train_dpo.load_layered_config(
        [
            "--config",
            str(REPO_ROOT / "projects/dpo/dpo.yaml"),
            "--model.ckpt",
            "/x",
            "--dpo.dataset.path",
            "/d",
        ]
    )
    section = DPOSection.from_config(cfg.get("dpo"))
    args = build_dpo_config(cfg, section)
    assert args.remove_unused_columns is False and section.path == "/d"
    assert section.eval_split is not None or str(args.eval_strategy) == "IntervalStrategy.NO"
    assert args.num_train_epochs is not None and args.max_steps is not None
    assert args.lr_scheduler_kwargs == {"min_lr_rate": 0.1}


def _main_harness(monkeypatch, tmp_path, *, report_to="wandb", distributed=False):
    """Mock the external edges of train_dpo.main (wandb, model, dist)."""
    from types import SimpleNamespace

    from melt.training import train_dpo

    events = []
    artifacts = []
    init_calls = []
    config_updates = []

    class FakeArtifact:
        def __init__(self, name, type=None, description=None):
            self.name, self.type, self.description = name, type, description
            self.files = []

        def add_file(self, path):
            self.files.append(path)

    def fake_init(**kwargs):
        init_calls.append(kwargs)
        return SimpleNamespace(id="run123")

    monkeypatch.setattr(train_dpo.wandb, "init", fake_init)
    monkeypatch.setattr(train_dpo.wandb, "run", SimpleNamespace(id="run123"), raising=False)
    monkeypatch.setattr(
        train_dpo.wandb,
        "config",
        SimpleNamespace(update=lambda kw, **kwargs: config_updates.append(kw)),
        raising=False,
    )
    monkeypatch.setattr(train_dpo.wandb, "Artifact", FakeArtifact)
    monkeypatch.setattr(train_dpo.wandb, "log_artifact", lambda artifact: (artifacts.append(artifact), events.append("log_artifact")))

    monkeypatch.setattr(torch.distributed, "init_process_group", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: events.append("barrier"))
    if distributed:
        monkeypatch.setattr(train_dpo.ddp, "is_distributed", lambda: True)
        monkeypatch.setattr(train_dpo.ddp, "get_world_size", lambda: 2)

    def fake_build_trainer(cfg, args, section):
        events.append("build_trainer")
        return SimpleNamespace(
            train=lambda resume_from_checkpoint=None: SimpleNamespace(training_loss=0.0),
            save_model=lambda out: None,
        )

    monkeypatch.setattr(train_dpo, "build_trainer", fake_build_trainer)
    monkeypatch.setattr(train_dpo, "_resolve_checkpoint", lambda cfg, args: None)

    output_dir = tmp_path / "out"
    cfg = OmegaConf.create(
        {
            "run": {"exp_name": "dpo-test", "step_profile": {}},
            "model": {"ckpt": "/ckpt"},
            "trainer": {"output_dir": str(output_dir), "report_to": report_to},
            "dpo": {"dataset": {"path": "/d"}},
        }
    )
    return cfg, output_dir / "resolved_config.json", events, artifacts, init_calls, config_updates


def test_main_uploads_resolved_config_artifact(monkeypatch, tmp_path):
    from melt.training import train_dpo

    cfg, config_path, events, artifacts, init_calls, config_updates = _main_harness(
        monkeypatch, tmp_path, distributed=True
    )
    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    train_dpo.main(cfg)

    assert events[:3] == ["build_trainer", "barrier", "log_artifact"]
    assert config_path.is_file()
    written = json.loads(config_path.read_text())
    assert written == init_calls[0]["config"]
    assert written["world_size"] == 2 and written["is_distributed"] is True
    assert config_updates == [{"slurm_job_id": "12345"}]
    assert len(artifacts) == 1
    artifact = artifacts[0]
    assert artifact.name == "config-run123" and artifact.type == "config"
    assert artifact.description == "Resolved training configuration after env var expansion and CLI overrides"
    assert artifact.files == [str(config_path)]


def test_main_skips_wandb_and_config_when_report_to_excludes_it(monkeypatch, tmp_path):
    from melt.training import train_dpo

    cfg, config_path, events, artifacts, init_calls, _ = _main_harness(
        monkeypatch, tmp_path, report_to=["none"], distributed=True
    )
    train_dpo.main(cfg)

    assert events == ["build_trainer", "barrier"]
    assert not config_path.exists()
    assert artifacts == [] and init_calls == []


def _preflight_module():
    spec = importlib.util.spec_from_file_location("preflight", REPO_ROOT / "projects/dpo/preflight.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tokenize_ids(tokenizer, prompt):
    from trl.data_utils import _tokenize

    return _tokenize(tokenizer, prompt)["input_ids"]


def test_preflight_counts_trimmed_prompts_and_lengths():
    preflight = _preflight_module().preflight
    processor = _processor()
    rows = _rows()[:1] * 3
    report = preflight(Dataset.from_list(rows), processor, max_length=None)
    assert report["rows"] == 3 and report["identical_pairs"] == 0
    prepared = prepare_dpo_dataset(Dataset.from_list(rows), processor)
    expected = max(len(_tokenize_ids(processor.tokenizer, row["prompt"])) for row in prepared)
    assert report["max_prompt_tokens"] == expected
    assert report["trimmed_prompt_rows"] == 0


def test_preflight_decodes_the_first_row():
    decoded = _preflight_module().decoded_first_row(Dataset.from_list(_rows()[:1]), _processor())
    assert decoded["first_row_prompt"].startswith("<s>") and "<|im_start|>" in decoded["first_row_prompt"]
    assert "hello world" in decoded["first_row_chosen"] and "<|im_end|>" in decoded["first_row_chosen"]
    assert "<|im_start|>" not in decoded["first_row_chosen"]


def test_preflight_reports_identical_pairs():
    preflight = _preflight_module().preflight
    rows = _rows()[:1]
    rows[0]["rejected"] = rows[0]["chosen"]
    assert preflight(Dataset.from_list(rows), _processor(), max_length=None)["identical_pairs"] == 1


def test_preflight_flags_rows_whose_audio_token_would_be_truncated():
    preflight = _preflight_module().preflight
    report = preflight(Dataset.from_list(_rows()[:1]), _processor(), max_length=2)
    assert report["truncated_audio_rows"] == 1


def test_cli_exits_nonzero_on_truncated_audio(tmp_path, capsys):
    Dataset.from_list(_rows()[:1]).save_to_disk(tmp_path / "ds")
    processor = _processor()
    processor.save_pretrained(tmp_path / "ckpt")
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "projects/dpo/preflight.py"),
            "--dataset",
            str(tmp_path / "ds"),
            "--config",
            str(REPO_ROOT / "projects/dpo/dpo.yaml"),
            "--model.ckpt",
            str(tmp_path / "ckpt"),
            "--dpo.max_length",
            "2",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0 and "truncated_audio_rows" in proc.stdout
    assert "first_row_prompt: '<s>" in proc.stdout and "first_row_chosen: " in proc.stdout
