"""DPO training for a MELT checkpoint on TRL's ``DPOTrainer``.

TRL's fused LM head replaces ``model.forward`` with a function that calls
``model.base_model(...)`` and projects the returned hidden states through
``model.get_output_embeddings()`` without materialising full-vocabulary logits.
A bare :class:`~melt.modeling.MELTForCausalLM` cannot be patched that way: its
``base_model`` resolves to itself, and the audio merge lives in its own
``forward``, which the fused path bypasses. :class:`MELTDPOModel` is the thin
adapter that gives the fused head the two-entry interface it expects while
running MELT's text embedding, audio merge and decoder steps underneath.
"""

import io
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from datasets import Audio, Dataset, DatasetDict, load_dataset
from omegaconf import DictConfig, OmegaConf
from torch import nn
from trl import DPOConfig
from trl.trainer.dpo_trainer import DataCollatorForPreference, DPOTrainer

from transformers.modeling_outputs import BaseModelOutputWithPast

from ..logging_utils import get_logger
from ..modeling import MELTForCausalLM, MELTProcessor
from .config import expand_env_vars, save_config, trainer_args_dict
from .save_checks import (
    verify_saved_processor,
    verify_saved_weights,
    warn_if_transformers_drops_tokenizer_legacy,
    write_tokenizer_legacy,
)
from .trainer import MELTTrainer


logger = get_logger(__name__)


class MELTDPOModel(nn.Module):
    """MELT behind the two-entry interface TRL's fused LM head expects."""

    def __init__(self, melt: MELTForCausalLM):
        super().__init__()
        self._melt = melt
        self.last_aux_loss: torch.Tensor | None = None

    @property
    def melt(self) -> MELTForCausalLM:
        return self._melt

    def get_input_embeddings(self):
        return self._melt.get_input_embeddings()

    def get_output_embeddings(self):
        return self._melt.get_output_embeddings()

    def base_model(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        input_features: torch.Tensor | None = None,
        features_attention_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> BaseModelOutputWithPast:
        """Run MELT's embeddings, optional audio merge and decoder; realign to the token grid."""
        melt = self._melt
        embs = melt._get_text_embeddings(input_ids)

        if input_features is not None:
            encoder_hidden_states, encoder_outputs_mask, audio_lengths, aux_loss = melt._get_audio_embeddings(
                input_features=input_features,
                features_attention_mask=features_attention_mask,
                output_attentions=False,
                output_hidden_states=False,
                return_dict=True,
            )
            embs, attention_mask, _ = melt._merge_embeddings(
                decoder_input_embs=embs,
                encoder_hidden_states=encoder_hidden_states,
                encoder_outputs_mask=encoder_outputs_mask,
                audio_lengths=audio_lengths,
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=None,
            )
            self.last_aux_loss = aux_loss if torch.is_grad_enabled() else None
        else:
            self.last_aux_loss = None

        # ``text_decoder`` is a ForCausalLM; its decoder backbone returns last_hidden_state.
        hidden = melt.text_decoder.get_decoder()(
            inputs_embeds=embs,
            attention_mask=attention_mask,
            use_cache=False,
        ).last_hidden_state
        # The merged sequence is left-padded to M >= W; the last W columns align
        # with the token grid where the completion tokens sit.
        width = input_ids.shape[1]
        assert hidden.shape[1] >= width, (
            f"merged hidden width {hidden.shape[1]} is smaller than the token grid width {width}; "
            "a batch whose rows all have zero audio frames would shift every prediction by one"
        )
        return BaseModelOutputWithPast(last_hidden_state=hidden[:, -width:])

    def forward(self, *args, **kwargs):
        raise RuntimeError(
            "MELTDPOModel.forward is only a placeholder; TRL's add_fused_lm_head must patch it "
            "and call it with fused_lm_head=True."
        )

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name == "_melt":
                raise
            return getattr(self._melt, name)


def _decode_audio(audio: dict) -> tuple[np.ndarray, int]:
    """Return ``(samples, sampling_rate)`` from a pre-decoded or embedded-audio dict."""
    array = audio.get("array")
    if array is not None:
        return np.asarray(array), int(audio.get("sampling_rate", 0))
    data = audio.get("bytes")
    if data is not None:
        samples, sampling_rate = sf.read(io.BytesIO(data), dtype="float32")
        return samples, int(sampling_rate)
    path = audio.get("path")
    if path:
        samples, sampling_rate = sf.read(str(path), dtype="float32")
        return samples, int(sampling_rate)
    raise ValueError("audio has neither an array nor embedded bytes/path")


def _disable_audio_decoding(dataset: Dataset) -> Dataset:
    """Keep embedded audio as bytes: datasets 5.x otherwise needs torchcodec to decode."""
    features = getattr(dataset, "features", None)
    if features is not None and "audio" in features:
        feature = features["audio"]
        if isinstance(feature, Audio) and feature.decode:
            return dataset.cast_column("audio", Audio(decode=False))
    return dataset


class MELTDPOCollator(DataCollatorForPreference):
    """TRL's preference collator plus featurised audio for each row.

    Examples carry ``prompt_ids``, ``chosen_ids``, ``rejected_ids`` and an
    ``audio`` dict (16 kHz). The audio features are duplicated in step with
    TRL's ``[chosen, rejected]`` batch order.
    """

    def __init__(
        self,
        processor: MELTProcessor,
        pad_token_id: int,
        max_length: int | None = None,
        truncation_mode: str = "keep_start",
    ):
        super().__init__(pad_token_id=pad_token_id, max_length=max_length, truncation_mode=truncation_mode)
        self.processor = processor

    def __call__(self, examples: list[dict]) -> dict[str, torch.Tensor]:
        arrays = []
        for i, example in enumerate(examples):
            audio = example.get("audio")
            if not audio:
                raise ValueError(f"row {i}: missing audio")
            try:
                array, sampling_rate = _decode_audio(audio)
            except Exception as exc:
                raise ValueError(f"row {i}: could not decode audio: {exc}") from exc
            if sampling_rate != 16000:
                raise ValueError(f"row {i}: sampling_rate must be 16000, got {sampling_rate}")
            if array is None or len(array) == 0:
                raise ValueError(f"row {i}: missing audio")
            arrays.append(array)

        batch = super().__call__(examples)
        n = len(examples)
        for i in range(n):
            if int(batch["completion_mask"][i].sum()) == 0:
                raise ValueError(f"row {i}: no completion token survives max_length")
            if int(batch["completion_mask"][n + i].sum()) == 0:
                raise ValueError(f"row {i}: no completion token survives max_length")

        audio_inputs, _ = self.processor._process_audio(
            [[array] for array in arrays],
            is_batched=True,
            audio_kwargs={"sampling_rate": 16000, "return_attention_mask": True, "return_tensors": "pt"},
        )
        input_features = audio_inputs["input_features"]
        batch["input_features"] = torch.cat([input_features, input_features])
        features_attention_mask = audio_inputs.get("features_attention_mask")
        if features_attention_mask is not None:
            batch["features_attention_mask"] = torch.cat([features_attention_mask, features_attention_mask])

        for batch_index in range(batch["input_ids"].shape[0]):
            placeholder_count = int((batch["input_ids"][batch_index] == self.processor.audio_token_id).sum())
            if placeholder_count != 1:
                example_index = batch_index % n
                response = "chosen" if batch_index < n else "rejected"
                raise ValueError(
                    f"row {example_index} ({response}): input_ids must contain exactly one audio placeholder, "
                    f"got {placeholder_count}"
                )
        return {k: v for k, v in batch.items() if torch.is_tensor(v)}


def load_dpo_dataset(path: str | Path, split: str | None) -> Dataset | None:
    """Load one split of an HF preference dataset, or ``None`` when no split is requested.

    A directory saved with ``Dataset.save_to_disk`` (it has ``state.json``) is
    loaded with ``Dataset.load_from_disk``; anything else goes through
    ``datasets.load_dataset``. A missing split raises ``FileNotFoundError``
    naming the path and the split.
    """
    if split is None:
        return None
    path = Path(path)
    loaded = Dataset.load_from_disk(str(path)) if (path / "state.json").is_file() else load_dataset(str(path))
    if isinstance(loaded, DatasetDict):
        if split not in loaded:
            raise FileNotFoundError(f"Split {split!r} not found in dataset at {path}")
        return _disable_audio_decoding(loaded[split])
    if split != "train":
        raise FileNotFoundError(f"Split {split!r} not found in dataset at {path}")
    return _disable_audio_decoding(loaded)


def _validate_dpo_row(row: dict, index: int, processor: MELTProcessor) -> bool:
    """Validate one row; return whether its prompt is conversational."""
    prompt = row.get("prompt")
    if isinstance(prompt, str):
        conversational = False
        texts = [prompt]
    elif (
        isinstance(prompt, list)
        and prompt
        and all(
            isinstance(message, dict)
            and isinstance(message.get("role"), str)
            and isinstance(message.get("content"), str)
            for message in prompt
        )
    ):
        conversational = True
        texts = [message["content"] for message in prompt]
    else:
        raise ValueError(f"row {index}: prompt must be a string or a list of role/content message dicts")

    audio_count = sum(text.count(processor.audio_token) for text in texts)
    if audio_count != 1:
        raise ValueError(f"row {index}: prompt must contain exactly one {processor.audio_token}, got {audio_count}")

    for column in ("chosen", "rejected"):
        value = row.get(column)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"row {index}: {column} must be a non-empty string")
    return conversational


def prepare_dpo_dataset(dataset: Dataset, processor: MELTProcessor) -> Dataset:
    """Validate a preference dataset and render each row as SFT renders it.

    SFT trains on the chat template's text, tokenised by a normal tokenizer call
    that adds BOS. TRL tokenises that way only for plain strings, so ``prompt``,
    ``chosen`` and ``rejected`` all come out as strings: the template's
    generation prompt (a string ``prompt`` is one user turn) with the audio
    placeholder wrapped in its bos/eos tokens, and the rest of each rendered
    assistant turn up to its end-of-turn token. Without a chat template, string
    prompts and their responses are used as they are.
    """
    required = ("prompt", "chosen", "rejected", "audio")
    missing = [column for column in required if column not in dataset.column_names]
    if missing:
        raise ValueError(f"row 0: dataset is missing required column(s) {missing}")

    tokenizer = processor.tokenizer
    has_template = bool(getattr(tokenizer, "chat_template", None))
    for i, row in enumerate(dataset):
        if _validate_dpo_row(row, i, processor) and not has_template:
            raise ValueError(f"row {i}: a conversational prompt needs a chat template, and the tokenizer has none")
    if not has_template:
        logger.warning("The tokenizer has no chat template: DPO prompts and responses are used as they are.")

    def render(messages: list[dict], add_generation_prompt: bool) -> str:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt, enable_thinking=False
        )

    def transform(row: dict, index: int) -> dict:
        out = {**row}
        prompt = row["prompt"]
        if has_template:
            messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
            prompt = render(messages, add_generation_prompt=True)
            for column in ("chosen", "rejected"):
                answer = {"role": "assistant", "content": row[column].strip()}
                full = render([*messages, answer], add_generation_prompt=False)
                if not full.startswith(prompt):
                    raise ValueError(
                        f"row {index}: the chat template renders the generation prompt differently from an "
                        "assistant turn"
                    )
                out[column] = full[len(prompt) :].rstrip()
                # TRL appends eos_token to a response that does not end with it.
                if tokenizer.eos_token and not out[column].endswith(tokenizer.eos_token):
                    raise ValueError(
                        f"row {index}: the rendered {column} turn does not end with the tokenizer's eos_token "
                        f"{tokenizer.eos_token!r}"
                    )
        if processor.audio_bos_token not in prompt:
            prompt = processor._surround_bos_eos_mm_tokens(prompt)
        out["prompt"] = prompt
        return out

    return dataset.map(transform, with_indices=True)


_DPO_FIELDS = frozenset(DPOConfig.__dataclass_fields__)
_DROP_TRAINER_KEYS = frozenset(
    {
        "predict_with_generate",
        "generation_max_length",
        "generation_num_beams",
        "generation_config",
        "overwrite_output_dir",
        "ddp_gradient_as_bucket_view",
    }
)
# Present in melt.training.config's layered defaults; trainer_args_dict drops it
# for Seq2SeqTrainingArguments, so DPO drops it the same way.
_LEGACY_TRAINER_KEYS = frozenset({"group_by_length"})


@dataclass(frozen=True)
class DPOSection:
    """The validated ``dpo:`` section of a DPO run config."""

    path: str
    train_split: str = "train"
    eval_split: str | None = None
    config: dict = field(default_factory=dict)

    @classmethod
    def from_config(cls, section: DictConfig | dict | None) -> "DPOSection":
        """Build from the ``dpo:`` config section; unknown keys are an error."""
        if section is None:
            values: dict = {}
        elif isinstance(section, DictConfig):
            values = OmegaConf.to_container(section, resolve=True)
        else:
            values = dict(section)
        dataset = values.pop("dataset", None)
        if isinstance(dataset, DictConfig):
            dataset = OmegaConf.to_container(dataset, resolve=True)
        if not isinstance(dataset, dict):
            raise ValueError("dpo.dataset must be a mapping with a 'path' key")
        unknown_dataset = sorted(set(dataset) - {"path", "train_split", "eval_split"})
        if unknown_dataset:
            raise ValueError(f"Unknown dpo.dataset.* key(s) {unknown_dataset}; expected path/train_split/eval_split")
        path = dataset.get("path")
        if not isinstance(path, str) or not path:
            raise ValueError("dpo.dataset.path is required and must be a non-empty string")
        train_split = dataset.get("train_split", "train")
        if not isinstance(train_split, str) or not train_split:
            raise ValueError(f"dpo.dataset.train_split must be a non-empty string, got {train_split!r}")
        eval_split = dataset.get("eval_split", None)
        if eval_split is not None and (not isinstance(eval_split, str) or not eval_split):
            raise ValueError(f"dpo.dataset.eval_split must be a string or null, got {eval_split!r}")
        unknown = sorted(set(values) - _DPO_FIELDS)
        if unknown:
            raise ValueError(f"Unknown dpo.* key(s) {unknown}; expected DPOConfig fields")
        return cls(path=path, train_split=train_split, eval_split=eval_split, config=values)


def build_dpo_config(cfg: DictConfig, section: DPOSection) -> DPOConfig:
    """Turn the ``trainer:`` and ``dpo:`` sections into a TRL ``DPOConfig``."""
    model_cfg = cfg.get("model", None)
    if model_cfg is not None and model_cfg.get("lora", None) is not None and model_cfg.lora.get("enabled", False):
        raise ValueError("model.lora.enabled is not supported by DPO training: the adapter does not wrap PEFT")

    trainer_cfg = cfg.get("trainer", {})
    if isinstance(trainer_cfg, DictConfig):
        raw_trainer = OmegaConf.to_container(trainer_cfg, resolve=True)
    else:
        raw_trainer = dict(trainer_cfg)
    unknown = sorted(
        key
        for key in raw_trainer
        if key not in _DPO_FIELDS and key not in _DROP_TRAINER_KEYS and key not in _LEGACY_TRAINER_KEYS
    )
    if unknown:
        raise ValueError(f"Unknown trainer.* key(s) {unknown}; expected DPOConfig fields")

    trainer_args = trainer_args_dict(cfg)
    values = {
        key: trainer_args.get(key, value)
        for key, value in raw_trainer.items()
        if key in _DPO_FIELDS and key not in _DROP_TRAINER_KEYS
    }
    for key, value in trainer_args.items():
        if key in _DPO_FIELDS and key not in _DROP_TRAINER_KEYS and key not in values:
            values[key] = value
    overlap = sorted(set(values) & set(section.config))
    if overlap:
        raise ValueError(f"Key(s) {overlap} are set in both trainer: and dpo:; set each key in one place")
    merged = {**values, **section.config}

    # melt.training.config's layered defaults set these to null for the Lhotse
    # trainer; DPOConfig needs its numeric defaults (3.0 epochs / max_steps -1).
    for key in ("num_train_epochs", "max_steps"):
        if key in merged and merged[key] is None:
            merged.pop(key)

    if merged.get("truncation_mode", "keep_start") != "keep_start":
        raise ValueError(
            "truncation_mode must be 'keep_start': 'keep_end' truncates from the start, which can drop the "
            "<|audio|> placeholder while the audio features stay in the batch, silently ignoring the audio"
        )
    if merged.get("remove_unused_columns") is True:
        raise ValueError("trainer.remove_unused_columns must be false: the audio column must reach the collator")
    merged["remove_unused_columns"] = False
    if merged.get("precompute_ref_log_probs"):
        raise ValueError("precompute_ref_log_probs=true is not supported: it bypasses the audio collator")

    output_dir = merged.pop("output_dir", raw_trainer.get("output_dir"))
    if output_dir is None:
        raise ValueError("trainer.output_dir is required")
    output_dir = expand_env_vars(output_dir)

    # TRL defaults bf16 to true; on a CPU-only host transformers rejects that
    # unless use_cpu is set. On a GPU host this branch is a no-op.
    bf16 = merged.get("bf16")
    if bf16 is None:
        bf16 = not merged.get("fp16", False)
    if bf16 and "use_cpu" not in merged and not torch.cuda.is_available():
        merged["use_cpu"] = True

    return DPOConfig(output_dir=output_dir, **merged)


class MELTDPOTrainer(DPOTrainer):
    """TRL's ``DPOTrainer`` wired to MELT's optimizer groups, aux loss and saving."""

    def __init__(
        self,
        model: MELTDPOModel,
        ref_model: MELTDPOModel | None,
        args: DPOConfig,
        config: DictConfig,
        processor: MELTProcessor,
        **kwargs,
    ):
        if ref_model is None:
            raise ValueError(
                "ref_model must be provided: DPO needs an explicit reference copy of the starting checkpoint, "
                "and TRL's default loader cannot construct a MELT model"
            )
        self.config = config
        self.processor = processor
        # MoE router statistics accumulated between log() calls, lazily
        # allocated on the first step with a value (see MELTTrainer).
        self._router_stats_sum: torch.Tensor | None = None
        self._router_stats_count: torch.Tensor | None = None
        super().__init__(model=model, ref_model=ref_model, args=args, **kwargs)

    def create_optimizer(self, model=None):
        # Relies on self.model being the bare adapter, which holds because
        # transformers creates the optimizer before wrapping the model for DDP.
        return MELTTrainer.create_optimizer(self, model)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        loss = super().compute_loss(
            model,
            inputs,
            return_outputs=False,
            num_items_in_batch=num_items_in_batch,
        )
        aux_loss = self.model.last_aux_loss
        if aux_loss is not None:
            loss = loss + self.model.melt.config.adapter_config.router_aux_loss_coef * aux_loss
        if return_outputs:
            return loss, None
        return loss

    def training_step(self, *args, **kwargs):
        loss = super().training_step(*args, **kwargs)
        self._accumulate_router_stats()
        return loss

    def _get_moe_adapter(self):
        return MELTTrainer._get_moe_adapter(self)

    def _accumulate_router_stats(self) -> None:
        MELTTrainer._accumulate_router_stats(self)

    def _reduced_router_stats(self, prefix: str = "train_router") -> dict[str, float]:
        return MELTTrainer._reduced_router_stats(self, prefix)

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        """Add MELT's GPU peak memory and MoE router metrics to training log rows.

        TRL's ``DPOTrainer.log`` builds its own metrics dict and calls
        ``Trainer.log`` directly, bypassing ``MELTTrainer.log``. Merging these
        into *logs* before ``super().log`` puts them on the same training row as
        the TRL metrics for callbacks (W&B, etc.); eval rows are untouched.
        """
        if "loss" in logs and torch.cuda.is_available():
            logs["gpu_peak_gb"] = torch.cuda.max_memory_allocated() / 1024**3
            torch.cuda.reset_peak_memory_stats()

        router_stats = self._reduced_router_stats()
        if router_stats and "loss" in logs:
            logs.update(router_stats)

        super().log(logs, start_time)

    def save_model(self, output_dir: str | None = None, _internal_call: bool = False):
        if output_dir is None:
            output_dir = self.args.output_dir
        if not self.args.should_save:
            return
        output_dir = str(output_dir)
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        self.model.melt.save_pretrained(output_dir)
        self.processor.save_pretrained(output_dir)
        write_tokenizer_legacy(self.processor.tokenizer, output_dir)
        warn_if_transformers_drops_tokenizer_legacy(output_dir)
        self.model.melt.config.save_pretrained(output_dir)
        save_config(self.config, str(Path(output_dir) / "training_config.yaml"))
        verify_saved_weights(output_dir)
        verify_saved_processor(self.processor, output_dir)

    def _load_from_checkpoint(self, resume_from_checkpoint: str, model=None):
        if model is None:
            model = self.model.melt
        super()._load_from_checkpoint(resume_from_checkpoint, model=model)
