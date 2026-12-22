# DPO training for a MELT checkpoint: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A `python -m melt.training.train_dpo --config <yaml>` entrypoint that DPO-trains a `MELTForCausalLM` checkpoint on an HF preference dataset with audio, using TRL 1.20's `DPOTrainer` for everything DPO-specific.

**Architecture:** TRL's `DPOTrainer` gets a ~50-line `nn.Module` adapter (`MELTDPOModel`) around the MELT model that gives TRL's fused LM head `base_model(...)` (merged audio + text hidden states, realigned to the token grid) and `get_output_embeddings()`. A collator subclass of TRL's adds featurised audio to each paired batch. A `DPOTrainer` subclass adds four overrides (optimizer groups, MoE balancing term, save, resume). The entrypoint reuses `prepare_model`, `prepare_processor`, the layered config loader and the save checks.

**Tech Stack:** Python 3.12, PyTorch 2.9, transformers 5.16, TRL 1.20 (`trl>=1.20,<2`), `datasets>=4.7`, lhotse-free HF `datasets`, OmegaConf, pytest.

**Spec:** `docs/superpowers/specs/2026-12-19-dpo-training-design.md`

## Global Constraints

- TRL pinned `>=1.20,<2`; `datasets>=4.7`; `requires-python` `>=3.11`. One `uv.lock`, so the `distill`, `dev` and new `dpo` extras all carry the same `trl` pin.
- The DPO loss is never re-implemented in this repo. `melt/training/dpo.py` must not contain `logsigmoid` outside comments.
- `melt/training/train.py`, `melt/training/trainer.py`, `melt/training/modeling*`: no changes. `melt/training/self_distill.py`: only the one import in Task 1.
- DDP only; LoRA on the decoder refused; `precompute_ref_log_probs` refused; `remove_unused_columns` must be `false`.
- Reference model = `copy.deepcopy(policy_adapter)` taken on CPU before the trainer exists. Never TRL's default.
- Audio: one `<|audio|>` per prompt, 16 kHz, no resampling. Featurisation goes through `MELTProcessor._process_audio`.
- Code style: `ruff` (line length 119, double quotes), type hints on signatures, docstrings on public functions and classes, no `typing` module (use `X | None`, `list[...]`).
- Tests never reach the HuggingFace Hub and carry no `hub` marker (CI is offline).
- Work on a new branch `feat/dpo-training`; do not commit anything under `projects/ablation-campaign/moe-experts/`, `projects/ablation-campaign/paper/`, `projects/ablation-campaign/plan/07-moe-experts.md` or `tests/test_moe_experts_study.py` (someone else's uncommitted work).
- On nyx, run one pytest invocation at a time and reap afterwards: `pkill -9 -f "python -m pytest"`. `OSError: [Errno 12]` / `MemoryError` are environmental; anything else is a real failure.
- Python for tests on nyx: `.venv/bin/python -m pytest <file> -q -p no:cacheprovider`.

## Review Focus

1. A row whose prompt + response reaches `dpo.max_length` loses its whole completion under TRL's start-keeping truncation and would train on an all-masked pair without a sound. Pinned in Task 3 (`test_row_with_fully_truncated_completion_raises`).
2. A row with missing or undecodable audio would reach the model as text with an unmerged `<|audio|>`. Pinned in Task 3 (`test_missing_audio_raises_naming_the_row`).
3. Requesting a split the dataset does not have. Pinned in Task 4 (`test_missing_split_raises_naming_path_and_split`).
4. `chosen == rejected` rows contribute zero DPO gradient and inflate the dataset silently. Reported by the preflight, pinned in Task 8 (`test_preflight_reports_identical_pairs`).
5. Prompt text that already contains the wrapped form `<|audio_bos|><|audio|><|audio_eos|>` must not be wrapped a second time. Pinned in Task 4 (`test_already_wrapped_prompt_is_left_alone`).

---

### Task 1: Dependencies on TRL 1.20

**Files:**
- Modify: `pyproject.toml`
- Modify: `uv.lock` (regenerated)
- Modify: `melt/training/self_distill.py` (function `_generalized_jsd_loss`, line 646)

- [ ] **Step 1: Create the branch**

```bash
git checkout -b feat/dpo-training
```

- [ ] **Step 2: Edit `pyproject.toml`**

- `requires-python = ">=3.11"`.
- Base dependency `"datasets>=4.7"`.
- In `[project.optional-dependencies]`: `dev` and `distill` take `"trl>=1.20,<2"` instead of `"trl==0.29.1"`; add `dpo = ["trl>=1.20,<2"]`. Rewrite the three comments that explain the 0.29 pin to say: TRL 1.x needs `datasets>=4.7`, which the image now carries, and the 0.29 pin existed only because the old image had 4.5.

- [ ] **Step 3: Port the self-distillation import**

In `melt/training/self_distill.py`, `_generalized_jsd_loss` returns `GOLDTrainer.generalized_jsd_loss` imported from `trl.experimental.gold` instead of `GKDTrainer.generalized_jsd_loss` from `trl.experimental.gkd`. Keep the lazy import and update its docstring (it names the old module).

- [ ] **Step 4: Regenerate the lock and the dev venv**

```bash
uv lock
uv pip install --python .venv/bin/python -e ".[dev,dpo]"
.venv/bin/python -c "import trl, datasets; print(trl.__version__, datasets.__version__)"
```

Expected: `1.20.0 4.7.x` or newer within the pins.

- [ ] **Step 5: Verify the self-distillation objective is unchanged**

Run: `.venv/bin/python -m pytest tests/test_self_distill.py -q -p no:cacheprovider -m "not hub"; pkill -9 -f "python -m pytest"`
Expected: all pass. If any test in that file fails for a reason other than `OSError: [Errno 12]` / `MemoryError`, **stop and report**; do not widen the change.

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml uv.lock melt/training/self_distill.py
git commit -m "build: move to TRL 1.20 and datasets 4.7"
```

---

### Task 2: The model adapter `MELTDPOModel`

**Files:**
- Create: `melt/training/dpo.py`
- Create: `tests/test_dpo.py`

**Interfaces:**
- Produces:
  - `class MELTDPOModel(nn.Module)` with `__init__(self, melt: MELTForCausalLM)`, attribute `last_aux_loss: torch.Tensor | None`, methods `get_input_embeddings()`, `get_output_embeddings()`, `base_model(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, input_features: torch.Tensor | None = None, features_attention_mask: torch.Tensor | None = None, **kwargs) -> BaseModelOutputWithPast`, `forward(*args, **kwargs)` (raises `RuntimeError`), `__getattr__(name)`.
  - Test helpers in `tests/test_dpo.py` that later tasks reuse: `VOCAB, LIMIT = 72, 64`; `AUDIO, AUDIO_BOS, AUDIO_EOS = 64, 65, 66`; `PAD, BOS, EOS = 0, 1, 2`; `FEATURE_DIM = 80`; `_tiny_model(seed: int = 0, adapter_type: str = "mlp") -> MELTForCausalLM`; `_tokenizer()`; `_processor()`; `_audio(seconds: float, seed: int) -> dict` (returns `{"array": ndarray, "sampling_rate": 16000}`).

- [ ] **Step 1: Write the test helpers and the failing tests**

Helpers, modelled on `tests/test_self_distill.py` `_tiny_model` (lines 63-90), with these differences: `feature_projection_input_dim=FEATURE_DIM` (80) so the real `Wav2Vec2BertFeatureExtractor()` output fits; `adapter_type` selects `{"_type": "mlp", "stack_factor": 2}` or `{"_type": "moe", "stack_factor": 2, "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 32, "router_aux_loss_coef": 0.1}`. `_tokenizer()` is a `PreTrainedTokenizerFast` over a `tokenizers.Tokenizer` with a `WordLevel` vocabulary of exactly 64 entries (`<pad>`=0, `<s>`=1, `</s>`=2, `w3`..`w63`), a `Whitespace` pre-tokenizer, and `chat_template`:

```
{%- for message in messages -%}{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}{%- endfor -%}{%- if add_generation_prompt -%}{{ '<|im_start|>assistant\n' }}{%- endif -%}
```

then `add_special_tokens({"additional_special_tokens": ["<|audio|>", "<|audio_bos|>", "<|audio_eos|>", "<|im_start|>", "<|im_end|>"]})` (ids 64-68 in that order), `pad_token="<pad>"`, `bos_token="<s>"`, `eos_token="</s>"`, and `audio_token`/`audio_bos_token`/`audio_eos_token` set as attributes, as `TestPrompts._processor` in `tests/test_self_distill.py` does. `_processor()` is `MELTProcessor(feature_extractor=Wav2Vec2BertFeatureExtractor(), tokenizer=_tokenizer())`.

```python
def _fused(policy, input_ids, attention_mask, completion_mask, **audio):
    """Per-token log-probs of the completion tokens through TRL's fused head."""
    from trl.trainer.utils import add_fused_lm_head
    add_fused_lm_head(policy, outputs=("log_probs",))
    labels = input_ids.masked_fill(completion_mask == 0, -100)
    return policy(input_ids=input_ids, attention_mask=attention_mask, labels=labels,
                  fused_lm_head=True, use_cache=False, **audio).log_probs


def _brute_force(model, input_ids, completion_mask, **audio):
    """The same numbers one row at a time, from full logits."""
    out = []
    for r in range(input_ids.shape[0]):
        logits = model(input_ids=input_ids[r : r + 1], attention_mask=torch.ones_like(input_ids[r : r + 1]),
                       use_cache=False, **{k: v[r : r + 1] for k, v in audio.items()}).logits
        lp = logits[:, :-1].float().log_softmax(-1).gather(-1, input_ids[r, 1:, None]).squeeze(-1)
        out.append(lp * (completion_mask[r, 1:] == 0))
    return torch.stack(out)


def test_fused_log_probs_match_full_logits_with_audio():
    ids = torch.tensor([[BOS, 5, AUDIO_BOS, AUDIO, AUDIO_EOS, 6, 7, 20, 21], [BOS, 5, AUDIO_BOS, AUDIO, AUDIO_EOS, 6, 7, 20, PAD]])
    mask = torch.tensor([[1] * 9, [1] * 8 + [0]])
    done = torch.tensor([[0] * 7 + [1, 1], [0] * 7 + [1, 0]])
    feats, fmask = _features([1.0, 0.5])            # featurised audio for two utterances, see below
    model = _tiny_model()
    policy = MELTDPOModel(model)
    fused = _fused(policy, ids, mask, done, input_features=feats, features_attention_mask=fmask)
    ref = _brute_force(model, ids, done, input_features=feats, features_attention_mask=fmask)
    assert torch.allclose(fused, ref, atol=1e-4)
    assert fused[0, -2:].abs().sum() > 0            # the completion tokens were scored


def test_fused_log_probs_match_full_logits_without_audio():
    ids = torch.tensor([[BOS, 5, 6, 20, 21], [BOS, 5, 6, 20, PAD]])
    ...same assertions with no audio arguments...


def test_log_probs_do_not_depend_on_batch_neighbours():
    # row 0 alone vs row 0 next to a row with 3x the tokens and 2x the audio
    ...


def test_unmerged_audio_placeholders_change_the_numbers():
    # same batch, input_features omitted: differs from the audio result -> audio is really used
    ...


def test_base_model_realigns_to_the_token_grid():
    # last_hidden_state.shape[1] == input_ids.shape[1] although the merged width is larger
    ...


def test_moe_adapter_exposes_its_aux_loss_only_under_grad():
    model = _tiny_model(adapter_type="moe")
    policy = MELTDPOModel(model)
    with torch.no_grad():
        policy.base_model(input_ids=ids, attention_mask=mask, input_features=feats, features_attention_mask=fmask)
    assert policy.last_aux_loss is None
    policy.base_model(input_ids=ids, attention_mask=mask, input_features=feats, features_attention_mask=fmask)
    assert policy.last_aux_loss is not None and policy.last_aux_loss.requires_grad


def test_forward_without_fused_head_raises_clearly():
    with pytest.raises(RuntimeError, match="fused_lm_head"):
        MELTDPOModel(_tiny_model())(input_ids=ids, attention_mask=mask)


def test_attributes_read_through_to_the_melt_model():
    policy = MELTDPOModel(m := _tiny_model())
    assert policy.config is m.config and policy.text_decoder is m.text_decoder
```

`_features(seconds: list[float], seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]` builds `input_features` of shape `(len(seconds), max_frames, FEATURE_DIM)` and a `features_attention_mask`, where `frames = int(s * 16000 / 320)` (w2v-BERT's 20 ms stride).

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_dpo.py -q -p no:cacheprovider -k "fused or base_model or aux or forward or attributes"`
Expected: FAIL with `ImportError: cannot import name 'MELTDPOModel'`.

- [ ] **Step 3: Implement `MELTDPOModel` in `melt/training/dpo.py`**

Module docstring: what the adapter is for and why TRL's fused head cannot patch a bare MELT model (see the spec's "The model adapter"). `base_model` follows the spec's four steps: text embeddings; the same `_get_audio_embeddings` call `MELTForCausalLM.generate` makes (modeling_melt.py lines 2083-2092) followed by `_merge_embeddings(..., labels=None)`; `text_decoder(inputs_embeds=..., attention_mask=..., use_cache=False)`; return a `BaseModelOutputWithPast` whose `last_hidden_state` is `hidden[:, -input_ids.shape[1]:]`. Record `self.last_aux_loss = aux_loss` only when `torch.is_grad_enabled()`, else `None`. `__getattr__` tries `super().__getattr__(name)` and falls back to `getattr(self._melt, name)`, where `_melt` is the wrapped module stored as a submodule.

- [ ] **Step 4: Run to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_dpo.py -q -p no:cacheprovider -k "fused or base_model or aux or forward or attributes"; pkill -9 -f "python -m pytest"`
Expected: PASS. `test_fused_log_probs_match_full_logits_with_audio` is the one that proves the audio is merged; do not relax its tolerance.

- [ ] **Step 5: Commit**

```bash
git add melt/training/dpo.py tests/test_dpo.py
git commit -m "feat(dpo): audio-aware model adapter for TRL's fused LM head"
```

---

### Task 3: The data collator `MELTDPOCollator`

**Files:**
- Modify: `melt/training/dpo.py`
- Modify: `tests/test_dpo.py`

**Interfaces:**
- Consumes: Task 2 helpers (`_processor`, `_audio`, `AUDIO`, `PAD`).
- Produces: `class MELTDPOCollator(DataCollatorForPreference)` with `__init__(self, processor: MELTProcessor, pad_token_id: int, max_length: int | None = None, truncation_mode: str = "keep_start")` and `__call__(self, examples: list[dict]) -> dict[str, torch.Tensor]`.

- [ ] **Step 1: Write the failing tests**

Examples are what TRL's tokenisation leaves per row: `{"prompt_ids": [...], "chosen_ids": [...], "rejected_ids": [...], "audio": {"array": ..., "sampling_rate": 16000}}`.

```python
def _examples():
    return [
        {"prompt_ids": [BOS, AUDIO_BOS, AUDIO, AUDIO_EOS, 5], "chosen_ids": [20, EOS], "rejected_ids": [21, 22, EOS], "audio": _audio(1.0, 0)},
        {"prompt_ids": [BOS, AUDIO_BOS, AUDIO, AUDIO_EOS, 5, 6], "chosen_ids": [23, EOS], "rejected_ids": [24, EOS], "audio": _audio(0.5, 1)},
    ]


def test_batch_order_is_chosen_then_rejected():
    batch = MELTDPOCollator(_processor(), PAD)(examples := _examples())
    assert batch["input_ids"].shape[0] == 4
    assert batch["input_ids"][0, :7].tolist() == examples[0]["prompt_ids"] + examples[0]["chosen_ids"]
    assert batch["input_ids"][2, :8].tolist() == examples[0]["prompt_ids"] + examples[0]["rejected_ids"]


def test_audio_is_duplicated_in_batch_order():
    collator = MELTDPOCollator(_processor(), PAD)
    batch = collator(_examples())
    feats, _ = collator.processor._process_audio([[e["audio"]["array"] for e in _examples()]], True, {})
    assert torch.equal(batch["input_features"][:2], feats["input_features"]) and torch.equal(batch["input_features"][2:], feats["input_features"])
    assert batch["input_features"].shape[0] == batch["input_ids"].shape[0]


def test_only_tensors_remain_in_the_batch():
    batch = MELTDPOCollator(_processor(), PAD)(_examples())
    assert set(batch) == {"input_ids", "attention_mask", "completion_mask", "input_features", "features_attention_mask"}
    assert all(torch.is_tensor(v) for v in batch.values())


def test_wrong_sampling_rate_raises():
    examples = _examples(); examples[1]["audio"]["sampling_rate"] = 8000
    with pytest.raises(ValueError, match="row 1.*8000"):
        MELTDPOCollator(_processor(), PAD)(examples)


def test_missing_audio_raises_naming_the_row():
    examples = _examples(); examples[1]["audio"] = None
    with pytest.raises(ValueError, match="row 1"):
        MELTDPOCollator(_processor(), PAD)(examples)


def test_row_with_fully_truncated_completion_raises():
    examples = _examples()
    with pytest.raises(ValueError, match="row 0"):
        MELTDPOCollator(_processor(), PAD, max_length=5)(examples)   # prompt alone is 5 tokens
```

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_dpo.py -q -p no:cacheprovider -k "Collator or batch_order or audio_is or only_tensors or sampling_rate or missing_audio or truncated"`
Expected: FAIL with `ImportError: cannot import name 'MELTDPOCollator'`.

- [ ] **Step 3: Implement `MELTDPOCollator`**

`DataCollatorForPreference` is a dataclass, so define `__init__` yourself and initialise its three fields (`pad_token_id`, `max_length`, `truncation_mode`). `__call__`: `super().__call__(examples)`; validate each row's audio (present, 16 kHz, errors say `row <i>`); after the super call, raise if any row's `completion_mask` sum is 0 (`row <i>: no completion token survives max_length`); featurise with `processor._process_audio([[arrays]], is_batched=True, audio_kwargs={})`; duplicate both returned tensors for the `[chosen, rejected]` order; drop every non-tensor value.

- [ ] **Step 4: Run to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_dpo.py -q -p no:cacheprovider -k "Collator or batch_order or audio_is or only_tensors or sampling_rate or missing_audio or truncated"; pkill -9 -f "python -m pytest"`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add melt/training/dpo.py tests/test_dpo.py
git commit -m "feat(dpo): preference collator with featurised audio"
```

---

### Task 4: Dataset loading and preparation

**Files:**
- Modify: `melt/training/dpo.py`
- Modify: `tests/test_dpo.py`

**Interfaces:**
- Consumes: Task 2 `_processor`.
- Produces: `load_dpo_dataset(path: str | Path, split: str | None) -> datasets.Dataset | None`; `prepare_dpo_dataset(dataset: datasets.Dataset, processor: MELTProcessor) -> datasets.Dataset`.

- [ ] **Step 1: Write the failing tests**

```python
def _rows():
    return [
        {"prompt": [{"role": "user", "content": "<|audio|> Transcribe."}], "chosen": "hello world", "rejected": "hello there", "audio": _audio(0.5, 0)},
        {"prompt": "<|audio|> Transcribe.", "chosen": "hello world", "rejected": "hello there", "audio": _audio(0.5, 1)},
    ]


def test_conversational_prompt_is_wrapped_and_gets_template_kwargs():
    ds = prepare_dpo_dataset(Dataset.from_list(_rows()[:1]), _processor())
    assert ds[0]["prompt"][0]["content"] == "<|audio_bos|><|audio|><|audio_eos|> Transcribe."
    assert ds[0]["chat_template_kwargs"] == {"enable_thinking": False}


def test_string_prompt_is_wrapped_and_gets_no_template_kwargs():
    ds = prepare_dpo_dataset(Dataset.from_list(_rows()[1:]), _processor())
    assert ds[0]["prompt"] == "<|audio_bos|><|audio|><|audio_eos|> Transcribe."
    assert "chat_template_kwargs" not in ds.column_names


def test_already_wrapped_prompt_is_left_alone():
    rows = _rows()[:1]; rows[0]["prompt"][0]["content"] = "<|audio_bos|><|audio|><|audio_eos|> Transcribe."
    assert prepare_dpo_dataset(Dataset.from_list(rows), _processor())[0]["prompt"][0]["content"] == rows[0]["prompt"][0]["content"]


@pytest.mark.parametrize("bad, message", [
    ({"prompt": "<|audio|> a <|audio|> b", "chosen": "x", "rejected": "y", "audio": _audio(0.1, 0)}, "exactly one"),
    ({"prompt": "no placeholder", "chosen": "x", "rejected": "y", "audio": _audio(0.1, 0)}, "exactly one"),
    ({"prompt": "<|audio|>", "chosen": "", "rejected": "y", "audio": _audio(0.1, 0)}, "row 0"),
    ({"prompt": [{"content": "no role"}], "chosen": "x", "rejected": "y", "audio": _audio(0.1, 0)}, "row 0"),
    ({"prompt": "<|audio|>", "chosen": "x", "rejected": "y"}, "row 0"),
])
def test_bad_rows_raise_naming_the_row(bad, message):
    with pytest.raises(ValueError, match=message):
        prepare_dpo_dataset(Dataset.from_list([bad]), _processor())


def test_missing_split_raises_naming_path_and_split(tmp_path):
    Dataset.from_list(_rows()).save_to_disk(tmp_path / "ds")
    with pytest.raises(FileNotFoundError, match="nosuch"):
        load_dpo_dataset(tmp_path / "ds", "nosuch")


def test_load_returns_none_for_no_split(tmp_path):
    Dataset.from_list(_rows()).save_to_disk(tmp_path / "ds")
    assert load_dpo_dataset(tmp_path / "ds", None) is None
```

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_dpo.py -q -p no:cacheprovider -k "prompt or bad_rows or split or no_split"`
Expected: FAIL with `ImportError` on `prepare_dpo_dataset`.

- [ ] **Step 3: Implement both functions**

`load_dpo_dataset`: a directory containing `state.json` loads with `Dataset.load_from_disk`, anything else with `datasets.load_dataset(path)`; `split is None` returns `None`; a missing split raises `FileNotFoundError` naming the path and the split. `prepare_dpo_dataset`: validates every row (the five rejection cases above, each message naming `row <i>`), then `dataset.map` that wraps `<|audio|>` with `processor._surround_bos_eos_mm_tokens` only when the text does not already contain `processor.audio_bos_token`, and adds `chat_template_kwargs = {"enable_thinking": False}` for conversational prompts only.

- [ ] **Step 4: Run to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_dpo.py -q -p no:cacheprovider -k "prompt or bad_rows or split or no_split"; pkill -9 -f "python -m pytest"`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add melt/training/dpo.py tests/test_dpo.py
git commit -m "feat(dpo): dataset loading and prompt preparation"
```

---

### Task 5: Config validation and `DPOConfig` construction

**Files:**
- Modify: `melt/training/dpo.py`
- Modify: `tests/test_dpo.py`

**Interfaces:**
- Consumes: `melt.training.config.trainer_args_dict`, `expand_env_vars`.
- Produces: `@dataclass(frozen=True) class DPOSection` with fields `path: str`, `train_split: str = "train"`, `eval_split: str | None = None`, `config: dict` and classmethod `from_config(cls, section: DictConfig | dict | None) -> DPOSection`; `build_dpo_config(cfg: DictConfig, section: DPOSection) -> DPOConfig`.

- [ ] **Step 1: Write the failing tests**

```python
def _cfg(trainer=None, model=None):
    return OmegaConf.create({"trainer": {"output_dir": "/tmp/out", "learning_rate": 1e-5, **(trainer or {})},
                             "model": {"lora": {"enabled": False}, **(model or {})}})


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
    args = build_dpo_config(_cfg(), DPOSection.from_config({"dataset": {"path": "/d"}, "beta": 0.1, "loss_type": "ipo", "max_length": 512}))
    assert (args.output_dir, args.beta, args.loss_type, args.max_length, args.learning_rate) == ("/tmp/out", 0.1, ["ipo"], 512, 1e-5)


def test_keys_of_other_entrypoints_are_dropped_silently():
    trainer = {k: True for k in ("predict_with_generate", "overwrite_output_dir", "ddp_gradient_as_bucket_view")}
    trainer.update(generation_max_length=8, generation_num_beams=1)
    assert build_dpo_config(_cfg(trainer), DPOSection.from_config({"dataset": {"path": "/d"}})).remove_unused_columns is False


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
```

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_dpo.py -q -p no:cacheprovider -k "section or dpo_key or pass_through or reach_dpo or dropped or trainer_key or refused or lora_raises"`
Expected: FAIL with `ImportError` on `DPOSection`.

- [ ] **Step 3: Implement `DPOSection` and `build_dpo_config`**

`from_config` follows `SelfDistillConfig.from_config` (`melt/training/self_distill.py` lines 249-263): unknown top-level keys are an error. `build_dpo_config`: take `trainer_args_dict(cfg)`, keep keys that are `DPOConfig` dataclass fields, drop the six keys named in the spec's "Config" section without a word, raise on any other key; set `remove_unused_columns=False`; refuse `precompute_ref_log_probs=True` and `cfg.model.lora.enabled`; construct `DPOConfig(output_dir=expand_env_vars(cfg.trainer.output_dir), **trainer_keys, **section.config)`.

- [ ] **Step 4: Run to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_dpo.py -q -p no:cacheprovider -k "section or dpo_key or pass_through or reach_dpo or dropped or trainer_key or refused or lora_raises"; pkill -9 -f "python -m pytest"`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add melt/training/dpo.py tests/test_dpo.py
git commit -m "feat(dpo): config validation and DPOConfig construction"
```

---

### Task 6: The trainer `MELTDPOTrainer`

**Files:**
- Modify: `melt/training/dpo.py`
- Modify: `tests/test_dpo.py`

**Interfaces:**
- Consumes: Tasks 2-5 (`MELTDPOModel`, `MELTDPOCollator`, `prepare_dpo_dataset`, `DPOSection`), `MELTTrainer.create_optimizer` (`melt/training/trainer.py:1135`), `melt.training.save_checks` (`verify_saved_weights`, `verify_saved_processor`, `write_tokenizer_legacy`, `warn_if_transformers_drops_tokenizer_legacy`), `melt.training.config.save_config`.
- Produces: `class MELTDPOTrainer(DPOTrainer)` with `__init__(self, model, ref_model, args: DPOConfig, config: DictConfig, processor: MELTProcessor, **kwargs)`, `create_optimizer(self, model=None)`, `compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None)`, `save_model(self, output_dir: str, _internal_call: bool = False)`, `_load_from_checkpoint(self, resume_from_checkpoint: str, model=None)`.

- [ ] **Step 1: Write the failing tests**

```python
def _dpo_args(tmp_path, **over):
    return DPOConfig(output_dir=str(tmp_path), use_cpu=True, report_to=[], remove_unused_columns=False,
                     dataset_num_proc=1, gradient_checkpointing=False, per_device_train_batch_size=2,
                     max_steps=2, save_strategy="steps", save_steps=1, **over)


def _trainer(tmp_path, adapter_type="mlp", **over):
    processor = _processor()
    cfg = OmegaConf.create({"optimization": {"adapter_lr": 1e-3, "adam_beta1": 0.9, "adam_beta2": 0.95}})
    rows = _rows()
    ds = prepare_dpo_dataset(Dataset.from_list([rows[0], rows[0] | {"audio": _audio(0.25, 3)}]), processor)
    policy, reference = MELTDPOModel(_tiny_model(adapter_type=adapter_type)), None
    reference = copy.deepcopy(policy)
    return MELTDPOTrainer(model=policy, ref_model=reference, args=_dpo_args(tmp_path, **over), config=cfg,
                          processor=processor, train_dataset=ds, data_collator=MELTDPOCollator(processor, PAD),
                          processing_class=processor.tokenizer)


def test_optimizer_has_one_group_per_trainable_component(tmp_path):
    trainer = _trainer(tmp_path)
    trainer.create_optimizer()
    assert [g["lr"] for g in trainer.optimizer.param_groups] == [1e-3]      # only the adapter trains


def test_loss_source_is_trl():
    import melt.training.dpo as module
    assert issubclass(MELTDPOTrainer, DPOTrainer)
    code = "\n".join(l for l in inspect.getsource(module).splitlines() if not l.strip().startswith("#"))
    assert "logsigmoid" not in code


def test_training_runs_and_loss_is_finite(tmp_path):
    trainer = _trainer(tmp_path)
    assert math.isfinite(trainer.train().training_loss)


def test_moe_adapter_adds_its_balancing_term(tmp_path):
    plain = _trainer(tmp_path, adapter_type="moe")
    policy = plain.model
    inputs = plain.data_collator([plain.train_dataset[0]])
    loss = plain.compute_loss(plain.model, dict(inputs), return_outputs=True)[0]
    aux = policy.last_aux_loss                       # read before the next forward overwrites it
    assert aux is not None
    trl_only = DPOTrainer.compute_loss(plain, plain.model, dict(inputs), return_outputs=True)[0]
    assert torch.allclose(loss, trl_only + 0.1 * aux, atol=1e-6)


def test_mlp_adapter_adds_nothing(tmp_path):
    trainer = _trainer(tmp_path)
    inputs = trainer.data_collator([trainer.train_dataset[0]])
    ours = trainer.compute_loss(trainer.model, dict(inputs))[0]
    trl_only = DPOTrainer.compute_loss(trainer, trainer.model, dict(inputs))[0]
    assert torch.equal(ours, trl_only)


def test_saved_model_loads_back_identically(tmp_path):
    trainer = _trainer(tmp_path)
    out = tmp_path / "final"
    trainer.save_model(str(out))
    assert verify_saved_weights(out)
    verify_saved_processor(trainer.processor, out)
    assert (out / "training_config.yaml").is_file()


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
```

For `test_saved_model_loads_back_identically`, also assert `MELTForCausalLM.from_pretrained(out)` gives weights equal to `trainer.model.melt`'s for every parameter. If `MELTForCausalLM.from_pretrained` needs the processor's special tokens registered first, register them on a fresh tokenizer the way `_tokenizer()` does.

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_dpo.py -q -p no:cacheprovider -k "optimizer or loss_source or training_runs or moe_adapter or mlp_adapter or saved_model or resume_restores"`
Expected: FAIL with `ImportError` on `MELTDPOTrainer`.

- [ ] **Step 3: Implement `MELTDPOTrainer`**

Four overrides, per the spec's "Trainer" section: `create_optimizer` delegates to `MELTTrainer.create_optimizer(self, model)`; `compute_loss` calls `super().compute_loss(..., return_outputs=True)` and adds `self.model.melt.config.adapter_config.router_aux_loss_coef * self.model.last_aux_loss` when it is not None; `save_model` saves `self.model.melt` and then runs the `train.main` post-save steps (`melt/training/train.py` lines 519-539) with `self.config`/`self.processor`; `_load_from_checkpoint` passes `model=self.model.melt` to the parent.

- [ ] **Step 4: Run to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_dpo.py -q -p no:cacheprovider; pkill -9 -f "python -m pytest"`
Expected: PASS, whole file.

- [ ] **Step 5: Commit**

```bash
git add melt/training/dpo.py tests/test_dpo.py
git commit -m "feat(dpo): MELTDPOTrainer on TRL's DPOTrainer"
```

---

### Task 7: Entrypoint, run config and documentation

**Files:**
- Create: `melt/training/train_dpo.py`
- Create: `projects/dpo/dpo.yaml`
- Create: `docs/dpo.md`
- Modify: `tests/test_dpo.py`

**Interfaces:**
- Consumes: `load_layered_config` (`melt.training.train_self_distill`), `prepare_processor`, `prepare_model` (`melt.training.train`, `melt.training.setup`), everything from Tasks 2-6.
- Produces: `build_trainer(cfg: DictConfig, args: DPOConfig, section: DPOSection) -> MELTDPOTrainer`; `main(cfg: DictConfig) -> None`; module `python -m melt.training.train_dpo --config <yaml> [overrides]`.

- [ ] **Step 1: Write the failing tests**

```python
def test_dry_run_prints_config_and_touches_no_model(monkeypatch, capsys):
    from melt.training import train_dpo
    monkeypatch.setenv("OUTPUT_DIR", "/tmp/out")
    monkeypatch.setattr(train_dpo, "main", lambda cfg: pytest.fail("main must not run"))
    cfg = train_dpo.load_layered_config(["--config", str(REPO_ROOT / "projects/dpo/dpo.yaml"), "--run.dry_run", "true"])
    train_dpo.run(cfg)
    assert "exp_name" in capsys.readouterr().out


def test_run_refuses_a_config_without_a_checkpoint(monkeypatch):
    from melt.training import train_dpo
    monkeypatch.setenv("OUTPUT_DIR", "/tmp/out")
    cfg = train_dpo.load_layered_config(["--config", str(REPO_ROOT / "projects/dpo/dpo.yaml"), "--dpo.dataset.path", "/nonexistent"])
    with pytest.raises(ValueError, match="model.ckpt"):
        train_dpo.run(cfg)


def test_shipped_config_parses_and_is_accepted(monkeypatch):
    from melt.training import train_dpo
    monkeypatch.setenv("OUTPUT_DIR", "/tmp/out")
    cfg = train_dpo.load_layered_config(["--config", str(REPO_ROOT / "projects/dpo/dpo.yaml"), "--model.ckpt", "/x", "--dpo.dataset.path", "/d"])
    section = DPOSection.from_config(cfg.get("dpo"))
    args = build_dpo_config(cfg, section)
    assert args.remove_unused_columns is False and section.path == "/d"
```

`run(cfg)` expands environment variables in the config (`expand_env_vars_in_config`) before printing it, as the `__main__` block of `train_self_distill.py` does.

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_dpo.py -q -p no:cacheprovider -k "dry_run or refuses_a_config or shipped_config"`
Expected: FAIL with `ModuleNotFoundError: melt.training.train_dpo` or `FileNotFoundError` on `projects/dpo/dpo.yaml`.

- [ ] **Step 3: Write `projects/dpo/dpo.yaml`**

The spec's "Config" example verbatim, with these values: `run.exp_name: DPO-smoke`; `dpo.dataset.path: /workspace/dpo_dataset` and `train_split: train`, `eval_split: null`; `dpo.beta: 0.1`, `loss_type: sigmoid`, `max_length: 512`, `dataset_num_proc: 8`; `trainer.output_dir: ${oc.env:OUTPUT_DIR}/DPO-smoke`; `trainer.max_steps: 20`; `trainer.per_device_train_batch_size: 2`, `per_device_eval_batch_size: 2`, `gradient_accumulation_steps: 2`; `trainer.eval_strategy: steps`, `eval_steps: 100`; `trainer.save_strategy: steps`, `save_steps: 10`, `save_total_limit: 2`; `trainer.logging_steps: 1`; `trainer.report_to: wandb`; `trainer.bf16: true`; `trainer.remove_unused_columns: false`; `trainer.lr_scheduler_type: cosine`, `warmup_steps: 2`; `optimization.adapter_lr: 1.0e-4`, `adam_beta1: 0.9`, `adam_beta2: 0.95`; `model.ckpt: null` with a comment that the launcher or CLI must set it. A header comment says: smoke-test values; a real run raises `max_steps`, `eval_split` and `eval_steps`, and lowers the batch size if memory runs out (every row is evaluated twice, once per response).

- [ ] **Step 4: Implement `melt/training/train_dpo.py`**

Module docstring in the style of `train_self_distill.py`. `run(cfg)`: dry-run prints the resolved config and returns; otherwise require `cfg.model.ckpt` (raise naming `model.ckpt`) and call `main`. `main` follows the spec's "Entrypoint" nine steps; `build_trainer(cfg, args, section)` holds steps 4, 5 and 7 and is what a smoke test would call. The `__main__` block mirrors `train_self_distill.py` lines 115-122.

- [ ] **Step 5: Write `docs/dpo.md`**

Sections: what it trains and what TRL owns; the dataset contract table from the spec; how to run (launcher, then a direct `accelerate launch` example); what is logged (the spec's "What is logged"); known limits (no WER eval, no LoRA, DDP only, `max_length` counts tokens only, audio frames add to the decoder length); how to run the preflight (Task 8).

- [ ] **Step 6: Run to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_dpo.py -q -p no:cacheprovider -k "dry_run or refuses_a_config or shipped_config"; pkill -9 -f "python -m pytest"`
Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add melt/training/train_dpo.py projects/dpo/dpo.yaml docs/dpo.md tests/test_dpo.py
git commit -m "feat(dpo): training entrypoint, smoke config and docs"
```

---

### Task 8: Real-data preflight

**Files:**
- Create: `projects/dpo/preflight.py`
- Modify: `tests/test_dpo.py`

**Interfaces:**
- Consumes: `load_dpo_dataset`, `prepare_dpo_dataset`, `build_dpo_config`, `DPOSection`, `prepare_processor`; `trl.data_utils._tokenize` and `trl.data_utils.common_prefix_length`.
- Produces: `preflight(dataset: datasets.Dataset, processor: MELTProcessor, max_length: int | None) -> dict[str, float | int]` with keys `rows`, `trimmed_prompt_rows`, `identical_pairs`, `max_prompt_tokens`, `max_total_tokens`, `min_audio_seconds`, `max_audio_seconds`, `truncated_audio_rows`; CLI `python projects/dpo/preflight.py --config <yaml> --rows 200`.

- [ ] **Step 1: Write the failing tests**

```python
def test_preflight_counts_trimmed_prompts_and_lengths():
    from projects.dpo.preflight import preflight   # import via importlib from REPO_ROOT if projects is not a package
```

Adjust: `projects/` has no `__init__.py`; load the file with `importlib.util.spec_from_file_location("preflight", REPO_ROOT / "projects/dpo/preflight.py")` in a helper `_preflight_module()`.

```python
def test_preflight_counts_trimmed_prompts_and_lengths():
    preflight = _preflight_module().preflight
    processor = _processor()
    rows = _rows()[:1] * 3
    report = preflight(Dataset.from_list(rows), processor, max_length=None)
    assert report["rows"] == 3 and report["identical_pairs"] == 0
    assert report["max_prompt_tokens"] == len(_tokenize_ids(processor.tokenizer, rows[0]["prompt"], add_generation_prompt=True))
    assert report["trimmed_prompt_rows"] == 0


def test_preflight_reports_identical_pairs():
    preflight = _preflight_module().preflight
    rows = _rows()[:1]; rows[0]["rejected"] = rows[0]["chosen"]
    assert preflight(Dataset.from_list(rows), _processor(), max_length=None)["identical_pairs"] == 1


def test_preflight_flags_rows_whose_audio_token_would_be_truncated():
    preflight = _preflight_module().preflight
    report = preflight(Dataset.from_list(_rows()[:1]), _processor(), max_length=2)
    assert report["truncated_audio_rows"] == 1


def test_cli_exits_nonzero_on_truncated_audio(tmp_path, capsys):
    Dataset.from_list(_rows()[:1]).save_to_disk(tmp_path / "ds")
    proc = subprocess.run([sys.executable, str(REPO_ROOT / "projects/dpo/preflight.py"), "--dataset", str(tmp_path / "ds"),
                           "--config", str(REPO_ROOT / "projects/dpo/dpo.yaml"), "--model.ckpt", "/x", "--dpo.max_length", "2"],
                          capture_output=True, text=True)
    assert proc.returncode != 0 and "truncated_audio_rows" in proc.stdout
```

`_tokenize_ids(tokenizer, prompt, **kw)` wraps `trl.data_utils._tokenize(...)["input_ids"]`; with the task's `max_length` and the processor's tokenizer it needs no Hub access. The CLI takes `--dataset <path>` (default: `dpo.dataset.path` from the config) so tests need no GPU paths.

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_dpo.py -q -p no:cacheprovider -k "preflight"`
Expected: FAIL with `FileNotFoundError` on `projects/dpo/preflight.py`.

- [ ] **Step 3: Implement `projects/dpo/preflight.py`**

For each prepared row, compute `prompt_ids`, `prompt_chosen_ids`, `prompt_rejected_ids` with TRL's `_tokenize` exactly as `DPOTrainer._prepare_dataset` does (`trl/trainer/dpo_trainer.py` lines 1237-1256), count a row as `trimmed_prompt_rows` when `min(common_prefix_length(prompt_ids, prompt_chosen_ids), common_prefix_length(prompt_ids, prompt_rejected_ids)) < len(prompt_ids)`, and as `truncated_audio_rows` when `max_length` is set and `len(prompt_ids) >= max_length` (TRL drops those rows). Audio seconds come from `len(audio["array"]) / sampling_rate`. The CLI loads the config with `load_layered_config`, builds the processor with `prepare_processor`, takes the first `--rows` rows, prints the report as one `key: value` line per key, and exits 1 when `truncated_audio_rows > 0`.

- [ ] **Step 4: Run to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_dpo.py -q -p no:cacheprovider -k "preflight"; pkill -9 -f "python -m pytest"`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add projects/dpo/preflight.py tests/test_dpo.py
git commit -m "feat(dpo): real-data preflight checks"
```

---

### Task 9: Image build on artemis, launcher, acceptance run

**Files:**
- Create: `projects/dpo/launch_dpo.sh`
- Modify: `docs/hpc_runbook.md` (image table and the paragraph after it)

This task needs artemis (apptainer to build, GPUs to run) and the real dataset. Commands marked `[artemis]` run from the repo checkout on artemis after `infra/sync_repo.sh artemis`; check `infra/sync_repo.sh` for the exact target name first and use that.

- [ ] **Step 1: Build the trial image**

```bash
# [artemis] from the repo root, on branch feat/dpo-training
source /etc/profile.d/02-lmod.sh && module load apptainer
BUILD_TMPDIR=/mnt/data-artemis/$USER/tmp UV_CACHE_DIR=/mnt/scratch-artemis/$USER/.cache/uv \
  infra/setup/build_singularity.sh /mnt/scratch-artemis/$USER/melt-data/melt_cuda126_trl120.sif
```

Then verify inside it: `python -c "import trl, datasets, torch, flash_attn; print(trl.__version__, datasets.__version__, torch.__version__)"` expects TRL `1.20.x`, datasets `>=4.7`, torch `2.9.1+cu126`. Do not touch the `melt_cuda126.sif` symlink.

- [ ] **Step 2: Write `projects/dpo/launch_dpo.sh`**

Modelled on `projects/ablation-campaign/launch_self_distill.sh`: `set -euo pipefail`; `SITE=artemis`; `ACCELERATE_CONFIG=config/accelerate/ddp.yaml`; exports `MELT_TRAIN_MODULE=melt.training.train_dpo`, `SINGULARITY_IMG=/mnt/scratch-artemis/$USER/melt-data/melt_cuda126_trl120.sif`, `MELT_GPUS_PER_NODE=2` (default), `MELT_QOS=gpu-debug` and `MELT_PARTITION=h100` (defaults), `MELT_TIME=00:50:00`; requires `CKPT` (host path) and `DATASET_DIR` (host directory of the HF dataset) and binds the dataset with `MELT_EXTRA_BINDS="$DATASET_DIR:/workspace/dpo_dataset"`; runs `infra/runners/submit-container.sh artemis "$ACCELERATE_CONFIG" --config projects/dpo/dpo.yaml --model.ckpt <CKPT as seen in the container: bind the checkpoint's directory the same way under /workspace/dpo_ckpt> "$@"`; `DRY_RUN=1` prints the command and exits.

If `bash/run_train_singularity.sbatch` does not forward `MELT_EXTRA_BINDS` into the job (check its environment-forwarding list around line 245), pass the two binds through whichever variable it does forward, and say so in a comment.

- [ ] **Step 3: Preflight the real dataset**

```bash
# [artemis] inside the trial image, repo mounted at /workspace/training
python projects/dpo/preflight.py --config projects/dpo/dpo.yaml --model.ckpt <ckpt> --dataset <dataset dir> --rows 500
```

Expected: exit 0, `truncated_audio_rows: 0`, and `trimmed_prompt_rows` reported (nonzero means the chat template renders the prompt differently with and without a response; record the number in `docs/dpo.md` under known limits if so). Raise `dpo.max_length` and rerun if the exit is 1.

- [ ] **Step 4: Run the acceptance job**

```bash
# [artemis]
DRY_RUN=1 CKPT=<host ckpt dir> DATASET_DIR=<host dataset dir> bash projects/dpo/launch_dpo.sh
CKPT=<host ckpt dir> DATASET_DIR=<host dataset dir> bash projects/dpo/launch_dpo.sh
squeue -u $USER; tail -f logs/<job>.out
```

Expected in the log: two processes under DDP, 20 optimizer steps with finite loss, TRL metrics (`rewards/accuracies`, `rewards/margins`, `logps/chosen`, `logps/rejected`) at `logging_steps`, a checkpoint saved, and a final save whose directory passes `verify_saved_weights`. If it OOMs, halve `--trainer.per_device_train_batch_size` and double `--trainer.gradient_accumulation_steps`; if `gpu-debug`'s one-hour wall is hit, cut `--trainer.max_steps`.

- [ ] **Step 5: Run the whole suite in the new image on artemis**

```bash
# [artemis] sbatch --partition=h100 --qos=cpu ... with SINGULARITY_IMG pointing at the trial image
```

Use the CPU-only SLURM job in `AGENTS.md` ("Running the suite as a CPU-only SLURM job"), with the image path replaced. Expected: no failure that is not `OSError: [Errno 12]` / `MemoryError`; `tests/test_dpo.py` and `tests/test_self_distill.py` pass.

- [ ] **Step 6: Update `docs/hpc_runbook.md`**

Add the trial image to the "Which container image" table with its TRL/datasets versions and the note that it is unpromoted, and a line saying the `melt_cuda126.sif` symlink moves to it only after the Task 9 acceptance run has passed.

- [ ] **Step 7: Commit and open the PR**

```bash
git add projects/dpo/launch_dpo.sh docs/hpc_runbook.md
git commit -m "feat(dpo): artemis launcher for the TRL 1.20 image"
git push -u origin feat/dpo-training
```

Open a PR against `main` whose description links the spec and this plan and lists the acceptance run's job id.

---

## Self-review

**Spec coverage.** Intent/goals: Tasks 2-7. MoE balancing term: Task 2 (`last_aux_loss`) and Task 6. Reference as deep copy: Task 6 helper and the spec step enforced in Task 7's `build_trainer`. Collator via `_process_audio`: Task 3. Dataset contract and both prompt forms: Task 4. Config, drop list, refusals, LoRA: Task 5. Entrypoint nine steps: Task 7. Image (pyproject, Python floor, import port, lock, trial image, symlink rule): Tasks 1 and 9. Verification items 1-11: Tasks 2 (1, 2), 3 (3), 4 (4), 5 (5), 6 (6, 7, 8, 9), 1 (10), 8 (11). Acceptance 1-4: Tasks 1-8, 9 steps 1, 4, 6.

**Review Focus.** 1 → Task 3; 2 → Task 3; 3 → Task 4; 4 → Task 8; 5 → Task 4.

**Known gaps left to the implementer's judgement.** Whether `projects/dpo/preflight.py` is importable as a module (the tests load it by path). The exact `infra/sync_repo.sh` target name for artemis.
