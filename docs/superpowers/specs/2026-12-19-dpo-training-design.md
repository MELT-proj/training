# DPO training for a MELT checkpoint: design

Status: approach approved (option A below) and reviewed once as the
implementer would read it, 2026-12-19. Awaiting the maintainer's approval of
this document; the implementation plan and the implementation itself are
handed to a separate session, and this document is what they plan from.

## Intent

Preference-tune a `MELTForCausalLM` checkpoint (the language-modelling one,
not `MELTForSequenceClassification`) with Direct Preference Optimization,
using TRL's `DPOTrainer`, on a preference dataset that is being prepared
separately: an HF dataset, one row per utterance, with the audio and both
responses in columns.

Why TRL's trainer rather than a hand-written loss: the objective, its
variants, the reference-model handling and the preference metrics should
come from one maintained place. `melt/training/self_distill.py` only borrowed
a divergence from TRL because, at TRL 0.29.1, `DPOTrainer` could not take
audio. TRL 1.20 can, with the adapter described below.

## Goals, non-goals, anti-goals

Goals

- A small entrypoint, `python -m melt.training.train_dpo --config <yaml>`,
  that loads a MELT checkpoint, DPO-trains it on an HF preference dataset
  with audio, and saves a checkpoint that loads with the existing MELT code.
- Everything DPO-specific is TRL's: `DPOConfig`, dataset tokenisation, the
  collator, the reference model, every loss variant, training and eval
  metrics.
- Reuse from the repo: `prepare_model`, `prepare_processor`, the layered
  config loader, the save checks, the per-component learning rates.
- Runs under DDP through the existing launcher (`MELT_TRAIN_MODULE`), on a
  new container image carrying TRL 1.20 and `datasets>=4.7`.
- A starting checkpoint whose audio adapter is a MoE adapter keeps its
  router load-balancing term in the objective.
- Accepted when a short run completes on artemis GPUs under the new image
  (see "Acceptance"). MN5 is not involved.

Non-goals

- In-training WER evaluation. DPO metrics on a held-out preference split
  replace it; WER is measured afterwards with the existing eval tooling.
- Lhotse/Shar data loading. The training set is an HF dataset.
- FSDP and DeepSpeed. DDP only, the project default.
- LoRA on the decoder (`model.lora.enabled`). A PEFT-wrapped model saves
  and resumes through different code paths, and none of them have been
  checked behind the adapter in this design; `DPOSection` refuses it
  rather than training something untested.
- On-policy DPO (`OnlineDPOTrainer`), or porting self-distillation to TRL
  1.x beyond the one import the image needs (see "The image").

Anti-goals (a failure even if it runs)

- A loss that is a copy of TRL's code. If a change needs TRL's loss
  switch copied into this repo, stop and reopen the design.
- Audio silently ignored: the model training on the text of the prompt with
  unmerged `<|audio|>` placeholders would still produce a falling loss.
  The parity test in "Verification" exists to rule this out.
- A reference model that is not the starting checkpoint (see "Reference
  model" for why TRL's default is wrong here).
- Changing the behaviour of `melt.training.train` or
  `melt.training.train_self_distill` beyond the one import.

## Constraints found in the code

- TRL 1.20.0 requires `datasets>=4.7.0`, `accelerate>=1.12.0`,
  `transformers>=4.56.2` (not 5.25.0), Python >=3.11. The lock has
  `datasets` 4.5.0, `accelerate` 1.12.0, `transformers` 5.16.1. Only
  `datasets` needs to move.
- `melt/training/self_distill.py` imports `trl.experimental.gkd.GKDTrainer`
  (line 652), which does not exist in TRL 1.20. `pyproject.toml` therefore
  pins `trl==0.29.1` in the `distill` and `dev` extras. One `uv.lock`
  cannot hold two versions of `trl`, so the bump to 1.20 requires porting
  that import. `GOLDTrainer.generalized_jsd_loss`
  (`trl.experimental.gold`) has the same leading signature
  (`student_logits, teacher_logits, labels=None, beta=0.5, temperature=1.0,
  reduction="batchmean"`), followed by extra defaulted arguments.
- TRL 1.20's `DPOTrainer.__init__`:
  - requires `train_dataset` to be a `datasets.Dataset` or `IterableDataset`;
  - tokenises `prompt` / `chosen` / `rejected` with `processing_class`, and
    passes every other column through to the data collator;
  - in `_compute_loss` and `compute_ref_log_probs`, forwards every batch
    key except `completion_mask`, `ref_chosen_logps`,
    `ref_rejected_logps` to the model, so `input_features` and
    `features_attention_mask` reach `MELTForCausalLM.forward` if the
    collator puts them in the batch;
  - calls the model as `model(**batch, labels=..., fused_lm_head=True)` and
    reads `outputs.log_probs`. It installs that behaviour with
    `trl.trainer.utils.add_fused_lm_head`, which replaces `model.forward`
    on the instance with a function that calls `model.base_model(**kwargs)`,
    reads `.last_hidden_state` from the result, projects it through
    `model.get_output_embeddings()` in chunks, and returns per-token
    log-probabilities without materialising full-vocabulary logits;
  - when `ref_model` is None and the model is not a PEFT model, loads the
    reference from `get_config_model_id(model.config)`, i.e. from the Hub
    or path named in the config, with `AutoModelForCausalLM`. It does not
    copy the passed model.
- `add_fused_lm_head` cannot be applied to a bare `MELTForCausalLM`: its
  `base_model` resolves to the model itself (loop), and the audio merge
  lives in `MELTForCausalLM.forward`, which the fused path bypasses.
- MELT's merge (`MELTForCausalLM._inject_tensor`, modeling_melt.py line
  1637) replaces each `<|audio|>` placeholder with N audio-frame
  embeddings and left-pads the batch to a common width M. Right padding
  counts as text tokens (its position formula, line 1703, is
  `j - injects_before_j + frames_before_j + pad_offset`), so a token at
  column k of the W-wide token grid sits at merged column `M - W + k` in
  every row of the batch, whatever that row's audio length. The last W
  merged columns are the token grid, and `hidden[:, -W:]` is the
  realignment (M >= W because each row is W - 1 + N >= W tokens).
- `MELTProcessor.__call__` requires `text`, so audio alone is featurised
  with `processor._process_audio(audio, is_batched=True, audio_kwargs)`,
  which is what `__call__` does internally. It must go through that
  method, not one batched feature-extractor call: it featurises one
  utterance at a time because some extractors (w2v-BERT) normalise over
  whatever they are given, and it holds the Whisper windowed branch
  (processing_melt.py, `_get_features_from_sample`).
- MELT adds the MoE router's load-balancing loss inside
  `MELTForCausalLM.forward` (`loss + self._aux_loss_term(aux_loss)`), and
  `aux_loss` is the fourth return value of `_get_audio_embeddings`. TRL's
  fused head builds the loss itself, so on the DPO path that return value
  has to be carried out of `base_model` and added by the trainer.
- Only one audio per row is supported by the merge (modeling_melt.py line
  1855, "TODO: IMPORTANT"). One `<|audio|>` per prompt.
- The tokenizer's chat template is applied in this repo with
  `enable_thinking=False` (dataset.py `_apply_chat_template`). TRL applies
  `example["chat_template_kwargs"]` when it renders the template.

## Approaches considered

**A. TRL's `DPOTrainer` plus a thin audio-aware model adapter (chosen).**
A `DPOTrainer` subclass receives an HF dataset, TRL's collator extended to
attach featurised audio, and a ~50-line `nn.Module` adapter around the MELT
model that gives TRL's fused head the two things it asks of a model:
`base_model(...)` returning merged hidden states aligned to the token grid,
and `get_output_embeddings()`. TRL owns tokenisation, pairing, reference
handling, loss variants, metrics and eval. Trade-off: no in-training WER;
per-component learning rates and saving need short overrides; the adapter
depends on TRL's `add_fused_lm_head` contract, pinned by a test.

**B. `MELTTrainer` subclass, TRL for configuration only.** Keeps WER eval
and the optimizer groups, but neither TRL version exposes the DPO loss as a
callable function (it is inline in `DPOTrainer._compute_loss`), so the loss
would be re-implemented. Rejected: "uses TRL" in name only, and it drifts.

**C. `DPOTrainer` subclass overriding `_compute_loss` and
`compute_ref_log_probs`.** Calls MELT with full logits over the completion
window and copies TRL's loss switch (about 300 lines). Rejected: duplicated
code that drifts, and it gives up TRL's memory-efficient head.

## Design

### Files

| Path | Contents |
|---|---|
| `melt/training/dpo.py` | `MELTDPOModel`, `MELTDPOCollator`, `MELTDPOTrainer`, `DPOSection` (config validation), `prepare_dpo_dataset`, `build_dpo_config` |
| `melt/training/train_dpo.py` | Entrypoint; module docstring in the style of `train_self_distill.py` |
| `projects/dpo/dpo.yaml` | Run config |
| `projects/dpo/launch_dpo.sh` | Submits through `infra/runners/submit-container.sh artemis` with `MELT_TRAIN_MODULE=melt.training.train_dpo` and `SINGULARITY_IMG` set to the TRL 1.20 image; supports `DRY_RUN=1`; `MELT_QOS` defaults to `gpu-debug` |
| `projects/dpo/preflight.py` | Checks a sample of the real dataset against the tokenizer and `max_length` before a run (Verification, item 11) |
| `docs/dpo.md` | What it does, how to run it, the dataset contract, what is logged |
| `tests/test_dpo.py` | The tests under "Verification" |

No existing file changes except `pyproject.toml`, `uv.lock`, and the one
import in `melt/training/self_distill.py`.

### The model adapter: `MELTDPOModel`

```python
class MELTDPOModel(nn.Module):
    """MELT behind the two-entry interface TRL's fused LM head expects."""

    def __init__(self, melt: MELTForCausalLM): ...
    def get_input_embeddings(self): ...    # delegates to melt
    def get_output_embeddings(self): ...   # delegates to melt
    def base_model(self, input_ids, attention_mask, input_features=None,
                   features_attention_mask=None, **kwargs) -> BaseModelOutputWithPast
    def __getattr__(self, name): ...       # anything else: read it off melt
```

`base_model` reproduces steps 1 and 2 of `MELTForCausalLM.generate`
(modeling_melt.py lines 2064-2102), then realigns:

1. `embs = melt._get_text_embeddings(input_ids)`.
2. If `input_features is not None`: `encoder_hidden_states, mask, audio_lengths, aux_loss = melt._get_audio_embeddings(...)` with the same arguments `generate()` passes, then `embs, attention_mask, _ = melt._merge_embeddings(..., labels=None)`. Set `self.last_aux_loss = aux_loss` (None for every non-MoE adapter and for text-only rows).
3. `hidden = melt.text_decoder(inputs_embeds=embs, attention_mask=attention_mask, use_cache=False).last_hidden_state` — width `M`, the merged width.
4. Return `hidden[:, -W:]` with `W = input_ids.shape[1]`. Columns at or past a row's real length are right padding; TRL masks them because their labels are `-100`.

If `input_features is None` the sequence is text-only and step 4 is the
identity (`M == W`).

`__getattr__` delegates missing attributes to the wrapped MELT model, so
`config`, `generation_config`, `dtype`, `text_decoder`, `audio_stack` and
the like read through. TRL writes `model.config.get_text_config().pad_token_id`
and `model.generation_config.pad_token_id`; both writes land on the wrapped
model's objects through that delegation.

The adapter is passed to `DPOTrainer` as `model`. TRL patches
`adapter.forward` with `add_fused_lm_head`; its patched forward calls
`getattr(self, "base_model")(**kwargs)`, which is the method above.

### Reference model

Build it in the entrypoint as `copy.deepcopy(policy_adapter)` and pass it
as `ref_model=`. Do not rely on TRL's default: with `ref_model=None` TRL
loads a second copy through `AutoModelForCausalLM` from the checkpoint
path, which neither constructs a MELT model nor the adapter. The deepcopy is
taken on CPU, before the trainer moves the policy to the GPU, and is
identical to the starting checkpoint, which is what DPO's reference is.

### Data collator: `MELTDPOCollator`

Subclass of `trl.trainer.dpo_trainer.DataCollatorForPreference`, constructed
with `pad_token_id=tokenizer.pad_token_id`, `max_length` and
`truncation_mode` from the `DPOConfig`. `__call__`:

1. `batch = super().__call__(examples)` — gives `input_ids`,
   `attention_mask`, `completion_mask`, batch order `[chosen rows,
   rejected rows]`, right-padded.
2. For each example, `example["audio"]` is `{"array": ndarray,
   "sampling_rate": int}`. Raise if any `sampling_rate != 16000` (no
   resampling; the dataset contract fixes the rate).
3. `features, _ = processor._process_audio([[ex["audio"]["array"] for ex in examples]], is_batched=True, audio_kwargs={})` — a list of one utterance per row, as the processor's batched path expects. It returns `input_features` and `features_attention_mask` (`None` for an extractor that produces no mask).
4. `batch["input_features"] = torch.cat([features["input_features"]] * 2)` and the same for `features_attention_mask`. Rows line up with TRL's `[chosen, rejected]` order.

Drop any leftover non-tensor columns (`prompt`, `chosen`, `rejected`,
`audio`) from the batch before returning it: TRL forwards every remaining
key to the model.

### Dataset contract and preparation: `prepare_dpo_dataset`

Required columns:

| Column | Content |
|---|---|
| `prompt` | A list of chat messages (`[{"role": "user", "content": ...}]`), one turn, containing exactly one `<|audio|>` and the instruction |
| `chosen`, `rejected` | Plain strings |
| `audio` | HF `Audio()` feature, 16 kHz |

`prepare_dpo_dataset(dataset, processor)` returns a mapped dataset where:

- `<|audio|>` in the prompt (message content, or the string itself) is
  replaced by `processor._surround_bos_eos_mm_tokens(...)`, i.e. wrapped in
  the audio bos/eos tokens, as the processor does for its own text path;
- for a conversational `prompt`, a `chat_template_kwargs` column holds
  `{"enable_thinking": false}`, so TRL renders the template the way
  `SpeechToTextDataset` does. A string prompt is tokenised literally, which
  is what a checkpoint trained with `apply_chat_template: false` expects.

It raises on: a `prompt` that is neither a string nor a list of
`role`/`content` dicts, a prompt without exactly one `<|audio|>`, an empty
`chosen` or `rejected`, a missing column. TRL then tokenises (a
conversational `prompt` with `add_generation_prompt=True`, and `prompt +
response` as a full conversation, closing the assistant turn; a string
`prompt` literally, appending the tokenizer's EOS string to each response).

`dpo.max_length` counts tokens only; audio frames are added on top. TRL
drops rows whose prompt alone reaches `max_length`, and truncates the rest
from the start, which would cut `<|audio|>` out of a prompt only if the
prompt exceeds `max_length`. Set `max_length` above the longest
prompt + response in the dataset; `docs/dpo.md` says how to check that.

### Trainer: `MELTDPOTrainer(DPOTrainer)`

Four overrides, nothing else:

- `create_optimizer(self, model=None)`: delegate to
  `MELTTrainer.create_optimizer(self, model)` after setting
  `self.config = cfg` in `__init__`. That method reads `self.model.text_decoder`,
  `self.model.audio_stack` (both delegate through the adapter) and
  `self.config.optimization`, and builds the adapter / encoder / decoder
  groups with `adapter_lr`, `encoder_lr`, `decoder_lr` and the betas.
  HF's scheduler then scales every group.
- `compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None)`:
  call `super().compute_loss(model, inputs, return_outputs=True)`, then add
  the MoE balancing term when `self.model.last_aux_loss is not None`:
  `loss = loss + melt.config.adapter_config.router_aux_loss_coef * aux_loss`,
  where `aux_loss = self.model.last_aux_loss`. `aux_loss_scale` is 1.0
  here, unlike the cross-entropy path: TRL's loss is a per-sequence mean,
  HF divides a micro-batch's loss by the accumulation steps and DDP
  averages gradients over ranks, so the per-micro-batch-mean aux term ends
  weighted `coef` times the step's mean aux loss with no further factor.
  `last_aux_loss` is only recorded when gradients are enabled, so the
  reference forward (under `no_grad`) cannot overwrite the policy's value.
- `save_model(self, output_dir, _internal_call=False)`: call
  `self.model.melt.save_pretrained(output_dir)` on the unwrapped model
  (TRL's patched `forward` is an instance attribute and is not saved), then
  run the same post-save steps `train.main` does: `processor.save_pretrained`,
  `write_tokenizer_legacy`, `warn_if_transformers_drops_tokenizer_legacy`,
  `config.save_pretrained`, `verify_saved_weights`,
  `verify_saved_processor` (all from `melt.training.save_checks`), and
  write `training_config.yaml` with `save_config`. Checkpoint saves
  during training (`_save_checkpoint`) go through `save_model` too; the
  processor files are small, writing them per checkpoint is acceptable.
- `_load_from_checkpoint(self, resume_from_checkpoint, model=None)`:
  `super()._load_from_checkpoint(resume_from_checkpoint, model=self.model.melt)`.
  HF's default loads the saved weights into `self.model` with a non-strict
  `load_state_dict`; `self.model` is the adapter, whose keys carry a
  `melt.` prefix the saved file does not have, so without this a resume
  would load no weights and only warn.

`DDP` wraps the adapter; its parameters are the MELT model's, so gradients
and `find_unused_parameters=false` behave as in standard training.

### Config

Layered exactly like self-distillation: `defaults <- base_config (if named)
<- overlay <- CLI`, loaded with `load_layered_config` imported from
`melt.training.train_self_distill`. Sections:

```yaml
base_config: projects/ablation-campaign/ABL-MA-700-asr.yaml   # optional; supplies model.*, run.*, optimization.*
run:
  exp_name: DPO-example
  dry_run: false
model:
  ckpt: /path/to/melt/checkpoint     # required: the starting policy
  encoder: { freeze: true }
  decoder:  { freeze: true }
  adapter: { freeze: false }
dpo:
  dataset:
    path: /path/to/hf/dataset       # local directory saved with dataset.save_to_disk or load_dataset-compatible
    train_split: train
    eval_split: validation          # null disables evaluation
  # Every other key is a DPOConfig field, passed through by name:
  beta: 0.1
  loss_type: sigmoid
  max_length: 512
  dataset_num_proc: 8
trainer:                             # TrainingArguments fields, as in every other config
  output_dir: ${oc.env:OUTPUT_DIR}
  learning_rate: 1.0e-5             # fallback for any group optimization.*_lr leaves unset
  per_device_train_batch_size: 4
  per_device_eval_batch_size: 4
  gradient_accumulation_steps: 4
  bf16: true
  remove_unused_columns: false      # required: the audio column must reach the collator
  report_to: wandb
  eval_strategy: steps
  eval_steps: 100
  save_strategy: steps
  save_steps: 500
  logging_steps: 5
optimization:
  adapter_lr: 1.0e-4
  adam_beta1: 0.9
  adam_beta2: 0.95
```

`DPOSection` (a frozen dataclass like `SelfDistillConfig`) validates the
`dpo.` section: the `dataset` block and the pass-through keys, with
unknown keys an error rather than a silent default, matching
`SelfDistillConfig.from_config`. It also refuses `model.lora.enabled`,
since the adapter does not support a PEFT-wrapped model.

`build_dpo_config(cfg)` returns a `DPOConfig` built from the `trainer:`
and `dpo:` sections together, with `output_dir` resolved
(`expand_env_vars_in_config` already ran). Keys of `trainer:` that are
`DPOConfig` fields are passed through. The layered defaults carry keys that
belong to other entrypoints and are dropped without a warning:
`predict_with_generate`, `generation_max_length`,
`generation_num_beams`, `generation_config`, `overwrite_output_dir` (read
from the raw YAML by the resume logic), `ddp_gradient_as_bucket_view`. Any
other `trainer:` key that is not a `DPOConfig` field is an error. It
refuses `remove_unused_columns: true` (the audio column must reach the
collator) and `precompute_ref_log_probs: true` (it needs a second pass
over the dataset that bypasses the audio collator; out of scope).

`model.ckpt` is required: DPO needs a starting policy; a from-scratch model
has no preferences worth tuning.

### Entrypoint: `melt/training/train_dpo.py`

In order:

1. `configure_logging()`, `set_seed(cfg.trainer.seed)`, distributed setup
   logging — copy the opening of `train.main`.
2. `DPOSection.from_config(cfg.get("dpo"))` and `build_dpo_config(cfg)` —
   fail before any model loads.
3. `processor = prepare_processor(cfg)`;
   `model, _, config, processor = prepare_model(cfg, targs, processor)`.
   `prepare_model` takes `Seq2SeqTrainingArguments`-like `targs` only for
   `resume_from_checkpoint` and `output_dir`; pass the `DPOConfig`.
4. `policy = MELTDPOModel(model)`; `reference = copy.deepcopy(policy)`.
5. `dataset = load_dataset(path)` (or `Dataset.load_from_disk` when the
   directory has a `state.json`); `prepare_dpo_dataset` on the train split
   and, when configured, the eval split.
6. W&B init with the resolved config, as `train.main` does.
7. `MELTDPOTrainer(model=policy, ref_model=reference, args=dpo_config,
   train_dataset=..., eval_dataset=..., data_collator=MELTDPOCollator(...),
   processing_class=processor.tokenizer)`.
8. `trainer.train(resume_from_checkpoint=...)` with the same
   checkpoint-resolution logic as `train.main` (auto-resume from a
   non-empty `output_dir` unless `overwrite_output_dir`).
9. `trainer.save_model(targs.output_dir)` unless
   `run.step_profile.skip_final_save`.

### What is logged

TRL's own metrics, per logging step: `rewards/chosen`,
`rewards/rejected`, `rewards/margins`, `rewards/accuracies`,
`logps/chosen`, `logps/rejected`, `logits/*`, and the loss. At eval, the
same with an `eval_` prefix. `rewards/accuracies` rising above 0.5 while
`logps/chosen` stays near zero is the healthy signature; `logps/chosen`
and `logps/rejected` both falling far below zero is the known
DPO degeneration and the reason to watch it from the first hundred steps.
`docs/dpo.md` records this.

### The image

Everything happens on artemis; MN5 is not involved. Steps, following
`docs/hpc_runbook.md` §A1:

1. In `pyproject.toml`: `datasets>=4.7` in the base dependencies;
   `requires-python` raised from `>=3.10` to `>=3.11` (TRL 1.20 needs
   3.11; the image already runs 3.12.9); `trl>=1.20,<2` in place of
   `trl==0.29.1` in the `distill` and `dev` extras, with the comments
   rewritten to say why (TRL 1.x needs `datasets>=4.7`; the 0.29 pin
   existed only because the old image had 4.5); a `dpo` extra with the
   same `trl` pin, so the dependency is nameable.
2. Port the import in `melt/training/self_distill.py`
   (`_generalized_jsd_loss`) to `trl.experimental.gold.GOLDTrainer`, and
   run `tests/test_self_distill.py` under TRL 1.20 to confirm the
   objective is unchanged. If that test file cannot pass under 1.20, stop
   and report; do not widen the change.
3. `uv lock`, then build a **trial image under its own name** on artemis
   (`melt_cuda126_trl120.sif`), verify `python -c "import trl, datasets;
   print(trl.__version__, datasets.__version__)"` inside it, and leave the
   `melt_cuda126.sif` symlink alone until the acceptance run below has
   passed on the new image.
4. `SINGULARITY_IMG` in `projects/dpo/launch_dpo.sh` defaults to the trial
   image's artemis path.

Until the image exists, development and unit tests run on nyx in a
throwaway venv (see the plan's environment task), never by changing the
project's pinned extras ad hoc.

## Verification

All tests build a tiny MELT model in-process, as `tests/test_self_distill.py`
does (`_tiny_model`), so nothing reaches the Hub and none carries the
`hub` marker.

1. **Adapter parity.** With a tiny MELT model and a batch with audio, the
   per-token log-probabilities produced through `MELTDPOModel` under TRL's
   patched forward (`fused_lm_head=True`) equal those from a brute-force
   computation: call the bare MELT `forward` on each row separately
   (batch of one, so no padding), take `log_softmax(logits)` at the
   positions that predict the completion tokens, and gather the labels.
   Tolerance `1e-4` in float32. This is the test that rules out the
   "audio silently ignored" failure: unmerged placeholders give different
   numbers.
2. **Padding invariance.** The same rows give the same log-probabilities
   whether batched with rows of very different token and audio lengths or
   alone. The batch must mix lengths: the realignment (`hidden[:, -W:]`)
   is wrong for right-padded rows if the merge is ever changed to drop
   padding, and equal-length rows cannot show it.
3. **Collator.** Batch order is `[chosen, rejected]`; audio rows are
   duplicated in step with it; a non-16 kHz example raises; no non-tensor
   key remains in the batch.
4. **Dataset preparation.** `<|audio|>` is wrapped; `chat_template_kwargs`
   is set for conversational prompts and absent for strings; each rejection
   case raises with a message naming the row.
5. **Config.** `build_dpo_config` yields a `DPOConfig` with the given
   `beta`, `loss_type`, `max_length`; the dropped-by-design keys vanish
   silently; unknown keys, `remove_unused_columns: true`,
   `precompute_ref_log_probs: true` and `model.lora.enabled: true` raise.
6. **MoE balancing term.** With a tiny model whose adapter is a MoE
   adapter, `MELTDPOTrainer.compute_loss` returns TRL's loss plus
   `router_aux_loss_coef * aux_loss`, where `aux_loss` is
   `MELTDPOModel.last_aux_loss` after the policy forward; with the MLP
   adapter the term is absent.
7. **Resume.** Train two steps with `save_strategy="steps"`, change a
   weight, resume from the checkpoint, and assert the weight is back to
   its saved value and the trainer reports no missing or unexpected keys.
8. **End to end on CPU.** `MELTDPOTrainer` on the tiny model with a
   synthetic dataset of a few rows (random audio, a tokenizer with a chat
   template): `trainer.train(max_steps=2)` runs, the loss is finite, and
   `trainer.save_model` writes a directory that `MELTForCausalLM.from_pretrained`
   and `MELTProcessor.from_pretrained` load back with identical weights
   (`verify_saved_weights` passes).
9. **Loss source.** A test asserts the trainer class used is
   `trl.trainer.dpo_trainer.DPOTrainer` or a subclass, and that
   `melt/training/dpo.py` contains no re-implementation of the loss
   variants: grep the module source for `logsigmoid` and expect no match
   outside comments.
10. **Existing suite.** `pytest tests/` under TRL 1.20, including
    `tests/test_self_distill.py` after the import port.
11. **Real-data preflight.** A script (`projects/dpo/preflight.py`) runs
    `prepare_dpo_dataset` and TRL's tokenisation on the first N rows of the
    real dataset and prints: the share of rows where TRL warns that the
    tokenised prompt is not a prefix of prompt + completion (TRL trims the
    prompt there, so the model trains on a context it never sees at
    inference), the longest prompt and prompt + response in tokens, and
    the audio-duration range. It exits non-zero if any `<|audio|>` would
    be truncated at the configured `max_length`.

### Acceptance

1. The CPU tests above pass on nyx.
2. The image builds on artemis and imports TRL 1.20 and `datasets>=4.7`.
3. A run on artemis under `gpu-debug` (one GPU, under an hour) on the new
   image, launched by `projects/dpo/launch_dpo.sh`, completes a few
   optimizer steps on a small slice of the real dataset with `bf16` and
   TRL's default gradient checkpointing, on two GPUs under DDP, and logs
   TRL's metrics. That run exercises bf16 autocast through TRL's fused
   head, gradient checkpointing on MELT, and the reference copy under DDP,
   none of which the CPU tests can reach.
4. Only then is the `melt_cuda126.sif` symlink moved to the new image.

## Calls made without asking (check these while reading)

- The reference is always an explicit deep copy, never TRL's default
  loader, and never the PEFT adapter-disable path (the adapter wrapper
  hides PEFT from TRL anyway).
- Per-component learning rates are kept, by delegating to
  `MELTTrainer.create_optimizer`, rather than dropping to a single
  `learning_rate`.
- The `prompt` column may be conversational or a plain string; the
  conversational form is what a chat-template checkpoint needs, the string
  form what a checkpoint trained with `apply_chat_template: false` needs.
- `chat_template_kwargs = {"enable_thinking": false}` is set for
  conversational prompts.
- Audio must already be 16 kHz; the script does not resample.
- `precompute_ref_log_probs` is refused rather than supported.
- LoRA on the decoder is refused until its save and resume paths are
  checked behind the adapter.
- `requires-python` moves to `>=3.11`.
- Checkpoint saves write the processor files too, not only the final save.
- The dataset is assumed to embed decoded audio (an `Audio()` column), as
  stated for the dataset being prepared, not paths to audio files.
- The DPO run lives under `projects/dpo/`, outside the ablation campaign's
  ledger, like `projects/self-distill/`.

## Left to the builder

- Exact signatures and internal helpers of the functions in
  `melt/training/dpo.py`, as long as the names above are kept.
- How the tiny tokenizer with a chat template is built in the tests
  (follow `tests/test_self_distill.py`).
- The throwaway nyx venv for development (a `uv venv` under `/tmp/opencode`
  with `uv pip install -e ".[dev]"` after the pin change, or equivalent).
- Wording of `docs/dpo.md`.
- Whether the realignment in step 4 of `base_model` is spelled
  `hidden[:, -W:]` or an equivalent slice, provided tests 1 and 2 pass
  unchanged.
