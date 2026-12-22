# DPO training for MELT

`melt.training.train_dpo` preference-tunes a `MELTForCausalLM` checkpoint with
TRL 1.20's `DPOTrainer` on an HF preference dataset whose rows carry the audio.

## What it trains, and what TRL owns

Everything DPO-specific is TRL's: `DPOConfig`, prompt/response tokenisation,
the preference collator core, the reference model's log-probabilities, every
loss variant, and the training/evaluation metrics. This repo contributes a thin
adapter around the MELT model (`MELTDPOModel`, so TRL's fused LM head sees the
audio-merged hidden states realigned to the token grid), a collator subclass
that featurises each row's audio (`MELTDPOCollator`), and a `DPOTrainer`
subclass that keeps MELT's per-component optimizer groups, adds a MoE adapter's
router load-balancing term, saves a loadable MELT checkpoint, and resumes into
the unwrapped MELT model. The DPO loss is never re-implemented here.

The reference model is always an explicit deep copy of the starting policy
taken on CPU before the trainer exists; TRL's default loader is not used.

## Dataset contract

One row per utterance; the dataset is an HF `datasets.Dataset` (or a directory
saved with `Dataset.save_to_disk` / loadable with `load_dataset`).

| Column | Content |
|---|---|
| `prompt` | A list of chat messages (`[{"role": "user", "content": ...}]`), one turn, with exactly one `<\|audio\|>` and the instruction, or a plain string with the same placeholder |
| `chosen`, `rejected` | Plain strings, the text of the assistant turn (surrounding whitespace is stripped) |
| `audio` | HF `Audio()` feature, 16 kHz (no resampling is done); pre-decoded arrays or embedded FLAC bytes are both accepted |

`prepare_dpo_dataset` renders every row the way SFT renders its samples. A
string `prompt` counts as one user turn. The new `prompt` is the chat
template's generation prompt (`enable_thinking=False`), with `<\|audio\|>`
wrapped in the audio bos/eos tokens unless it is already wrapped; each response
becomes the rest of its assistant turn, up to the end-of-turn token. All three
come out as plain strings, so TRL tokenises them with the tokenizer's normal
call, which adds BOS as in SFT (`apply_chat_template(tokenize=True)` does not).

It raises, naming the row, on a malformed prompt, a prompt without exactly one
`<\|audio\|>`, an empty response, a missing column, a chat template whose
generation prompt is not the start of its assistant turn, or an assistant turn
that does not end with the tokenizer's `eos_token`. A tokenizer without a chat
template takes string prompts only: they and their responses are used as they
are, and a warning is logged.

Embedded `Audio()` datasets are loaded with decoding disabled (datasets 5.x
otherwise requires `torchcodec`); the collator and preflight decode the FLAC
bytes with `soundfile` to float32 samples and check the sampling rate is
16 kHz.

`max_length` counts text tokens only; audio frames are added on top of the
decoder sequence. Keep it above the longest prompt + response in the dataset,
or check with the preflight below. `truncation_mode` must be `keep_start`:
`keep_end` truncates from the start and would drop the `<|audio|>` placeholder
while the audio features remain in the batch, silently ignoring the audio.

The trained completion is the response and its end-of-turn token; the
assistant turn header belongs to the prompt. The only difference from an SFT
sample is the newline the template writes after the end-of-turn token, which is
left out.

## Running

Through the launcher (submits an artemis container job with the TRL 1.20
trial image; see `projects/dpo/launch_dpo.sh`):

```bash
# print the command, submit nothing
DRY_RUN=1 CKPT=/host/path/checkpoint DATASET_DIR=/host/path/dataset \
    bash projects/dpo/launch_dpo.sh

CKPT=/host/path/checkpoint DATASET_DIR=/host/path/dataset \
    bash projects/dpo/launch_dpo.sh
```

Directly with accelerate:

```bash
accelerate launch --config_file config/accelerate/ddp.yaml \
    -m melt.training.train_dpo --config projects/dpo/dpo.yaml \
    --model.ckpt /path/to/checkpoint --dpo.dataset.path /path/to/dataset
```

`projects/dpo/dpo.yaml` carries smoke-test values; a real run raises
`trainer.max_steps`, sets `dpo.dataset.eval_split` together with
`trainer.eval_strategy: steps` and `trainer.eval_steps`, and lowers
`trainer.per_device_train_batch_size` if memory runs out (each row is scored
twice, once per response). `base_config:` can layer it on another overlay.

## What is logged

TRL's metrics, per logging step: `rewards/chosen`, `rewards/rejected`,
`rewards/margins`, `rewards/accuracies`, `logps/chosen`, `logps/rejected`,
`logits/*`, and the loss; at eval the same with an `eval_` prefix.
`rewards/accuracies` rising above 0.5 while `logps/chosen` stays near zero is
the healthy signature. Both `logps/chosen` and `logps/rejected` falling far
below zero is the known DPO degeneration; watch them from the first hundred
steps.

Check the starting point too. At step 1 the response the model already produces
(`rejected`, in a set built from its own outputs) should score near what SFT
gives it, about -0.1 to -0.3 nats per token. A starting value of several nats
per token means the inputs are not in the checkpoint's training format.
`logps/*` are sums over the completion tokens, so divide by the completion's
length before comparing.

MELT-specific metrics ride on the training rows too: `gpu_peak_gb`, and for
a MoE adapter `train_router/aux_loss` and `train_router/entropy` (the same
signals standard MELT training logs). The resolved config is also written to
`resolved_config.json` in the output directory and uploaded as the
`config-<run-id>` W&B artifact.

## Known limits

- No in-training WER: held-out preference metrics replace it. Measure WER
  afterwards with the existing evaluation tooling.
- No LoRA on the decoder (`model.lora.enabled` is refused).
- DDP only; FSDP and DeepSpeed are not supported. `precompute_ref_log_probs`
  is refused; `remove_unused_columns` must be `false`.
- One `<\|audio\|>` per prompt, 16 kHz audio, no resampling.
- `max_length` counts text tokens only; audio frames extend the decoder
  sequence.
- `truncation_mode` must be `keep_start` (see above).
- `trainer.weight_decay`, `trainer.optim` and `trainer.adam_epsilon` are
  ignored: the optimizer is the AdamW built by `MELTTrainer.create_optimizer`
  with the per-component learning rates.
- With a MoE adapter, the training loss includes the router balancing term but
  the evaluation loss does not.

## Preflight on the real dataset

Before a real run, check the dataset against the tokenizer and `max_length`:

```bash
python projects/dpo/preflight.py --config projects/dpo/dpo.yaml \
    --model.ckpt /path/to/checkpoint --dataset /path/to/dataset --rows 500
```

It prints the share of rows whose tokenised prompt is trimmed because it is
not a prefix of prompt + response, the longest prompt and prompt + response in
tokens, the audio-duration range, identical chosen/rejected pairs, and how
many `<\|audio\|>` placeholders would be truncated at the configured
`max_length`, then the first row's prompt and chosen completion decoded from
the token ids, to check the format by eye. It exits non-zero if any row would
be truncated; raise `dpo.max_length` and rerun.
