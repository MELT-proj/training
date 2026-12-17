"""Post-save verification for training runs.

Under FSDP a run can finish successfully and still leave its output directory
without loadable weights.  ``Trainer.save_model`` writes weights only when the
accelerate plugin's ``state_dict_type`` is ``FULL_STATE_DICT``; with
``SHARDED_STATE_DICT`` (what ``config/accelerate/fsdp2.yaml`` ships) the FSDP
branch matches, the inner condition does not, and the call returns having
written nothing -- no exception, no warning, exit 0.  See issue #91.

The consequence is a directory that looks complete: ``config.json``,
``preprocessor_config.json``, ``chat_template.jinja`` and the tokenizer files
are all written by ``train.py`` itself, independently of the weights.  The
weights stay sharded in ``checkpoint-<step>/pytorch_model_fsdp_0/`` and must be
consolidated with ``utils/merge_fsdp_weight.py`` before the model can be loaded
with ``from_pretrained``.

This module does not change how saving works.  It checks the result and, when
weights are missing, says so loudly and prints the exact command to fix it.

It also guards the saved processor's tokenizer.  Before transformers 5.28.0
(huggingface/transformers#51737), ``LlamaTokenizer`` did not record ``legacy``
in ``tokenizer_config.json``: a reload defaulted to ``legacy=False``, which
rebuilds the Metaspace pre-tokenizer and drops the ``▁`` that training put
after every special token (``<|im_start|>▁user`` reloads as
``<|im_start|>user``).  Every consumer of the saved processor then prompts the
model in a tokenization it was not trained on.  :func:`write_tokenizer_legacy`
writes the value back and :func:`verify_saved_processor` checks the round trip.
"""

import json
import re
from pathlib import Path

from packaging.version import Version

import transformers

from ..logging_utils import get_logger
from ..modeling import MELTProcessor


logger = get_logger(__name__)

# Globs, not exact names.  ``save_pretrained`` shards past ``max_shard_size``
# (5 GB by default), so a correctly saved multi-billion-parameter model is
# ``model-00001-of-0000N.safetensors`` plus an index -- never ``model.safetensors``.
# Matching the exact name would report a healthy run as broken.
WEIGHT_GLOBS = (
    "model*.safetensors",
    "model*.safetensors.index.json",
    "pytorch_model*.bin",
    "pytorch_model*.bin.index.json",
)

# Directory accelerate writes sharded FSDP weights into, inside a checkpoint.
FSDP_SHARD_DIRNAME = "pytorch_model_fsdp_0"

_CHECKPOINT_RE = re.compile(r"^checkpoint-(\d+)$")


def find_saved_weights(output_dir: str | Path) -> list[Path]:
    """Return consolidated weight files directly inside ``output_dir``.

    Only the top level is searched: weights inside ``checkpoint-*`` are the
    thing we are checking *for the absence of*, not evidence of a good save.
    """
    output_dir = Path(output_dir)
    if not output_dir.is_dir():
        return []

    found: list[Path] = []
    for pattern in WEIGHT_GLOBS:
        found.extend(p for p in output_dir.glob(pattern) if p.is_file())
    return sorted(set(found))


def find_sharded_checkpoint(output_dir: str | Path) -> Path | None:
    """Return the highest-step ``checkpoint-*`` holding sharded FSDP weights.

    Ordering is by the integer step, not lexicographic: ``checkpoint-6250``
    must beat ``checkpoint-900``.
    """
    output_dir = Path(output_dir)
    if not output_dir.is_dir():
        return None

    candidates: list[tuple[int, Path]] = []
    for child in output_dir.iterdir():
        if not child.is_dir():
            continue
        match = _CHECKPOINT_RE.match(child.name)
        if match is None:
            continue
        if (child / FSDP_SHARD_DIRNAME).is_dir():
            candidates.append((int(match.group(1)), child))

    if not candidates:
        return None
    return max(candidates, key=lambda pair: pair[0])[1]


def format_missing_weights_message(output_dir: str | Path) -> str:
    """Build the operator-facing report for a run that saved no weights."""
    output_dir = Path(output_dir)
    checkpoint = find_sharded_checkpoint(output_dir)

    lines = [
        "=" * 78,
        "NO MODEL WEIGHTS WERE SAVED -- this run's output directory is NOT loadable.",
        "=" * 78,
        f"  output_dir: {output_dir}",
        "",
        "  Under FSDP with fsdp_state_dict_type: SHARDED_STATE_DICT,",
        "  Trainer.save_model() writes no weights and reports no error, so the",
        "  config and tokenizer files above it land as usual and the directory",
        "  looks complete (issue #91).",
        "",
    ]

    if checkpoint is None:
        lines += [
            f"  No checkpoint-*/{FSDP_SHARD_DIRNAME} directory was found either, so",
            "  there is nothing to consolidate from.  Check that save_steps produced",
            "  at least one checkpoint, and that the run wrote to the directory above.",
        ]
    else:
        lines += [
            "  Training itself completed and the sharded weights are intact; only",
            "  the consolidated copy is missing.  Consolidate the last checkpoint",
            "  before loading this run with from_pretrained():",
            "",
            "    python utils/merge_fsdp_weight.py \\",
            f"        --checkpoint_dir {checkpoint / FSDP_SHARD_DIRNAME} \\",
            f"        --output_path {output_dir}",
            "",
            "  Run it as a BATCH job, not on a login node: the merge holds the whole",
            "  model in host RAM and a login node's per-user cgroup will SIGKILL it",
            "  (exit 137) with no useful message.  It needs no GPU -- on MN5,",
            "  `sbatch -p gp -q gp_ehpc` is enough.",
            "",
            "  Paths above are as the training process saw them.  Under a container",
            "  they are container paths; translate to the host bind target first.",
        ]

    lines.append("=" * 78)
    return "\n".join(lines)


def verify_saved_weights(output_dir: str | Path) -> bool:
    """Log whether ``output_dir`` ended up with loadable weights.

    Returns ``True`` when weights are present.  Never raises and never exits:
    the training run really did succeed, so failing the job here would make
    sacct lie about it.  The report is loud instead.
    """
    weights = find_saved_weights(output_dir)
    if weights:
        names = ", ".join(sorted(p.name for p in weights))
        logger.info(f"Verified model weights in {output_dir}: {names}")
        return True

    logger.error(format_missing_weights_message(output_dir))
    return False


# First transformers release whose LlamaTokenizer keeps ``legacy`` in
# tokenizer_config.json (huggingface/transformers#51737).  A 5.28.0.dev build
# compares lower and is reported too: not every dev build has the fix.
TOKENIZER_LEGACY_FIXED_IN = Version("5.28.0")
TOKENIZER_LEGACY_PR = "https://github.com/huggingface/transformers/pull/51737"
TOKENIZER_LEGACY_WARNING_FILENAME = "TRANSFORMERS_TOKENIZER_LEGACY_WARNING.txt"


def transformers_drops_tokenizer_legacy(version: str | None = None) -> bool:
    """Return whether this transformers version omits ``legacy`` when saving a tokenizer."""
    return Version(version or transformers.__version__) < TOKENIZER_LEGACY_FIXED_IN


def format_tokenizer_legacy_warning(version: str | None = None) -> str:
    """Build the operator-facing notice for a transformers version without the ``legacy`` fix."""
    version = version or transformers.__version__
    return "\n".join(
        [
            "=" * 78,
            f"transformers {version} does not save the tokenizer's `legacy` flag.",
            "=" * 78,
            f"  Fixed in transformers {TOKENIZER_LEGACY_FIXED_IN} ({TOKENIZER_LEGACY_PR}).",
            "",
            "  LlamaTokenizer (EuroLLM, Llama, ...) leaves `legacy` out of",
            "  tokenizer_config.json.  Reloading the saved processor then defaults to",
            "  legacy=False, which changes how text after a special token is",
            "  tokenized: `<|im_start|>▁user` becomes `<|im_start|>user`.  A model",
            "  trained one way and prompted the other still answers fluently, only",
            "  worse.",
            "",
            "  This run writes `legacy` into tokenizer_config.json itself after",
            "  save_pretrained, and checks that the saved processor tokenizes like the",
            "  one used in training.  Not covered: processors saved by other code with",
            "  this transformers version, and the processor a run loads from",
            "  model.ckpt -- check that one's tokenizer_config.json for `legacy`.",
            "=" * 78,
        ]
    )


def warn_if_transformers_drops_tokenizer_legacy(output_dir: str | Path | None = None) -> bool:
    """Log a warning, and write a notice into ``output_dir``, when transformers lacks the ``legacy`` fix.

    Returns ``True`` when the installed transformers version is affected.
    """
    if not transformers_drops_tokenizer_legacy():
        return False
    message = format_tokenizer_legacy_warning()
    logger.warning(message)
    if output_dir is not None:
        (Path(output_dir) / TOKENIZER_LEGACY_WARNING_FILENAME).write_text(message + "\n", encoding="utf-8")
    return True


def write_tokenizer_legacy(tokenizer, output_dir: str | Path) -> bool:
    """Record the in-memory tokenizer's ``legacy`` flag in ``output_dir/tokenizer_config.json``.

    Only tokenizers with a boolean ``legacy`` attribute (the SentencePiece
    family: Llama, T5, ...) are touched.  Returns ``True`` when the file changed.
    """
    legacy = getattr(tokenizer, "legacy", None)
    if not isinstance(legacy, bool):
        return False
    path = Path(output_dir) / "tokenizer_config.json"
    tokenizer_config = json.loads(path.read_text(encoding="utf-8"))
    if tokenizer_config.get("legacy") is legacy:
        return False
    tokenizer_config["legacy"] = legacy
    # The layout save_pretrained itself writes.
    path.write_text(
        json.dumps(tokenizer_config, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    logger.info(f"Wrote legacy={legacy} into {path}: transformers left it out")
    return True


def tokenizer_probes(tokenizer) -> list[str]:
    """Return texts whose tokenization depends on how special tokens and whitespace are handled."""
    audio_token = tokenizer.audio_token
    probes = [
        "Hello world.\nA second line,  with two spaces.",
        f"{audio_token} hello{tokenizer.eos_token or ''}\nuser",
    ]
    if tokenizer.chat_template:
        messages = [
            {"role": "user", "content": f"Transcribe the audio: {audio_token}"},
            {"role": "assistant", "content": "Hello world."},
            {"role": "user", "content": "And now in French?"},
        ]
        probes.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
    return probes


def find_tokenizer_drift(expected, actual) -> list[str]:
    """Describe every probe that ``actual`` tokenizes differently from ``expected``."""
    drift = []
    for probe in tokenizer_probes(expected):
        for add_special_tokens in (True, False):
            want = expected(probe, add_special_tokens=add_special_tokens)["input_ids"]
            got = actual(probe, add_special_tokens=add_special_tokens)["input_ids"]
            if want != got:
                drift.append(
                    f"{probe!r} (add_special_tokens={add_special_tokens}):\n"
                    f"    training: {expected.convert_ids_to_tokens(want)}\n"
                    f"    saved:    {actual.convert_ids_to_tokens(got)}"
                )
    return drift


def verify_saved_processor(processor: MELTProcessor, output_dir: str | Path) -> None:
    """Reload the processor saved in ``output_dir`` and check that it tokenizes like ``processor``.

    Raises:
        RuntimeError: when any probe tokenizes differently.  Unlike missing
            weights, a drifted tokenizer has no visible symptom downstream -- the
            model still answers fluently -- so this fails the job instead of
            logging.  Call it after everything else is saved.
    """
    reloaded = MELTProcessor.from_pretrained(output_dir)
    drift = find_tokenizer_drift(processor.tokenizer, reloaded.tokenizer)
    if drift:
        raise RuntimeError(
            f"The processor saved in {output_dir} does not tokenize like the one used in training:\n"
            + "\n".join(drift)
        )
    logger.info(f"Verified that the processor saved in {output_dir} tokenizes like the training one")
