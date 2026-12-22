"""DPO training entrypoint for a MELT checkpoint.

Preference-tunes a :class:`~melt.modeling.MELTForCausalLM` checkpoint with
TRL's :class:`~trl.DPOTrainer` on an HF dataset whose rows carry the prompt,
the chosen and rejected responses, and the utterance audio. Everything
DPO-specific (loss, collator core, reference log-probs, metrics) belongs to
TRL; this module wires MELT's model, processor, config layers and saving to it.
See ``docs/dpo.md`` for the dataset contract and how to run it.

Usage:
    python -m melt.training.train_dpo --config projects/dpo/dpo.yaml \\
        --model.ckpt /path/to/checkpoint --dpo.dataset.path /path/to/dataset
"""

import copy
import json
import os
import sys

import torch
from omegaconf import DictConfig, OmegaConf

import wandb
from transformers import set_seed
from transformers.trainer_utils import get_last_checkpoint

from .. import ddp
from ..logging_utils import configure_logging, get_logger
from .config import config_to_dict, expand_env_vars_in_config
from .dpo import (
    DPOSection,
    MELTDPOCollator,
    MELTDPOModel,
    MELTDPOTrainer,
    build_dpo_config,
    load_dpo_dataset,
    prepare_dpo_dataset,
)
from .setup import prepare_processor
from .train import prepare_model
from .train_self_distill import load_layered_config


logger = get_logger(__name__)


def _load_datasets(section: DPOSection, processor):
    train_dataset = load_dpo_dataset(section.path, section.train_split)
    if train_dataset is None:
        raise ValueError("dpo.dataset.train_split is required")
    train_dataset = prepare_dpo_dataset(train_dataset, processor)
    eval_dataset = load_dpo_dataset(section.path, section.eval_split)
    if eval_dataset is not None:
        eval_dataset = prepare_dpo_dataset(eval_dataset, processor)
    return train_dataset, eval_dataset


def _trainer_from_prepared(cfg, args, section, model, processor):
    policy = MELTDPOModel(model)
    reference = copy.deepcopy(policy)
    train_dataset, eval_dataset = _load_datasets(section, processor)
    collator = MELTDPOCollator(
        processor,
        processor.tokenizer.pad_token_id,
        max_length=args.max_length,
        truncation_mode=args.truncation_mode,
    )
    return MELTDPOTrainer(
        model=policy,
        ref_model=reference,
        args=args,
        config=cfg,
        processor=processor,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        processing_class=processor.tokenizer,
    )


def build_trainer(cfg: DictConfig, args, section: DPOSection) -> MELTDPOTrainer:
    """Prepare the processor, model, datasets and the DPO trainer."""
    processor = prepare_processor(cfg)
    model, _, _, processor = prepare_model(cfg, args, processor)
    return _trainer_from_prepared(cfg, args, section, model, processor)


def _resolve_checkpoint(cfg: DictConfig, args) -> str | bool | None:
    resume = args.resume_from_checkpoint
    if resume is True:
        return True
    if isinstance(resume, str):
        last = get_last_checkpoint(resume)
        if last is None:
            raise ValueError(
                f"No checkpoint found in '{resume}'. Ensure the directory contains at least one "
                "checkpoint, or unset `trainer.resume_from_checkpoint`."
            )
        logger.info(f"Resuming from checkpoint: {last} (scanned from {resume})")
        return last
    overwrite_output_dir = bool(cfg.trainer.get("overwrite_output_dir", False))
    if os.path.isdir(args.output_dir) and not overwrite_output_dir:
        last = get_last_checkpoint(args.output_dir)
        if last is None and len(os.listdir(args.output_dir)) > 0:
            raise ValueError(
                f"Output directory ({args.output_dir}) already exists and is not empty. "
                "Use --overwrite_output_dir to overcome."
            )
        if last is not None:
            logger.info(
                f"Checkpoint detected, resuming training at {last}. To avoid this behavior, "
                "change `--output_dir` or add `--overwrite_output_dir` to train from scratch."
            )
        return last
    return None


def main(cfg: DictConfig) -> None:
    """Run DPO training from a loaded config."""
    configure_logging()
    seed = int(cfg.trainer.get("seed", 42))
    set_seed(seed)

    rank = ddp.get_global_rank()
    world_size = ddp.get_world_size()
    local_world_size = ddp.get_local_world_size()
    local_rank = ddp.get_local_rank()
    is_local_master = ddp.is_local_master()
    is_global_master = ddp.is_global_master()
    is_distributed = ddp.is_distributed()

    logger.info(f"Distributed setup: rank {rank} out of {world_size}, seed: {seed}")
    logger.info(
        f"world_size: {world_size}, local_world_size: {local_world_size}, local_rank: {local_rank}, "
        f"group_rank: {ddp.get_group_rank()}, is_local_master: {is_local_master}, "
        f"is_global_master: {is_global_master}, is_distributed: {is_distributed}"
    )
    if is_distributed:
        torch.distributed.init_process_group(
            backend="cpu:gloo,cuda:nccl" if local_world_size == world_size else "nccl"
        )

    # Validate the DPO config before any model loads.
    section = DPOSection.from_config(cfg.get("dpo"))
    args = build_dpo_config(cfg, section)
    trainer = build_trainer(cfg, args, section)

    dict_cfg = config_to_dict(cfg)
    dict_cfg |= {
        "world_size": world_size,
        "local_world_size": local_world_size,
        "is_distributed": is_distributed,
    }
    if "wandb" in cfg.trainer.report_to and is_global_master:
        wandb.init(
            project=os.getenv("WANDB_PROJECT", "melt"),
            config=dict_cfg,
            name=cfg.run.get("exp_name", None),
        )
        wandb.config.update({"slurm_job_id": os.environ.get("SLURM_JOB_ID", "NOSLURM")}, allow_val_change=True)

    # Upload the fully-resolved config (after env-var expansion and CLI
    # overrides) as a wandb artifact for reproducibility, mirroring train.py.
    # build_trainer runs prepare_model's output_dir check on every rank; the
    # barrier waits for all of them before the master writes into output_dir.
    if is_distributed:
        torch.distributed.barrier()
    if "wandb" in cfg.trainer.report_to and is_global_master:
        output_dir = cfg.trainer.output_dir
        os.makedirs(output_dir, exist_ok=True)
        config_path = os.path.join(output_dir, "resolved_config.json")
        with open(config_path, "w") as f:
            json.dump(dict_cfg, f, indent=2, default=str)
        config_artifact = wandb.Artifact(
            name=f"config-{wandb.run.id}",
            type="config",
            description="Resolved training configuration after env var expansion and CLI overrides",
        )
        config_artifact.add_file(config_path)
        wandb.log_artifact(config_artifact)

    checkpoint = _resolve_checkpoint(cfg, args)
    train_result = trainer.train(resume_from_checkpoint=checkpoint)
    logger.info(f"Train_result: {train_result}")

    if (cfg.run.get("step_profile") or {}).get("skip_final_save", False):
        logger.info("run.step_profile.skip_final_save: nothing is saved")
        return

    logger.info("Saving model, processor, and config...")
    trainer.save_model(args.output_dir)


def run(cfg: DictConfig) -> None:
    """Expand env vars, handle dry-run, require a checkpoint, then train."""
    cfg = expand_env_vars_in_config(cfg)
    if cfg.run.get("dry_run", False):
        print(f"Config:\n{OmegaConf.to_yaml(cfg)}")
        return
    if not cfg.model.get("ckpt"):
        raise ValueError("model.ckpt is required: DPO trains from a starting MELT checkpoint")
    main(cfg)


if __name__ == "__main__":
    configure_logging()
    cfg = expand_env_vars_in_config(load_layered_config(sys.argv[1:]))
    run(cfg)
