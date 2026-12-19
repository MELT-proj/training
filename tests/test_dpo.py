"""Tests for DPO training (``melt/training/dpo.py`` and the entrypoint).

Everything builds a tiny MELT model and tokenizer in-process, so nothing reaches
the HuggingFace Hub.
"""

from pathlib import Path

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, PreTrainedTokenizerFast, SeamlessM4TFeatureExtractor, Wav2Vec2BertConfig

from melt.modeling import MELTConfig, MELTForCausalLM, MELTProcessor
from melt.training.dpo import MELTDPOModel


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
    vocab = {"<pad>": PAD, "<s>": BOS, "</s>": EOS, **{f"w{i}": i for i in range(3, LIMIT)}}
    assert len(vocab) == LIMIT
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<pad>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
        chat_template=CHAT_TEMPLATE,
    )
    tokenizer.add_special_tokens(
        {
            "additional_special_tokens": [
                "<|audio|>",
                "<|audio_bos|>",
                "<|audio_eos|>",
                "<|im_start|>",
                "<|im_end|>",
            ]
        }
    )
    specials = {
        "audio_token": "<|audio|>",
        "audio_bos_token": "<|audio_bos|>",
        "audio_eos_token": "<|audio_eos|>",
    }
    for attr, token in specials.items():
        setattr(tokenizer, attr, token)
    return tokenizer


def _processor() -> MELTProcessor:
    # w2v-BERT's feature extractor is SeamlessM4TFeatureExtractor; stride=1 keeps
    # its output feature width at feature_size=80, matching FEATURE_DIM above.
    return MELTProcessor(
        feature_extractor=SeamlessM4TFeatureExtractor(feature_size=FEATURE_DIM, stride=1),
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
