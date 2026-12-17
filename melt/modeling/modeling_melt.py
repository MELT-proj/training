"""MELT (Multimodal Encoder Language Transformer) architecture"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification
from transformers.configuration_utils import PretrainedConfig
from transformers.generation.utils import GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.modeling_utils import PreTrainedModel
from transformers.models.auto.modeling_auto import MODEL_MAPPING
from transformers.models.blip_2.configuration_blip_2 import Blip2QFormerConfig
from transformers.models.blip_2.modeling_blip_2 import Blip2QFormerModel, Blip2QFormerMultiHeadAttention
from transformers.models.wav2vec2_bert.configuration_wav2vec2_bert import Wav2Vec2BertConfig
from transformers.models.wav2vec2_bert.modeling_wav2vec2_bert import (
    Wav2Vec2BertAdapterLayer,
)

from ..logging_utils import get_logger
from .configuration_melt import MELTConfig
from .encoder_specs import get_encoder_spec_for_config


logger = get_logger(__name__)


# =============================================================================
# Audio Adapter Architectures
# =============================================================================


# The attribute naming the encoder's output width, in preference order. w2v-BERT carries
# both `hidden_size` and `output_hidden_size` (they differ when its own adapter is
# active); Whisper carries neither under those names, only `d_model`.
_ENCODER_HIDDEN_SIZE_ATTRS = ("output_hidden_size", "hidden_size", "d_model")


def _get_encoder_hidden_size(encoder_config) -> int:
    """Return the width of the encoder's last hidden state.

    Raises:
        AttributeError: if the config names its output width in none of the known ways,
            which is a signal to add the encoder to ``_ENCODER_HIDDEN_SIZE_ATTRS``
            rather than something to paper over with a default.
    """
    for attr in _ENCODER_HIDDEN_SIZE_ATTRS:
        size = getattr(encoder_config, attr, None)
        if size is not None:
            return size
    raise AttributeError(
        f"{type(encoder_config).__name__} exposes none of "
        f"{_ENCODER_HIDDEN_SIZE_ATTRS}, so the adapter cannot size its input "
        "projection. Add the attribute this encoder uses to "
        "_ENCODER_HIDDEN_SIZE_ATTRS in melt/modeling/modeling_melt.py."
    )


def _resolve_stack_factor(adapter_cfg) -> int:
    """1 = no stacking, the pre-stack_factor behavior. Guards a None from a config

    that sets the key to `null` the same way `mid`/`mlp_hidden_size` do in
    MELTMLPAdapter. Shared by every adapter that reaches the crossing's common
    frame rate by stacking consecutive encoder frames before its own computation
    (`03-audio-stack.md` §3).
    """
    stack_factor = getattr(adapter_cfg, "stack_factor", None) if adapter_cfg is not None else None
    return stack_factor if stack_factor else 1


def _stack_audio_frames(audio_features: torch.Tensor, stack_factor: int) -> torch.Tensor:
    """Concatenate ``stack_factor`` consecutive frames along the feature axis.

    Pads the frame count up to a multiple of ``stack_factor`` with zeros at the
    end before reshaping -- the same frame count ``_stacked_output_features_shape``
    predicts, since both derive the padded length from ``seq_len`` alone rather
    than from where real audio ends within the batch.
    """
    if stack_factor <= 1:
        return audio_features
    batch_size, seq_len, hidden_size = audio_features.shape
    pad = (-seq_len) % stack_factor
    if pad:
        audio_features = F.pad(audio_features, (0, 0, 0, pad))
    stacked_len = (seq_len + pad) // stack_factor
    return audio_features.reshape(batch_size, stacked_len, hidden_size * stack_factor)


def _stack_attention_mask(
    attention_mask: torch.Tensor,
    stack_factor: int,
    output_seq_len: int,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Subsample a frame-level attention mask to match ``_stack_audio_frames``.

    Real audio occupies a prefix of the frames, so ``ceil(valid_len /
    stack_factor)`` is an exact prefix length for the stacked sequence -- no
    scattered positions to reconstruct.
    """
    mask_device = device if device is not None else attention_mask.device
    non_padded_lengths = attention_mask.to(torch.long).sum(dim=-1)
    out_lengths = torch.div(non_padded_lengths + stack_factor - 1, stack_factor, rounding_mode="floor")
    out_lengths = out_lengths.clamp(min=0, max=output_seq_len).to(mask_device)
    positions = torch.arange(output_seq_len, device=mask_device)
    return (positions.unsqueeze(0) < out_lengths.unsqueeze(-1)).to(attention_mask.dtype)


def _stacked_output_features_shape(
    stack_factor: int,
    output_hidden_size: int,
    input_shape: tuple[int, int, int],
    features_attention_mask: torch.Tensor | None = None,
    device: torch.device | None = None,
) -> tuple[tuple[int, int, int], torch.Tensor | None]:
    """
    Compute the expected output shape of a frame-stacking adapter, without running it.

    Shared by every adapter whose frame rate is configured with ``stack_factor``
    (currently the MLP and MoE adapters -- `03-audio-stack.md` §3).

    Args:
        stack_factor: How many consecutive encoder frames this adapter concatenates.
        output_hidden_size: The adapter's own output width.
        input_shape: Shape of the adapter's input, (batch_size, seq_len, hidden_size).
            This is the *encoder output* shape, not the raw feature shape.
        features_attention_mask: Optional attention mask of shape (batch_size, seq_len)
        device: Device to build any new mask on.

    Returns:
        Tuple of (output_shape, output_attention_mask):
            - output_shape: (batch_size, output_seq_len, output_hidden_size), with
              output_seq_len == seq_len when stack_factor is 1 and
              ceil(seq_len / stack_factor) otherwise
            - output_attention_mask: Same as input when stack_factor is 1;
              otherwise a prefix mask subsampled by stack_factor (real audio
              occupies a prefix of the frames, so ceil(valid_len / stack_factor)
              is exact)
    """
    batch_size, seq_len, _ = input_shape
    k = stack_factor
    output_seq_len = math.ceil(seq_len / k) if k > 1 else seq_len
    output_shape = (batch_size, output_seq_len, output_hidden_size)

    if k <= 1:
        return output_shape, features_attention_mask

    output_attention_mask = None
    if features_attention_mask is not None:
        output_attention_mask = _stack_attention_mask(
            features_attention_mask, k, output_seq_len, device=device
        )

    return output_shape, output_attention_mask


class MELTMLPAdapter(nn.Module):
    """2-layer MLP projector with normalization for stable LLM injection."""

    def __init__(self, config: MELTConfig):
        super().__init__()
        audio_hidden_size = _get_encoder_hidden_size(config.audio_encoder_config)
        out = config.text_decoder_config.hidden_size
        adapter_cfg = getattr(config, "adapter_config", None)
        mid = (
            getattr(adapter_cfg, "mlp_hidden_size", out)
            if adapter_cfg is not None
            else out
        )
        if mid is None:
            mid = out

        self.stack_factor = _resolve_stack_factor(adapter_cfg)

        self.fc1 = nn.Linear(audio_hidden_size * self.stack_factor, mid, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(mid, out, bias=True)

        self.post_norm = nn.LayerNorm(out)
        self.gain = nn.Parameter(torch.tensor([0.1]))
        self.output_hidden_size = out

    def _stack_frames(self, audio_features: torch.Tensor) -> torch.Tensor:
        """Concatenate ``stack_factor`` consecutive frames along the feature axis."""
        return _stack_audio_frames(audio_features, self.stack_factor)

    def _get_output_features_shape(
        self,
        input_shape: tuple[int, int, int],
        features_attention_mask: torch.Tensor | None = None,
        device: torch.device | None = None,
    ) -> tuple[tuple[int, int, int], torch.Tensor | None]:
        """Compute the expected output shape after passing through this adapter.

        See ``_stacked_output_features_shape`` for the exact contract.
        """
        return _stacked_output_features_shape(
            self.stack_factor, self.output_hidden_size, input_shape, features_attention_mask,
            device=device,
        )

    def forward(
        self, audio_features: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        # attention_mask is accepted and unused: MELTAudioAdapter.forward calls every
        # adapter with the same signature, which is what lets the MoE receive the mask
        # it needs for load balancing without an isinstance ladder in the dispatcher.
        audio_features = self._stack_frames(audio_features)
        hidden_states = self.fc1(audio_features)
        hidden_states = self.act(hidden_states)
        hidden_states = self.fc2(hidden_states)
        hidden_states = self.post_norm(hidden_states) * self.gain
        return hidden_states


class MELTMoESwiGLUExpert(nn.Module):
    """Single SwiGLU FFN expert: down_proj(silu(gate_proj(x)) * up_proj(x))."""

    def __init__(self, in_features: int, intermediate_size: int, out_features: int):
        super().__init__()
        self.gate_proj = nn.Linear(in_features, intermediate_size, bias=False)
        self.up_proj = nn.Linear(in_features, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, out_features, bias=False)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act(self.gate_proj(x)) * self.up_proj(x))


class MELTMoEAdapter(nn.Module):
    """
    Mixture-of-experts audio adapter.

    Each token (audio frame) is routed by a plain linear router (softmax + top-k,
    Mixtral / DeepSeek-MoE style gating -- no nonlinearity in the router itself) to a
    subset of SwiGLU expert FFNs. An optional always-on shared expert can be added on
    top of the routed output. No language id or other side signal is fed to the
    router; any acoustic/semantic/language specialization has to emerge purely from
    what's in the audio encoder's hidden states.

    A Switch-Transformer-style load-balancing auxiliary loss is computed on every
    forward pass and stashed on ``self.aux_loss`` (a scalar tensor, or ``None`` if the
    adapter saw no valid/unmasked tokens) for ``MELTAudioAdapter`` to read back and
    thread up into the training loss -- without it, routers tend to collapse onto a
    couple of always-on experts. The router's mean entropy over valid frames is
    stashed the same way, on ``self.router_entropy``, for the trainer to log
    (`03-audio-stack.md` §0.1).

    Reaches the crossing's common frame rate the same way ``MELTMLPAdapter`` does:
    concatenating ``stack_factor`` consecutive encoder frames along the feature axis
    before the router, so the router and every expert see ``stack_factor`` x encoder
    width. ``stack_factor`` 1 (the default) is exactly the pre-stacking adapter.
    """

    def __init__(self, config: MELTConfig):
        super().__init__()
        audio_hidden_size = _get_encoder_hidden_size(config.audio_encoder_config)
        out = config.text_decoder_config.hidden_size
        adapter_cfg = config.adapter_config

        self.num_experts = adapter_cfg.num_experts
        self.num_experts_per_tok = adapter_cfg.num_experts_per_tok
        self.stack_factor = _resolve_stack_factor(adapter_cfg)

        router_in = audio_hidden_size * self.stack_factor
        self.router = nn.Linear(router_in, self.num_experts, bias=False)
        self.experts = nn.ModuleList(
            MELTMoESwiGLUExpert(router_in, adapter_cfg.moe_intermediate_size, out)
            for _ in range(self.num_experts)
        )
        self.shared_expert = (
            MELTMoESwiGLUExpert(
                router_in, adapter_cfg.shared_expert_intermediate_size, out
            )
            if adapter_cfg.use_shared_expert
            else None
        )

        self.post_norm = nn.LayerNorm(out)
        self.gain = nn.Parameter(torch.tensor([0.1]))
        self.output_hidden_size = out

        # Populated by forward(); MELTAudioAdapter reads aux_loss back to thread the
        # load-balancing loss up into the training loss, and the trainer reads both
        # back to log them. None outside of a forward call, and also None if every
        # frame in the batch was padding.
        self.aux_loss: torch.Tensor | None = None
        self.router_entropy: torch.Tensor | None = None

    def _stack_frames(self, audio_features: torch.Tensor) -> torch.Tensor:
        """Concatenate ``stack_factor`` consecutive frames along the feature axis."""
        return _stack_audio_frames(audio_features, self.stack_factor)

    def _get_output_features_shape(
        self,
        input_shape: tuple[int, int, int],
        features_attention_mask: torch.Tensor | None = None,
        device: torch.device | None = None,
    ) -> tuple[tuple[int, int, int], torch.Tensor | None]:
        """Same contract as MELTMLPAdapter: see ``_stacked_output_features_shape``."""
        return _stacked_output_features_shape(
            self.stack_factor, self.output_hidden_size, input_shape, features_attention_mask,
            device=device,
        )

    def forward(
        self, audio_features: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        audio_features = self._stack_frames(audio_features)
        if self.stack_factor > 1 and attention_mask is not None:
            attention_mask = _stack_attention_mask(
                attention_mask, self.stack_factor, audio_features.shape[1]
            )

        batch_size, seq_len, hidden_size = audio_features.shape
        flat_hidden = audio_features.reshape(-1, hidden_size)  # (N, D), N = batch_size * seq_len

        router_logits = self.router(flat_hidden)  # (N, num_experts)
        routing_weights = F.softmax(router_logits, dim=-1, dtype=torch.float32)
        topk_weights, topk_indices = routing_weights.topk(self.num_experts_per_tok, dim=-1)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        topk_weights = topk_weights.to(flat_hidden.dtype)

        final_hidden = torch.zeros(
            (flat_hidden.shape[0], self.output_hidden_size),
            dtype=flat_hidden.dtype,
            device=flat_hidden.device,
        )

        # Dense-masked dispatch (Mixtral-style): one-hot the (token, slot) -> expert
        # assignment so each expert can be run once over every token that picked it in
        # any of its k slots, without a python-level loop over individual tokens.
        expert_mask = F.one_hot(topk_indices, num_classes=self.num_experts).permute(2, 1, 0)

        for expert_idx in range(self.num_experts):
            slot, token_idx = torch.where(expert_mask[expert_idx])
            if token_idx.numel() == 0:
                continue
            expert_output = self.experts[expert_idx](flat_hidden[token_idx])
            expert_output = expert_output * topk_weights[token_idx, slot, None]
            final_hidden.index_add_(0, token_idx, expert_output)

        if self.shared_expert is not None:
            final_hidden = final_hidden + self.shared_expert(flat_hidden)

        hidden_states = final_hidden.reshape(batch_size, seq_len, self.output_hidden_size)
        hidden_states = self.post_norm(hidden_states) * self.gain

        self.aux_loss = self._load_balancing_loss(routing_weights, topk_indices, attention_mask)
        self.router_entropy = self._router_entropy(routing_weights, attention_mask)

        return hidden_states

    def _load_balancing_loss(
        self,
        routing_weights: torch.Tensor,
        topk_indices: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Switch-Transformer-style load-balancing loss, excluding padded frames.

        ``aux_loss = num_experts * sum_i(f_i * P_i)``, where ``f_i`` is the fraction of
        valid tokens that route to expert ``i`` in any of their top-k slots and ``P_i``
        is the mean full-softmax probability mass valid tokens place on expert ``i``.
        Padded frames are excluded so they can't skew the balance statistics.
        ``attention_mask`` here is the POST-stacking mask (``forward`` re-derives it
        with ``_stack_attention_mask`` before calling this), so a frame this routes
        over is a stacked group of ``stack_factor`` raw encoder frames, and the count
        excluded is stacked positions beyond ``ceil(valid_len / stack_factor)`` --
        never the ``stack_factor`` x as many raw frames underneath them.
        """
        if attention_mask is not None:
            valid = attention_mask.reshape(-1).to(torch.bool)
            if not valid.any():
                return None
            routing_weights = routing_weights[valid]
            topk_indices = topk_indices[valid]

        expert_mask = F.one_hot(topk_indices, num_classes=self.num_experts).to(routing_weights.dtype)
        tokens_per_expert = expert_mask.sum(dim=1).mean(dim=0)
        router_prob_per_expert = routing_weights.mean(dim=0)

        return self.num_experts * (tokens_per_expert * router_prob_per_expert).sum()

    def _router_entropy(
        self,
        routing_weights: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Mean Shannon entropy (nats) of the router's full softmax distribution.

        Averaged over valid (post-stacking, non-padded) frames only, the same
        exclusion ``_load_balancing_loss`` applies and for the same reason: a
        padded frame's routing is meaningless noise that would pull the reading
        toward the uniform distribution's maximum entropy. ``None`` under the
        same "no valid frames" condition as ``_load_balancing_loss``, and low
        entropy signals a router that has collapsed onto a few experts.
        """
        if attention_mask is not None:
            valid = attention_mask.reshape(-1).to(torch.bool)
            if not valid.any():
                return None
            routing_weights = routing_weights[valid]

        eps = torch.finfo(routing_weights.dtype).tiny
        per_token_entropy = -(routing_weights * routing_weights.clamp_min(eps).log()).sum(dim=-1)
        return per_token_entropy.mean()


class MELTQFormerAdapter(nn.Module):
    """
    Q-Former based audio adapter (similar to GraniteSpeechEncoderProjector).
    Uses learnable queries and cross-attention to downsample and project audio features.
    """

    def __init__(self, config: MELTConfig):
        super().__init__()
        adapter_cfg = getattr(config, "adapter_config", None)
        if adapter_cfg is None:
            raise ValueError(
                "MELTQFormerAdapter requires config.adapter_config to be set"
            )

        self.hidden_size = adapter_cfg.hidden_size
        # Read Q-Former parameters from adapter_config when present
        self.downsample_rate = getattr(
            adapter_cfg, "downsample_rate", getattr(config, "downsample_rate", 5)
        )
        self.window_size = getattr(
            adapter_cfg, "window_size", getattr(config, "window_size", 15)
        )
        self.num_queries = self.window_size // self.downsample_rate
        self.output_hidden_size = config.text_decoder_config.hidden_size

        self.query = nn.Parameter(
            torch.zeros(1, self.num_queries, adapter_cfg.hidden_size)
        )
        self.query.data.normal_(mean=0.0, std=1.0)

        # The adapter config is a MELTAdapterConfig, which no AutoModel maps to a
        # model class, so the Q-Former config is built from it explicitly. Cross-
        # attention reads the *encoder's* output, hence encoder_hidden_size.
        # Every layer cross-attends (the GraniteSpeech choice) rather than every
        # second one, which would leave a 2-layer Q-Former with one.
        self.qformer = Blip2QFormerModel(
            Blip2QFormerConfig(
                hidden_size=adapter_cfg.hidden_size,
                num_hidden_layers=adapter_cfg.num_hidden_layers,
                num_attention_heads=getattr(
                    adapter_cfg, "num_attention_heads", None
                )
                or max(1, adapter_cfg.hidden_size // 64),
                intermediate_size=adapter_cfg.intermediate_size,
                hidden_act=adapter_cfg.hidden_act,
                hidden_dropout_prob=adapter_cfg.dropout,
                attention_probs_dropout_prob=adapter_cfg.dropout,
                encoder_hidden_size=_get_encoder_hidden_size(
                    config.audio_encoder_config
                ),
                cross_attention_frequency=1,
            )
        )
        if _qk_norm_enabled(adapter_cfg):
            _add_qformer_qk_norm(self.qformer)

        # Final projection to text decoder hidden size
        self.linear = nn.Linear(adapter_cfg.hidden_size, self.output_hidden_size)

    def _get_output_features_shape(
        self,
        input_shape: tuple[int, int, int],
        features_attention_mask: torch.Tensor | None = None,
        device: torch.device | None = None,
    ) -> tuple[tuple[int, int, int], torch.Tensor | None]:
        """
        Compute the expected output shape after passing through this adapter.

        Args:
            input_shape: Shape of the adapter's input, (batch_size, seq_len, hidden_size).
                This is the *encoder output* shape, not the raw feature shape.
            features_attention_mask: Optional attention mask of shape (batch_size, seq_len)
            device: Device to build the output mask on.

        Returns:
            Tuple of (output_shape, output_attention_mask):
                - output_shape: (batch_size, output_seq_len, output_hidden_size)
                - output_attention_mask: a prefix mask; a window that holds any real
                  frame keeps all of its ``num_queries`` outputs (real audio occupies
                  a prefix of the frames, so ceil(valid_len / window_size) windows
                  are live). All ones when no input mask is given.
        """
        batch_size, seq_len, _ = input_shape
        nblocks = math.ceil(seq_len / self.window_size)
        output_seq_len = nblocks * self.num_queries
        output_shape = (batch_size, output_seq_len, self.output_hidden_size)

        if features_attention_mask is None:
            return output_shape, torch.ones(batch_size, output_seq_len, device=device)

        mask_device = device if device is not None else features_attention_mask.device
        valid_lengths = features_attention_mask.to(torch.long).sum(dim=-1)
        live_blocks = torch.div(
            valid_lengths + self.window_size - 1, self.window_size, rounding_mode="floor"
        )
        out_lengths = (live_blocks * self.num_queries).clamp(min=0, max=output_seq_len)
        positions = torch.arange(output_seq_len, device=mask_device)
        output_attention_mask = (
            positions.unsqueeze(0) < out_lengths.to(mask_device).unsqueeze(-1)
        ).to(features_attention_mask.dtype)
        return output_shape, output_attention_mask

    def forward(
        self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        batch_size, seq_len, dim = hidden_states.size()
        nblocks = math.ceil(seq_len / self.window_size)
        pad = nblocks * self.window_size - seq_len
        hidden_states = F.pad(hidden_states, (0, 0, 0, pad), "constant", 0)
        hidden_states = hidden_states.reshape(
            batch_size * nblocks, self.window_size, dim
        )

        encoder_attention_mask = None
        if attention_mask is not None:
            mask = F.pad(attention_mask.to(torch.long), (0, pad), "constant", 0)
            mask = mask.reshape(batch_size * nblocks, self.window_size)
            # A window with no real frame has every key masked, which makes the
            # softmax NaN and poisons the backward pass even though the output
            # is masked downstream. Let those windows see everything instead.
            encoder_attention_mask = torch.where(
                mask.any(dim=-1, keepdim=True), mask, torch.ones_like(mask)
            )

        # One copy of the learned queries per window
        queries = self.query.expand(batch_size * nblocks, -1, -1)
        query_output = self.qformer(
            query_embeds=queries,
            encoder_hidden_states=hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            return_dict=True,
        )
        # The Q-Former runs in fp32; match the projection's dtype
        last_hidden_state = query_output.last_hidden_state.to(self.linear.weight.dtype)
        return self.linear(
            last_hidden_state.reshape(batch_size, nblocks * self.num_queries, -1)
        )


def _conformer_layer_config(width: int, kernel_size: int, stride: int) -> Wav2Vec2BertConfig:
    """The config one Conformer adapter layer is built from.

    ``Wav2Vec2BertAdapterLayer`` takes its conv kernel and stride, and every width, from
    the config it is handed. Handing it the *encoder's* config, as this adapter once did,
    failed two ways (measured on CPU, board 2026-09-26):

    - The adapter's own ``adapter_stride`` / ``adapter_kernel_size`` drive the length and
      mask bookkeeping, while the layer's convs read the encoder config's copies. Set
      only the adapter's, and the two disagree: w2v-BERT at stride 5 emitted 750 frames
      (25 Hz) where the bookkeeping predicted 300 (10 Hz), so every audio embedding after
      the first was misplaced.
    - Only w2v-BERT's config carries the attributes the layer reads
      (``conformer_conv_dropout``, ``adapter_act``, ...). Whisper, MMS and mHuBERT could
      not build the adapter at all.

    So the layer's config is built here from the two knobs this adapter owns and the
    encoder's width. Everything else is w2v-BERT 2.0's own adapter recipe -- 64-wide
    heads, a 4x feed-forward, ReLU, no dropout but the convolution's 0.1 -- which is what
    that checkpoint's config declares, so w2v-BERT builds the same layer as before.
    """
    config = Wav2Vec2BertConfig(
        hidden_size=width,
        output_hidden_size=width,
        num_attention_heads=max(1, width // 64),
        intermediate_size=4 * width,
        adapter_kernel_size=kernel_size,
        adapter_stride=stride,
    )
    # The adapter's self-attention is Wav2Vec2BertSelfAttention, which has no flash path,
    # whatever attention implementation the encoder beside it runs.
    config._attn_implementation = "sdpa"
    return config


def _qk_norm_enabled(adapter_cfg) -> bool:
    """Whether the adapter's attention takes RMS-normalised queries and keys (QK-norm).

    Only an explicit ``True`` counts, and a config that does not carry the option, as
    every checkpoint trained before it existed, means off: QK-norm changes the function
    the adapter computes, so it must never switch on by default or by accident.
    """
    return adapter_cfg is not None and getattr(adapter_cfg, "qk_norm", False) is True


class _HeadNormLinear(nn.Linear):
    """``nn.Linear`` whose output is RMS-normalised per attention head (QK-norm).

    Bounds the attention logits regardless of the projection weights' scale; without it
    they grow with the weights under full-LR Adam, the softmax saturates, and the
    backward pass overflows in bf16. The normalisation runs in fp32.
    """

    def __init__(self, in_features: int, out_features: int, head_size: int):
        super().__init__(in_features, out_features)
        self.head_size = head_size
        self.norm_weight = nn.Parameter(torch.ones(head_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = super().forward(x)
        heads = y.float().unflatten(-1, (-1, self.head_size))
        heads = F.rms_norm(heads, (self.head_size,)) * self.norm_weight.float()
        return heads.flatten(-2).to(y.dtype)


def _add_qk_norm(layer: Wav2Vec2BertAdapterLayer) -> None:
    """Swap the layer's query and key projections for per-head normalising ones."""
    attn = layer.self_attn
    for name in ("linear_q", "linear_k"):
        old = getattr(attn, name)
        new = _HeadNormLinear(old.in_features, old.out_features, attn.head_size)
        new.load_state_dict(old.state_dict(), strict=False)
        setattr(attn, name, new)


def _add_qformer_qk_norm(qformer: nn.Module) -> None:
    """Swap the query and key projections of every Q-Former attention, self and cross, for
    per-head normalising ones. Same failure as the Conformer's (board 2026-10-09): the
    gradient norm grows without bound once the learning rate peaks."""
    attentions = [m for m in qformer.modules() if isinstance(m, Blip2QFormerMultiHeadAttention)]
    for attn in attentions:
        for name in ("query", "key"):
            old = getattr(attn, name)
            new = _HeadNormLinear(old.in_features, old.out_features, attn.attention_head_size)
            new.load_state_dict(old.state_dict(), strict=False)
            setattr(attn, name, new)


class MELTConformerAdapter(nn.Module):
    """
    Conformer-based audio adapter (similar to Wav2Vec2BertAdapter).
    Uses conformer layers with optional downsampling via strided convolutions.
    """

    def __init__(self, config: MELTConfig):
        super().__init__()
        encoder_config = config.audio_encoder_config
        adapter_config = getattr(config, "adapter_config", None) or encoder_config

        # Feature projection if output_hidden_size differs from hidden_size
        output_hidden_size = getattr(
            encoder_config, "output_hidden_size", encoder_config.hidden_size
        )
        if output_hidden_size != encoder_config.hidden_size:
            self.proj = nn.Linear(encoder_config.hidden_size, output_hidden_size)
            self.proj_layer_norm = nn.LayerNorm(
                output_hidden_size, eps=encoder_config.layer_norm_eps
            )
        else:
            self.proj = None
            self.proj_layer_norm = None

        # Prefer adapter_config values, fall back to encoder_config, then defaults
        num_adapter_layers = getattr(
            adapter_config,
            "num_adapter_layers",
            getattr(encoder_config, "num_adapter_layers", 1),
        )
        self.num_adapter_layers = num_adapter_layers
        self.layerdrop = getattr(
            adapter_config, "layerdrop", getattr(encoder_config, "layerdrop", 0.0)
        )

        self.kernel_size = getattr(
            adapter_config,
            "adapter_kernel_size",
            getattr(encoder_config, "adapter_kernel_size", 3),
        )
        self.stride = getattr(
            adapter_config,
            "adapter_stride",
            getattr(encoder_config, "adapter_stride", 2),
        )

        # The layer pads its convolutions by `stride // 2`; the length bookkeeping below
        # pads by `kernel_size // 2`. They only describe the same convolution when the
        # two agree, and a disagreement misplaces every audio embedding without an error.
        if self.kernel_size // 2 != self.stride // 2:
            raise ValueError(
                f"Conformer adapter kernel_size {self.kernel_size} and stride {self.stride} "
                f"pad differently ({self.kernel_size // 2} vs {self.stride // 2}), so the "
                "output length the adapter reports would not match what it emits. Use a "
                "kernel and stride with the same `// 2`, e.g. kernel == stride."
            )

        layer_config = _conformer_layer_config(
            output_hidden_size, self.kernel_size, self.stride
        )
        self.layers = nn.ModuleList(
            Wav2Vec2BertAdapterLayer(layer_config) for _ in range(num_adapter_layers)
        )
        if _qk_norm_enabled(adapter_config):
            for layer in self.layers:
                _add_qk_norm(layer)

        # Final projection to text decoder hidden size
        adapter_output_size = output_hidden_size
        self.output_hidden_size = config.text_decoder_config.hidden_size
        if adapter_output_size != self.output_hidden_size:
            self.out_proj = nn.Linear(adapter_output_size, self.output_hidden_size)
        else:
            self.out_proj = None

    def _compute_sub_sample_lengths_from_attention_mask(self, seq_lens):
        if seq_lens is None:
            return seq_lens
        pad = self.kernel_size // 2
        seq_lens = ((seq_lens + 2 * pad - self.kernel_size) / self.stride) + 1
        return seq_lens.floor()

    def _compute_output_seq_len(self, seq_len: int) -> int:
        """
        Compute the output sequence length after all conformer adapter layers.

        Each layer applies a strided convolution that reduces sequence length.
        Formula: out_len = floor((in_len + 2*pad - kernel_size) / stride + 1)
        """
        output_len = seq_len
        pad = self.kernel_size // 2
        for _ in range(self.num_adapter_layers):
            output_len = int(
                (output_len + 2 * pad - self.kernel_size) / self.stride + 1
            )
        return output_len

    def _get_output_features_shape(
        self,
        input_shape: tuple[int, int, int],
        features_attention_mask: torch.Tensor | None = None,
        device: torch.device | None = None,
    ) -> tuple[tuple[int, int, int], torch.Tensor | None]:
        """
        Compute the expected output shape after passing through this adapter.

        Args:
            input_shape: Shape of the adapter's input, (batch_size, seq_len, hidden_size).
                This is the *encoder output* shape, not the raw feature shape.
            features_attention_mask: Optional attention mask of shape (batch_size, seq_len)
            device: Device to build the output mask on. Defaults to the mask's own device.

        Returns:
            Tuple of (output_shape, output_attention_mask):
                - output_shape: (batch_size, output_seq_len, output_hidden_size)
                - output_attention_mask: Subsampled attention mask matching output_seq_len
        """
        batch_size, seq_len, _ = input_shape
        output_seq_len = self._compute_output_seq_len(seq_len)
        output_shape = (batch_size, output_seq_len, self.output_hidden_size)

        output_attention_mask = None
        if features_attention_mask is not None:
            # Non-padded lengths (robust, standard)
            non_padded_lengths = (
                features_attention_mask.to(torch.long).sum(dim=-1).to(torch.float32)
            )

            # Apply subsampling for each adapter layer
            out_lengths = non_padded_lengths
            for _ in range(self.num_adapter_layers):
                out_lengths = self._compute_sub_sample_lengths_from_attention_mask(
                    out_lengths
                )

            mask_device = device if device is not None else features_attention_mask.device
            out_lengths = (
                out_lengths.to(torch.long).clamp(min=0, max=output_seq_len).to(mask_device)
            )

            # Build boolean prefix mask of shape (B, output_seq_len)
            output_attention_mask = torch.zeros(
                (batch_size, output_seq_len),
                dtype=torch.bool,
                device=mask_device,
            )
            valid = out_lengths > 0
            if valid.any():
                output_attention_mask[
                    torch.arange(batch_size, device=mask_device)[valid],
                    out_lengths[valid] - 1,
                ] = True
                output_attention_mask = (
                    output_attention_mask.flip([-1]).cumsum(-1).flip([-1]).bool()
                )

        return output_shape, output_attention_mask

    def forward(
        self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        # Down project hidden_states if necessary
        if self.proj is not None and self.proj_layer_norm is not None:
            hidden_states = self.proj(hidden_states)
            hidden_states = self.proj_layer_norm(hidden_states)

        sub_sampled_lengths = None
        if attention_mask is not None:
            sub_sampled_lengths = (
                attention_mask.size(1) - (1 - attention_mask.int()).sum(1)
            ).to(hidden_states.device)

        for layer in self.layers:
            layerdrop_prob = torch.rand([])
            sub_sampled_lengths = self._compute_sub_sample_lengths_from_attention_mask(
                sub_sampled_lengths
            )
            if not self.training or (layerdrop_prob > self.layerdrop):
                hidden_states = layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    sub_sampled_lengths=sub_sampled_lengths,
                )

        # Final projection to text decoder hidden size
        if self.out_proj is not None:
            hidden_states = self.out_proj(hidden_states)

        return hidden_states


class MELTAudioAdapter(nn.Module):
    """
    Factory class for audio adapters that projects audio encoder outputs to text decoder space.

    Supports multiple architectures:
    - "mlp": Simple linear projection (Qwen2Audio style)
    - "qformer": Q-Former with learnable queries (GraniteSpeech style)
    - "conformer": Conformer adapter layers (Wav2Vec2Bert style)
    - "moe": Mixture of SwiGLU experts with top-k routing
    """

    def __init__(self, config: MELTConfig):
        super().__init__()
        architecture = config.adapter_config._type

        if architecture == "mlp":
            self.adapter = MELTMLPAdapter(config)
        elif architecture == "qformer":
            self.adapter = MELTQFormerAdapter(config)
        elif architecture == "conformer":
            self.adapter = MELTConformerAdapter(config)
        elif architecture == "moe":
            self.adapter = MELTMoEAdapter(config)
        else:
            raise ValueError(
                f"Unknown adapter architecture: {architecture}. Supported architectures: 'mlp', 'qformer', 'conformer', 'moe'"
            )

        logger.info("MELT instantiated with adapter architecture: %s", architecture)

    def forward(
        self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # Every adapter takes the same (hidden_states, attention_mask) signature, so
        # there is no isinstance ladder here. The MLP ignores the mask; the Conformer
        # and Q-Former attend with it; the MoE needs it because its load-balancing
        # loss must count real tokens only.
        output = self.adapter(hidden_states, attention_mask=attention_mask)
        aux_loss = getattr(self.adapter, "aux_loss", None)
        return output, aux_loss

    def _get_output_features_shape(
        self,
        input_shape: tuple[int, int, int],
        features_attention_mask: torch.Tensor | None = None,
        device: torch.device | None = None,
    ) -> tuple[tuple[int, int, int], torch.Tensor | None]:
        """
        Compute the expected output shape after passing through this adapter.

        Delegates to the underlying adapter implementation.

        Args:
            input_shape: Shape of the adapter's input, (batch_size, seq_len, hidden_size).
                This is the *encoder output* shape, not the raw feature shape.
            features_attention_mask: Optional attention mask of shape (batch_size, seq_len)
            device: Device to build any new mask on.

        Returns:
            Tuple of (output_shape, output_attention_mask):
                - output_shape: (batch_size, output_seq_len, output_hidden_size)
                - output_attention_mask: Adapter-specific output attention mask
        """
        return self.adapter._get_output_features_shape(
            input_shape, features_attention_mask, device=device
        )

    def freeze(self):
        """Freeze all adapter parameters."""
        for param in self.parameters():
            param.requires_grad = False

        return self


# =============================================================================
# Audio Encoder with Chunking Support
# =============================================================================


def _unfold_tensor(tensor: torch.Tensor, max_seq_len: int) -> torch.Tensor:
    """
    For a given tensor with shape of (N, T, D), if sequence length T is longer than max_seq_len,
    this function unfolds it to a (N*T', max_seq_len, D) where T' is T // max_seq_len.

    Args:
        tensor: Input tensor of shape (N, T, D)
        max_seq_len: Maximum sequence length for each chunk

    Returns:
        Unfolded tensor of shape (N*T', max_seq_len, D)
    """
    _, _, D = tensor.shape
    tensor = tensor.transpose(-1, -2)
    # N x D x 1 x T => N x (D x max_seq_len) x T'
    tensor = F.unfold(
        tensor[..., None, :], kernel_size=(1, max_seq_len), stride=(1, max_seq_len)
    )

    new_bsz, _, slen = tensor.shape
    tensor = tensor.reshape(new_bsz, -1, max_seq_len, slen)
    tensor = tensor.permute(0, 3, 2, 1)
    tensor = tensor.reshape(-1, max_seq_len, D).contiguous()
    return tensor


class MELTAudioEncoder(nn.Module):
    """
    Audio encoder module that encapsulates an audio model with chunking support.

    This module handles:
    - Loading the audio encoder model
    - Chunking long sequences that exceed max_seq_len

    Args:
        config: MELTConfig containing audio_encoder_config and chunking settings
    """

    def __init__(self, config: MELTConfig, load_pretrained: bool = True):
        super().__init__()
        self.config = config
        self.spec = get_encoder_spec_for_config(config.audio_encoder_config)

        # Maximum sequence length for chunking (default 500 like Phi4)
        self.max_seq_len = getattr(
            config.audio_encoder_config, "max_audio_seq_len", 500
        )

        # An encoder with a fixed input window (Whisper) rejects any other length
        # outright, so the chunk size is not a free parameter -- it must be the window.
        window = self.spec.window_frames
        if window is not None and self.max_seq_len != window:
            raise ValueError(
                f"Encoder '{config.audio_encoder}' only accepts inputs of exactly "
                f"{window} frames, so model.encoder.max_audio_seq_len must be {window} "
                f"(got {self.max_seq_len}). Longer audio is folded into whole windows "
                "by the chunking below."
            )

        # For a raw-waveform encoder `max_audio_seq_len` counts SAMPLES, not frames:
        # the conv frontend lives inside the encoder, so the chunking below cuts the
        # waveform itself. Left at a frame-sized default (1500) it would slice a 10 s
        # clip into ~100 chunks of 94 ms and hand each to the encoder separately --
        # wrong, but an error nowhere downstream. Hence the loud check here.
        if self.spec.is_waveform:
            stride = self.spec.total_stride
            sample_rate = round(1 / self.spec.frame_seconds)
            if self.max_seq_len < sample_rate or self.max_seq_len % stride != 0:
                raise ValueError(
                    f"Encoder '{config.audio_encoder}' consumes a raw waveform, so "
                    "model.encoder.max_audio_seq_len is a number of SAMPLES at "
                    f"{sample_rate} Hz (got {self.max_seq_len}). It must be at least "
                    f"one second ({sample_rate}) and a multiple of the encoder's total "
                    f"conv stride ({stride}) -- e.g. {sample_rate * 60} for 60 s."
                )

        # Initialize the audio encoder – when loading from a checkpoint the
        # pretrained weights are unnecessary (the checkpoint will overwrite
        # everything), so we use ``from_config`` which is much faster.
        if load_pretrained:
            model = AutoModel.from_pretrained(
                config.audio_encoder, config=config.audio_encoder_config
            )
        else:
            model = AutoModel.from_config(config.audio_encoder_config)

        # Encoder-decoder checkpoints (Whisper) resolve to the full model under
        # AutoModel; keep only the encoder.
        self.model = self.spec.unwrap(model)

        # Say which attention implementation the encoder ended up on. The value is
        # not persisted in a saved config (see train.py's ckpt branch), so a run's
        # log is the only place it is recorded, and `model.encoder.attn_implementation`
        # is worth nothing if nobody can tell afterwards whether it took effect.
        logger.info(
            "Audio encoder %s attention implementation: %s",
            type(self.model).__name__,
            getattr(self.model.config, "_attn_implementation", "unknown"),
        )

        # Validate that the encoder doesn't have an LM head
        if self.model.get_output_embeddings() is not None:
            raise ValueError(
                f"The audio encoder {self.model} should not have a LM Head. Please use a model without LM Head."
            )

    def output_lengths(self, input_lengths):
        """Map input frame counts to output frame counts for this encoder.

        The encoder half of the shape contract that adapters expose through
        ``_get_output_features_shape``. Identity for frame-synchronous encoders such as
        w2v-BERT; halves the length for Whisper's strided conv frontend.

        Chunk-aware, because ``forward`` folds anything longer than ``max_seq_len``
        into whole chunks and runs the encoder on each *separately*: the total is a
        sum of per-chunk lengths, not one pass over the whole sequence. Those two
        differ under a floor-rounding conv frontend -- HuBERT emits 2999 frames for
        960 000 samples but 2 x 1499 = 2998 for the same audio in two chunks -- and a
        one-frame disagreement with the real forward misaligns every audio embedding
        after it.
        """
        per_chunk = self.spec.output_lengths(self.max_seq_len)
        full_chunks = input_lengths // self.max_seq_len
        remainder = input_lengths - full_chunks * self.max_seq_len
        return full_chunks * per_chunk + self.spec.output_lengths(remainder)

    def forward(
        self,
        input_features: torch.Tensor,
        features_attention_mask: torch.Tensor | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        Forward pass through the audio encoder.

        Args:
            input_features: Audio features of shape (batch_size, seq_len, feature_dim)
            features_attention_mask: Attention mask of shape (batch_size, seq_len)
            output_attentions: Whether to output attention weights
            output_hidden_states: Whether to output hidden states
            return_dict: Whether to return a dict or tuple
            **kwargs: Additional arguments passed to the encoder

        Returns:
            Audio encoder hidden states
        """
        hidden_states = input_features
        bs, seq_len, _ = hidden_states.shape
        unfolded = False
        chunk_pad_size = 0

        # Handle long sequences by chunking
        if seq_len > self.max_seq_len:
            unfolded = True

            # Pad to multiple of max_seq_len for clean unfolding
            if seq_len % self.max_seq_len > 0:
                chunk_pad_size = self.max_seq_len - (seq_len % self.max_seq_len)

            if chunk_pad_size > 0:
                hidden_states = F.pad(
                    hidden_states, (0, 0, 0, chunk_pad_size), "constant", 0
                )

            # Unfold into chunks
            hidden_states = _unfold_tensor(hidden_states, self.max_seq_len)

            # Handle attention mask for unfolded tensor
            chunk_mask = None
            if features_attention_mask is not None:
                # Pad the attention mask similarly
                padded_mask = F.pad(
                    features_attention_mask, (0, chunk_pad_size), "constant", 0
                )
                padded_mask = padded_mask.unsqueeze(-1).float()
                chunk_mask = _unfold_tensor(padded_mask, self.max_seq_len)
                chunk_mask = chunk_mask.squeeze(-1).bool()
        else:
            chunk_mask = features_attention_mask

        # Encoders whose HF implementation takes (batch, features, time) -- Whisper --
        # are fed transposed here, so everything else in MELT keeps working in
        # (batch, time, features). Their output is already time-major.
        if self.spec.is_channel_major:
            hidden_states = hidden_states.transpose(1, 2)

        # A raw waveform travels through MELT as (batch, n_samples, 1) so the (B, T, F)
        # contract holds everywhere else; the encoder wants (batch, n_samples).
        if self.spec.is_waveform:
            hidden_states = hidden_states.squeeze(-1)

        # Group-norm wav2vec2-family checkpoints declare `return_attention_mask: false`
        # and are documented as degrading when masked -- they were pretrained on
        # zero-padded batches with no mask. MELT still needs a mask of its own to count
        # audio embeddings, so the mask is computed but stops here.
        encoder_attention_mask = chunk_mask if self.spec.passes_attention_mask else None

        # Pass through the encoder
        encoder_outputs = self.model(
            hidden_states,
            attention_mask=encoder_attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            **kwargs,
        )
        hidden_states = encoder_outputs[0]

        # Reshape back and remove padding if we unfolded
        if unfolded:
            hidden_states = hidden_states.reshape(bs, -1, hidden_states.shape[-1])
            if chunk_pad_size > 0:
                # chunk_pad_size counts *input* frames; a downsampling encoder emits
                # fewer, so trimming it verbatim would cut into real output. Take the
                # difference the padding makes to the last chunk rather than scaling
                # the pad -- the only form that is exact for a floor-rounding conv
                # frontend. (Zero in practice for fixed-window encoders, whose
                # processor already pads to whole windows.)
                output_pad_size = self.spec.output_lengths(
                    self.max_seq_len
                ) - self.spec.output_lengths(self.max_seq_len - chunk_pad_size)
                if output_pad_size > 0:
                    hidden_states = hidden_states[:, :-output_pad_size, :]

        return hidden_states

    def freeze(self):
        """Freeze all encoder parameters."""
        for param in self.parameters():
            param.requires_grad = False

        return self

    def train(self, mode: bool = True):
        """Stay in eval mode while frozen, if ``config.eval_when_frozen`` asks for it.

        HF's ``Trainer.train()`` calls ``model.train()`` once at the start of training and
        again after every evaluation round, which recurses down to every submodule
        including this one -- MELT never puts a frozen encoder back into eval mode on its
        own. So a frozen encoder's layerdrop, dropout and (wav2vec2 family) SpecAugment
        fire on every training step regardless of freeze, while every evaluation sees
        clean features: measured on real speech (``frozen_encoder_train_mode.py``, board
        2026-09-26) as a relative L2 error between train- and eval-mode last hidden states
        of 0.36 (w2v-BERT 2.0) to 0.76 (MMS-1b), with SpecAugment already pinned off.

        A frozen module has no gradient to regularise, so eval is the mode that matches
        what it is: not being trained. Opt-in (``config.eval_when_frozen``, default
        ``False``) rather than unconditional, so this can be A/B'd against the existing
        behaviour before it becomes the default for anything already running.

        ``mode=False`` (an explicit ``.eval()`` call) is untouched either way. A partially
        frozen encoder -- some but not all parameters trainable, which nothing in MELT
        constructs today -- is treated as not frozen: this is a NO gate, not a mixed one.
        """
        force_eval = (
            mode
            and self.config.eval_when_frozen
            and not any(p.requires_grad for p in self.parameters())
        )
        return super().train(mode=False if force_eval else mode)


class MELTAudioStack(nn.Module):
    """Audio stack = encoder + adapter.

    This mirrors the historical behavior of :class:`MELTAudioEncoder` (which used to
    include the adapter), but keeps the responsibilities separated.
    """

    def __init__(self, config: MELTConfig, load_pretrained: bool = True):
        super().__init__()
        self.config = config
        self.encoder = MELTAudioEncoder(config, load_pretrained=load_pretrained)
        self.adapter = MELTAudioAdapter(config)

    def forward(
        self,
        input_features: torch.Tensor,
        features_attention_mask: torch.Tensor | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        hidden_states = self.encoder(
            input_features,
            features_attention_mask=features_attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            **kwargs,
        )
        # The adapter sees the ENCODER's mask, not the raw one: for a downsampling
        # encoder the two have different lengths, and handing over the raw one would
        # silently disagree with what _get_output_features_shape below predicts.
        encoder_mask = self._encoder_output_mask(features_attention_mask, hidden_states.shape[1])
        return self.adapter(hidden_states, attention_mask=encoder_mask)

    def _encoder_output_mask(
        self,
        features_attention_mask: torch.Tensor | None,
        encoder_seq_len: int,
    ) -> torch.Tensor | None:
        """Map a mask over raw feature frames to one over encoder output frames.

        Real audio always occupies a prefix of the frames -- of the whole input for an
        unchunked encoder, and of each window for a chunked one -- so mapping the
        lengths and rebuilding a prefix mask is exact either way.
        """
        if features_attention_mask is None:
            return None
        in_lengths = features_attention_mask.to(torch.long).sum(dim=-1)
        out_lengths = self.encoder.output_lengths(in_lengths).clamp(min=0, max=encoder_seq_len)
        positions = torch.arange(encoder_seq_len, device=features_attention_mask.device)
        mask = positions.unsqueeze(0) < out_lengths.unsqueeze(-1)
        return mask.to(features_attention_mask.dtype)

    def _get_output_features_shape(
        self,
        input_features: torch.Tensor,
        features_attention_mask: torch.Tensor | None = None,
    ) -> tuple[tuple[int, int, int], torch.Tensor | None]:
        """
        Compute the shape and validity mask of what this stack emits, without running it.

        Composes the two halves of the shape contract: the encoder's frame-rate change
        first, then the adapter's. Callers pass the *raw feature extractor* output, which
        is why the encoder half cannot be skipped -- assuming the encoder is
        length-preserving injects the wrong number of audio placeholder embeddings for
        anything with a strided frontend.

        Args:
            input_features: Raw features of shape (batch_size, seq_len, feature_dim)
            features_attention_mask: Optional mask of shape (batch_size, seq_len)

        Returns:
            Tuple of (output_shape, output_attention_mask).
        """
        batch_size, seq_len, _ = input_features.shape
        device = input_features.device

        encoder_seq_len = self.encoder.output_lengths(seq_len)
        encoder_shape = (batch_size, encoder_seq_len, input_features.shape[-1])

        encoder_mask = self._encoder_output_mask(features_attention_mask, encoder_seq_len)

        return self.adapter._get_output_features_shape(
            encoder_shape, encoder_mask, device=device
        )

    def freeze(self):
        """Freeze all stack parameters (encoder + adapter)."""
        for param in self.parameters():
            param.requires_grad = False

        return self


# =============================================================================
# MELT Model Classes
# =============================================================================


class MELTPreTrainedModel(PreTrainedModel):
    """Base class for MELT models."""

    config_class = MELTConfig
    base_model_prefix = "melt"
    _skip_keys_device_placement = ["past_key_values"]
    # Multiplier on the MoE load-balancing term of the training loss. 1.0 means
    # `router_aux_loss_coef * aux_loss`, which is right whenever the model is called on
    # its own. MELTTrainer sets it for the duration of a training step, because the
    # HF Trainer rescales the model loss in a way that is correct for the
    # globally-normalised cross-entropy but not for a per-micro-batch mean.
    aux_loss_scale: float = 1.0

    def _aux_loss_term(self, aux_loss: torch.Tensor) -> torch.Tensor:
        """The MoE router load-balancing contribution to the loss."""
        return self.config.adapter_config.router_aux_loss_coef * self.aux_loss_scale * aux_loss

    # Lets `--trainer.gradient_checkpointing true` reach the wrapped decoder.
    # HF's _set_gradient_checkpointing walks self.modules() and flips the flag
    # on every submodule that already carries it (the decoder's per-layer
    # GradientCheckpointingLayer blocks do), raising if it finds none -- so a
    # mis-wired model fails loudly instead of silently training uncheckpointed.
    #
    # This was False from 43c6b85a, an unrelated cleanup commit ("remove utils
    # dir") that carried no recorded incompatibility, so it reads as an
    # untouched default rather than a finding. It matters for DDP: FSDP2 gets
    # activation checkpointing from accelerate (fsdp_activation_checkpointing),
    # but DDP has no equivalent and this HF flag is its only route -- and
    # activations, not optimizer state, are what overflow the card on a 2 B
    # decoder (16.21 GB resident, 55.01 GB after a single 60 s utterance's
    # forward+backward).
    supports_gradient_checkpointing = True
    # The text decoder supports flash attention and every campaign run trains
    # with it, but this wrapper claimed otherwise, so `from_pretrained(
    # attn_implementation="flash_attention_2")` was refused outright and
    # inference had no way to ask for it.  It fell back to sdpa, which on an
    # H100 dispatches the decode step to the cuDNN backend -- and that backend
    # is not deterministic: five identical batched `generate()` calls returned
    # five different transcripts (#118).  The False here was never a finding,
    # it dates from a rename commit (10887a1) and predates flash attention in
    # this codebase.  Note that *deleting* the line would not help: transformers'
    # own default for the attribute is False.
    _supports_flash_attn = True
    _supports_sdpa = True

    @staticmethod
    def _backbone_supports(sub_config: PretrainedConfig, implementation: str) -> bool:
        """Whether the backbone ``AutoModel`` builds for *sub_config* can run it.

        Read off the model class transformers would instantiate, via the same
        class attributes transformers checks itself, so this tracks the library
        rather than a list maintained here.  Support really is per encoder: in
        transformers 5.16.1, Whisper, Wav2Vec2, HuBERT and Qwen2-Audio all take
        ``flash_attention_2`` while Wav2Vec2-BERT and WavLM do not.

        Anything unrecognised -- a custom kernel spec such as
        ``kernels-community/...`` -- answers False, so the backbone is left on
        its own default rather than handed a value that may not apply to it.
        """
        if implementation == "eager":
            return True
        flag = {
            "sdpa": "_supports_sdpa",
            "flash_attention_2": "_supports_flash_attn",
            "flash_attention_3": "_supports_flash_attn",
            "flex_attention": "_supports_flex_attn",
        }.get(implementation)
        if flag is None:
            return False
        try:
            model_class = MODEL_MAPPING[type(sub_config)]
        except (KeyError, ImportError, ValueError):
            return False
        return bool(getattr(model_class, flag, False))

    @classmethod
    def _propagate_attn_implementation(cls, config: MELTConfig) -> None:
        """Carry the caller's ``attn_implementation`` into the sub-configs.

        ``from_pretrained`` resolves ``attn_implementation=`` onto the composite
        config, and :class:`MELTConfig` deliberately does not broadcast it (each
        sub-config should keep what it was built with).  Nothing then carried
        the request down, so asking for one was silently ignored and both
        backbones were built with whatever transformers defaults to -- the other
        half of #118.

        The decoder takes the request unconditionally: it is the knob every
        train YAML sets (``model.decoder.attn_implementation``) and the one
        ``train.py`` re-applies on the ``model.ckpt`` path, so a decoder that
        cannot honour it should fail loudly rather than quietly run something
        else.  The audio encoder takes it only if its own model class supports
        it, because the two backbones do not have to agree: with
        Wav2Vec2-BERT, which has no flash-attention kernel in transformers
        5.16.1, forcing the decoder's choice onto the encoder makes the model
        unloadable ("Wav2Vec2BertModel does not support Flash Attention 2
        yet"), while a Whisper or Wav2Vec2 encoder takes the same value
        happily.

        A sub-config that already carries an explicit value keeps it.  A
        round-tripped checkpoint deserialises its sub-configs with
        ``_attn_implementation`` unset (see
        ``test_saved_config_does_not_carry_the_attn_implementation``), so a
        value being present means somebody set it on purpose.
        """
        requested = config._attn_implementation
        if requested is None:
            return

        decoder_config = config.text_decoder_config
        if decoder_config is not None and decoder_config._attn_implementation is None:
            decoder_config._attn_implementation = requested

        encoder_config = config.audio_encoder_config
        if encoder_config is not None and encoder_config._attn_implementation is None:
            if cls._backbone_supports(encoder_config, requested):
                encoder_config._attn_implementation = requested
            else:
                logger.info(
                    "Audio encoder %s has no %s kernel in this transformers "
                    "version; leaving it on the default. The decoder still uses "
                    "%s.",
                    getattr(encoder_config, "model_type", type(encoder_config).__name__),
                    requested,
                    requested,
                )

    def _init_weights(self, module: nn.Module):
        """Initialize the weights for MELT adapter modules.

        Weight initialization follows the patterns from:
        - Qwen2Audio: Standard normal initialization for Linear layers
        - GraniteSpeech: Query parameter initialization for Q-Former
        - Wav2Vec2Bert: Kaiming initialization for Conv1d, xavier for attention biases
        """
        std = self.config.initializer_range

        # Q-Former adapter query initialization (GraniteSpeech style)
        if isinstance(module, MELTQFormerAdapter):
            module.query.data.normal_(mean=0.0, std=1.0)

        # MLP adapter initialization (Qwen2Audio style)
        elif isinstance(module, MELTMLPAdapter):
            module.fc1.weight.data.normal_(mean=0.0, std=std)
            if module.fc1.bias is not None:
                module.fc1.bias.data.zero_()

            module.fc2.weight.data.normal_(mean=0.0, std=std)
            if module.fc2.bias is not None:
                module.fc2.bias.data.zero_()

            module.post_norm.weight.data.fill_(1.0)
            module.post_norm.bias.data.zero_()

            # Keep the initial injected-audio scale small for stability.
            module.gain.data.fill_(0.1)

        # MoE adapter initialization (Mixtral/DeepSeek-MoE style SwiGLU experts)
        elif isinstance(module, MELTMoEAdapter):
            module.router.weight.data.normal_(mean=0.0, std=std)

            experts = list(module.experts)
            if module.shared_expert is not None:
                experts = experts + [module.shared_expert]
            for expert in experts:
                expert.gate_proj.weight.data.normal_(mean=0.0, std=std)
                expert.up_proj.weight.data.normal_(mean=0.0, std=std)
                expert.down_proj.weight.data.normal_(mean=0.0, std=std)

            module.post_norm.weight.data.fill_(1.0)
            module.post_norm.bias.data.zero_()

            # Same rationale as the MLP adapter: keep the initial injected-audio
            # scale small for stability.
            module.gain.data.fill_(0.1)

        # Conformer adapter initialization (Wav2Vec2Bert style)
        elif isinstance(module, MELTConformerAdapter):
            if module.proj is not None:
                module.proj.weight.data.normal_(mean=0.0, std=std)
                if module.proj.bias is not None:
                    module.proj.bias.data.zero_()
            if module.out_proj is not None:
                module.out_proj.weight.data.normal_(mean=0.0, std=std)
                if module.out_proj.bias is not None:
                    module.out_proj.bias.data.zero_()

        # Generic Linear layers (Qwen2Audio style)
        elif isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()

        # Conv1d layers (Wav2Vec2Bert style - Kaiming initialization)
        elif isinstance(module, nn.Conv1d):
            nn.init.kaiming_normal_(module.weight)
            if module.bias is not None:
                k = math.sqrt(
                    module.groups / (module.in_channels * module.kernel_size[0])
                )
                nn.init.uniform_(module.bias, a=-k, b=k)

        # LayerNorm and BatchNorm (common pattern)
        elif isinstance(module, (nn.LayerNorm, nn.BatchNorm1d, nn.GroupNorm)):
            if module.weight is not None:
                module.weight.data.fill_(1.0)
            if module.bias is not None:
                module.bias.data.zero_()

        # Embedding layers
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()


def _union_eos_token_ids(*eos_token_ids: int | list[int] | None) -> list[int]:
    """The stop ids in every ``eos_token_id`` given (scalar, list or unset), in first-seen order."""
    flat = [i for eos in eos_token_ids if eos is not None for i in ([eos] if isinstance(eos, int) else eos)]
    return list(dict.fromkeys(flat))


class MELTForCausalLM(MELTPreTrainedModel, GenerationMixin):
    r"""
    MELT model for conditional generation, consisting of an audio encoder, audio adapter, and text decoder.

    The model takes audio features as input, processes them through an encoder, projects them to the
    text decoder's embedding space via an adapter, and generates text autoregressively.
    """

    # When loading from a local checkpoint the audio encoder and text decoder
    # weights are supplied by the checkpoint itself.  We mark their keys as
    # *ignorable-on-missing* so that ``from_pretrained`` does not complain if
    # only the adapter weights were saved (partial checkpoint).
    _keys_to_ignore_on_load_missing = ["audio_stack.encoder.*", "text_decoder.*"]

    def __init__(self, config: MELTConfig, load_backbones: bool = False):
        """
        Args:
            load_backbones: whether to pull the encoder/decoder backbones'
                pretrained weights via ``from_pretrained``. Fresh-build callers
                must pass ``True`` explicitly. Left ``False`` by default so
                that ``MELTForCausalLM.from_pretrained(ckpt)`` -- which
                constructs the shell via ``cls(config, *model_args,
                **model_kwargs)`` before overwriting it with the checkpoint's
                own state dict -- never redundantly re-downloads a backbone.
        """
        super().__init__(config)

        # Before the backbones are built, so they are constructed with the
        # attention implementation the caller asked for.
        self._propagate_attn_implementation(config)

        # Initialize the text decoder (language model)
        self.text_decoder = self._create_text_stack(config, load_backbones)

        # Cache EOS token id once to avoid repeated config lookups and temporary
        # tensor allocations inside _inject_tensor on every forward pass.
        eos_id = self.text_decoder.config.eos_token_id
        self._eos_token_id: int = eos_id[0] if isinstance(eos_id, list) else eos_id

        # Initialize the audio stack (encoder model + adapter)
        self.audio_stack = self._create_audio_stack(config, load_backbones)

        # Sync attention implementation between config and models
        self.config.audio_encoder_config._attn_implementation = (
            self.audio_stack.encoder.model.config._attn_implementation
        )
        self.config.text_decoder_config._attn_implementation = (
            self.text_decoder.config._attn_implementation
        )
        self.audio_stack.encoder.model.config = self.config.audio_encoder_config
        self.text_decoder.config = self.config.text_decoder_config

        # Initialize weights and apply final processing. post_init() walks
        # named_children() and merges each child's own tied-weights keys
        # (prefixed with the child's name) automatically -- no manual
        # _tied_weights_keys propagation needed here.
        self.post_init()

    # -----------------------------------------------------------------
    # Sub-model factory methods
    # -----------------------------------------------------------------

    @staticmethod
    def _create_text_stack(config: MELTConfig, load_backbones: bool):
        """Instantiate the text decoder (language model).

        When ``load_backbones`` is ``True`` (i.e. we are creating a *fresh*
        model), the decoder is loaded via ``from_pretrained`` so that it ships
        with pretrained weights.

        When ``False`` (i.e. ``MELTForCausalLM.from_pretrained`` is loading a
        local checkpoint), we use ``from_config`` instead -- the checkpoint's
        own state-dict will overwrite all weights, so downloading the original
        pretrained weights would be wasteful.
        """
        if load_backbones and config.text_decoder is not None:
            decoder = AutoModelForCausalLM.from_pretrained(
                config.text_decoder, config=config.text_decoder_config
            )
            # from_pretrained swaps the generation_config transformers built from `config`
            # for one rebuilt from the Hub's files, which lacks any eos id merged into
            # `config` since (the chat turn-end token, #124): generation then runs on to
            # max_new_tokens. Add those back, keeping the stop ids the Hub itself lists.
            decoder.generation_config.eos_token_id = _union_eos_token_ids(
                decoder.generation_config.eos_token_id, config.text_decoder_config.eos_token_id
            )
            return decoder
        return AutoModelForCausalLM.from_config(config.text_decoder_config)

    @staticmethod
    def _create_audio_stack(config: MELTConfig, load_backbones: bool) -> MELTAudioStack:
        """Instantiate the audio stack (encoder + adapter).

        Mirrors :meth:`_create_text_stack` -- the audio encoder inside the
        stack is loaded via ``from_pretrained`` only when we are creating a
        fresh model; otherwise ``from_config`` is used.
        """
        load_pretrained = bool(load_backbones and config.audio_encoder is not None)
        return MELTAudioStack(config, load_pretrained=load_pretrained)

    # -----------------------------------------------------------------
    # Weight initialisation (overrides MELTPreTrainedModel._init_weights)
    # -----------------------------------------------------------------

    def _init_weights(self, module: nn.Module):
        """Initialise weights, skipping pre-trained sub-models.

        The text decoder and audio encoder carry their own pretrained weights
        (loaded via ``from_pretrained`` or supplied by the checkpoint).  We
        must **not** re-initialise them with the generic random-init rules
        defined in the base class; only MELT-specific adapter modules should
        be touched.
        """
        # Skip modules that belong to pretrained sub-models.
        if hasattr(self, "text_decoder") and module in self.text_decoder.modules():
            return
        if (
            hasattr(self, "audio_stack")
            and hasattr(self.audio_stack, "encoder")
            and hasattr(self.audio_stack.encoder, "model")
            and module in self.audio_stack.encoder.model.modules()
        ):
            return

        # Delegate adapter / generic initialisation to the base class.
        super()._init_weights(module)

    def get_input_embeddings(self):
        return self.text_decoder.get_input_embeddings()

    def get_output_embeddings(self):
        return self.text_decoder.get_output_embeddings()

    def set_input_embeddings(self, value):
        self.text_decoder.set_input_embeddings(value)

    def set_output_embeddings(self, new_embeddings):
        return self.text_decoder.set_output_embeddings(new_embeddings)

    def _inject_tensor(
        self,
        source_tensor: torch.Tensor,  # audio embeddings (b, s_a, d) or masks (b, s_a)
        target_tensor: torch.Tensor,  # text embeddings (b, s_t, d) or masks (b, s_t)
        inject_token_id: int,  # token id to inject at
        input_ids: torch.Tensor,  # token ids (b, s_t), with inject_token_id in them
        source_lengths: torch.Tensor,  # lengths of source tensor (b, max_num_injects), where max_num_injects is the max number of inject_token_id in input_ids
        source_tensor_mask: torch.Tensor
        | None = None,  # mask for source tensor (b, s_a), only used for embeddings
        pad_item: torch.Tensor
        | float = 0.0,  # item to pad with for masks (float) or embeddings (tensor of shape (d,))
    ) -> torch.Tensor:
        """
        Inject source_tensor embeddings or masks into target_tensor at positions specified by input_ids.
        For each batch item [i], for each occurrence of inject_token_id in input_ids [i,j] we inject a part of source_tensor
        dictated by source_lengths[i, j].

        This function inserts source slices into the middle of target_tensor (rather than replacing),
        so the resulting sequences may be longer than the original. The output is left-padded to
        the longest sequence.

        For embeddings (ndim=3): uses the decoder's eos_token embedding for padding.
        For attention masks (ndim=2): uses pad_item value for padding.

        Returns:
            Tensor of shape (batch_size, max_new_seq_len, hidden_size) for embeddings,
            or (batch_size, max_new_seq_len) for masks, with left-padding.
        """
        ndim = target_tensor.ndim
        B, S_t = target_tensor.shape[0], input_ids.shape[1]
        device = target_tensor.device

        # The inject token must be present in at least one batch item.  If it
        # isn't, the caller is using the method incorrectly (no audio to inject
        # but _inject_tensor was still called).
        if not input_ids.eq(inject_token_id).any():
            raise ValueError(
                f"Inject token ID {inject_token_id} not found in any input_ids "
                f"(first row[:32]={input_ids[0, :32].tolist()}). "
                f"_inject_tensor must only be called when audio tokens are present in the batch."
            )

        # Step D: look up the EOS embedding via direct weight indexing (no tmp tensor /
        # forward pass). self._eos_token_id is cached once in __init__.
        # For masks (2D) keep the raw Python float for torch.full (no GPU sync).
        if ndim == 3:
            hidden_size = target_tensor.shape[-1]
            pad_embed = self.text_decoder.get_input_embeddings().weight[self._eos_token_id]  # (D,)
        else:
            pad_float = float(pad_item)

        # Step A: bulk-transfer the small integer/bool control tensors to CPU once.
        # This eliminates every per-batch-item .item(), .tolist(), GPU nonzero, and
        # len(cuda_tensor) sync, replacing them with a single bulk host transfer.
        input_ids_cpu = input_ids.cpu()            # (B, S_t)
        source_lengths_cpu = source_lengths.cpu()  # (B, max_injects)
        source_tensor_mask_cpu = source_tensor_mask.cpu() if source_tensor_mask is not None else None

        # ----------------------------------------------------------------
        # Step B: fully-vectorized index computation — zero GPU syncs.
        #
        # Key identity for output position of a token at (batch b, seq pos j):
        #
        #   out_pos(b, j) = j
        #                   - inject_ci(b, j)              # remove inject placeholders
        #                   + audio_cumsum[b, inject_ci(b,j)]  # insert audio frames
        #                   + pad_offset[b]                # left-padding
        #
        # where inject_ci(b, j) = # inject tokens STRICTLY before position j in item b.
        # ----------------------------------------------------------------

        inject_mask_cpu = input_ids_cpu.eq(inject_token_id)  # (B, S_t) bool
        text_mask_cpu = ~inject_mask_cpu

        # inject_ci[b, j] = exclusive cumsum of inject tokens (# injects before j)
        inject_ci = inject_mask_cpu.long().cumsum(dim=1) - inject_mask_cpu.long()  # (B, S_t)

        # audio_cumsum_cpu[b, k] = total audio frames contributed by the first k injects
        # Shape (B, max_injects+1); audio_cumsum_cpu[:, 0] == 0 (prepended by F.pad).
        valid_lens_cpu = source_lengths_cpu.clamp(min=0)  # negative padding sentinel → 0
        max_injects = valid_lens_cpu.shape[1]
        audio_cumsum_cpu = F.pad(valid_lens_cpu.long().cumsum(dim=1), (1, 0))  # (B, max_injects+1)

        # Per-item output lengths and left-pad offsets (all CPU arithmetic, no sync)
        out_lengths = text_mask_cpu.long().sum(dim=1) + valid_lens_cpu.sum(dim=1)  # (B,)
        max_out_len = int(out_lengths.max())
        pad_offsets = (max_out_len - out_lengths).unsqueeze(1)  # (B, 1)

        # ---- Text token output positions ----
        # audio_at_ci[b, j] = audio_cumsum[b, inject_ci[b, j]]  (look up cumulative frames at j)
        audio_at_ci = torch.gather(
            audio_cumsum_cpu, dim=1,
            index=inject_ci.clamp(0, max_injects),
        )  # (B, S_t)
        j_range = torch.arange(S_t, dtype=torch.long).unsqueeze(0)  # (1, S_t)
        text_out_pos_cpu = j_range - inject_ci + audio_at_ci + pad_offsets  # (B, S_t)

        # Flatten to only the non-inject (text) positions
        text_b_cpu, text_j_cpu = text_mask_cpu.nonzero(as_tuple=True)
        text_out_cpu = text_out_pos_cpu[text_b_cpu, text_j_cpu]

        # ---- Audio frame output positions ----
        # For the k-th inject of item b at original position p = inject_positions_2d[b, k]:
        #   first_frame_out_pos = pad_offset[b] + (p - k) + audio_cumsum[b, k]
        inj_b_cpu, inj_j_cpu = inject_mask_cpu.nonzero(as_tuple=True)
        inj_k_cpu = inject_ci[inj_b_cpu, inj_j_cpu]

        # inject_positions_2d[b, k] = original seq position of the k-th inject in item b
        inject_positions_2d = torch.zeros(B, max_injects, dtype=torch.long)
        inject_positions_2d[inj_b_cpu, inj_k_cpu] = inj_j_cpu

        k_range = torch.arange(max_injects, dtype=torch.long).unsqueeze(0)  # (1, max_injects)
        audio_block_start = (
            pad_offsets + inject_positions_2d - k_range + audio_cumsum_cpu[:, :max_injects]
        )  # (B, max_injects) — output position of first frame for each audio block

        has_audio = bool(valid_lens_cpu.sum() > 0)
        if has_audio:
            max_audio = int(valid_lens_cpu.max())
            f_range = torch.arange(max_audio, dtype=torch.long)

            # audio_valid_mask[b, k, f] = True if frame f belongs to inject k of item b
            audio_valid_mask = f_range.view(1, 1, -1) < valid_lens_cpu.unsqueeze(2)  # (B, max_injects, max_audio)

            # Source index in the (already-filtered) valid source: audio_cumsum[b,k] + f
            src_frame_idx = audio_cumsum_cpu[:, :max_injects].unsqueeze(2) + f_range  # (B, max_injects, max_audio)
            out_frame_idx = audio_block_start.unsqueeze(2) + f_range  # (B, max_injects, max_audio)
            batch_idx_3d = torch.arange(B, dtype=torch.long).view(B, 1, 1).expand_as(audio_valid_mask)

            audio_b_cpu = batch_idx_3d[audio_valid_mask]   # (total_valid_frames,)
            audio_src_cpu = src_frame_idx[audio_valid_mask]  # filtered-source index
            audio_out_cpu = out_frame_idx[audio_valid_mask]  # output position

            # Translate filtered source indices → actual indices in source_tensor[b].
            # valid_src_map[b, k] = actual position of the k-th valid frame of item b.
            if source_tensor_mask_cpu is not None:
                mask_ci = (
                    source_tensor_mask_cpu.long().cumsum(dim=1) - source_tensor_mask_cpu.long()
                )  # per-row exclusive cumsum of valid-frame count
                max_valid_src = int(source_tensor_mask_cpu.sum(dim=1).max())
                valid_src_map = torch.zeros(B, max_valid_src, dtype=torch.long)
                msk_b_cpu, msk_j_cpu = source_tensor_mask_cpu.nonzero(as_tuple=True)
                valid_src_map[msk_b_cpu, mask_ci[msk_b_cpu, msk_j_cpu]] = msk_j_cpu
                audio_src_cpu = valid_src_map[audio_b_cpu, audio_src_cpu]
            # else: audio_src_cpu already indexes source_tensor[b] directly

        # ----------------------------------------------------------------
        # Step C: single pre-allocated output tensor, filled with pad value.
        # ----------------------------------------------------------------
        if ndim == 3:
            out = target_tensor.new_zeros(B, max_out_len, hidden_size)
            out[:] = pad_embed  # broadcast (D,) → (B, S, D)
        else:
            out = torch.full(
                (B, max_out_len), pad_float,
                dtype=target_tensor.dtype, device=device,
            )

        # Single scatter for all text tokens across the full batch
        text_b = text_b_cpu.to(device)
        text_j = text_j_cpu.to(device)
        text_out = text_out_cpu.to(device)
        out[text_b, text_out] = target_tensor[text_b, text_j]

        # Single scatter for all audio frames across the full batch.
        # Cast to out.dtype in case source_tensor uses a narrower type (e.g. Bool
        # encoder_outputs_mask injected into a Long attention_mask).
        if has_audio:
            audio_b = audio_b_cpu.to(device)
            audio_src = audio_src_cpu.to(device)
            audio_out = audio_out_cpu.to(device)
            out[audio_b, audio_out] = source_tensor[audio_b, audio_src].to(out.dtype)

        return out

    def _get_text_embeddings(self, input_ids):
        embedding = self.text_decoder.get_input_embeddings()
        return embedding(input_ids)

    def _get_audio_embeddings(
        self,
        input_features,
        features_attention_mask,
        output_attentions,
        output_hidden_states,
        return_dict,
        **kwargs_encoder,
    ):
        encoder_hidden_states, aux_loss = self.audio_stack(
            input_features,
            features_attention_mask=features_attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            **kwargs_encoder,
        )

        # Create attention mask for encoder outputs
        if features_attention_mask is not None:
            # Tuple of (output_shape, output_attention_mask):
            # - output_shape: (batch_size, output_seq_len, output_hidden_size)
            # - output_attention_mask: Subsampled attention mask matching output_seq_len
            output_shape, encoder_outputs_mask = (
                self.audio_stack._get_output_features_shape(
                    input_features, features_attention_mask
                )
            )
        else:
            output_shape = encoder_hidden_states.shape
            encoder_outputs_mask = torch.ones(
                encoder_hidden_states.shape[:2],
                dtype=torch.long,
                device=encoder_hidden_states.device,
            )

        # The audio stack might have modified the audio lengths (e.g., subsampling in conformer).
        # We need to compute the new audio lengths after the audio stack.

        # TODO: IMPORTANT -- this implementation only works if the is only one audio per batch item!
        # The reason why it breaks is with more than one is because audio_lengths should be
        # a list of lists of lenghts. Moreover, since we concatenate them and process them together in the audio encoder
        # we will have to compute the new lengths for each audio accordingly.
        audio_lengths = encoder_outputs_mask.sum(dim=1).unsqueeze(-1)

        return encoder_hidden_states, encoder_outputs_mask, audio_lengths, aux_loss

    def _merge_embeddings(
        self,
        decoder_input_embs,
        encoder_hidden_states,
        encoder_outputs_mask,
        audio_lengths,
        input_ids,
        attention_mask,
        labels,
    ):
        """Replace placeholder audio tokens with actual audio embeddings."""
        decoder_input_embs = self._inject_tensor(
            source_tensor=encoder_hidden_states,
            target_tensor=decoder_input_embs,
            inject_token_id=self.config.audio_token_id,
            input_ids=input_ids,
            source_lengths=audio_lengths,
            source_tensor_mask=encoder_outputs_mask,  # not all encoder outputs are valid, this is used to filter them
        )
        if attention_mask is not None and encoder_outputs_mask is not None:
            # Filter by the same mask as the embeddings above: with several audios in
            # one sample, their valid frames are not one contiguous prefix of
            # encoder_outputs_mask, and unfiltered indexing would read the first
            # audio's padding (zeros) for the second, masking it out of attention.
            attention_mask = self._inject_tensor(
                source_tensor=encoder_outputs_mask,
                target_tensor=attention_mask,
                inject_token_id=self.config.audio_token_id,
                input_ids=input_ids,
                source_lengths=audio_lengths,
                source_tensor_mask=encoder_outputs_mask,
            )
        if labels is not None:
            labels = self._inject_tensor(
                source_tensor=torch.full(
                    encoder_outputs_mask.shape,
                    -100,
                    device=labels.device,
                    dtype=labels.dtype,
                ),
                target_tensor=labels,
                inject_token_id=self.config.audio_token_id,
                input_ids=input_ids,
                source_lengths=audio_lengths,
                pad_item=-100,
            )  # type: ignore
        return decoder_input_embs, attention_mask, labels

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        input_features: torch.FloatTensor | None = None,
        features_attention_mask: torch.FloatTensor | None = None,
        audio_lengths: torch.LongTensor | None = None,
        past_key_values: tuple[tuple[torch.FloatTensor]] | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs,
    ) -> tuple[torch.FloatTensor] | CausalLMOutputWithPast:
        if input_ids is None and inputs_embeds is None:
            raise ValueError("Either `input_ids` or `inputs_embeds` must be provided.")
        if input_ids.dtype != torch.long:
            raise TypeError(f"input_ids must be torch.long, got {input_ids.dtype}")

        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        kwargs_encoder = {
            argument: value
            for argument, value in kwargs.items()
            if argument.startswith("encoder_")
        }
        kwargs_decoder = {
            argument[len("decoder_") :]: value
            for argument, value in kwargs.items()
            if argument.startswith("decoder_")
        }

        # HF Trainer passes `num_items_in_batch` (not prefixed); forward it to the decoder if present.
        if "num_items_in_batch" in kwargs:
            kwargs_decoder["num_items_in_batch"] = kwargs["num_items_in_batch"]

        # 1. Extract text embeddings
        decoder_input_embs = self._get_text_embeddings(
            input_ids=input_ids,
        )  # (batch_size, seq_len, hidden_size)

        # 2. If the user provided audio features, extract audio embeddings
        # In this step chunking and adapter projection happens. Moreover, we return the new
        # features mask and audio lenghts since some adapters modify the sequence length.
        # `aux_loss` is the MoE adapter's load-balancing loss (None for every other
        # adapter, and when there's no audio in the batch at all).
        aux_loss = None
        if input_features is not None:
            encoder_hidden_states, encoder_outputs_mask, audio_lengths, aux_loss = (
                self._get_audio_embeddings(
                    input_features=input_features,
                    features_attention_mask=features_attention_mask,
                    # The audio stack returns `encoder_outputs[0]` (the final
                    # layer's output) as a plain Tensor, so the per-layer
                    # attention probabilities and hidden states these flags
                    # collect are discarded immediately and nothing downstream
                    # can reach them.  Requesting them anyway pins all
                    # `num_hidden_layers` attention matrices alive at once
                    # instead of one at a time -- and they are quadratic in
                    # sequence length, so on long audio that dominates encoder
                    # memory and caps the usable batch size.  `generate()`
                    # already passes False here; this keeps the paths aligned.
                    output_attentions=False,
                    output_hidden_states=False,
                    return_dict=return_dict,
                    **kwargs_encoder,
                )
            )

            decoder_input_embs, attention_mask, labels = self._merge_embeddings(
                decoder_input_embs=decoder_input_embs,
                encoder_hidden_states=encoder_hidden_states,
                encoder_outputs_mask=encoder_outputs_mask,
                audio_lengths=audio_lengths,
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )

        # TODO: Below this point (logits to keep and loss computation) only works
        # for causal language modeling with a single text response.
        # For training, we keep only the last `logits_to_keep` logits for computing loss on text tokens.
        # For generation, we typically only need the last token's logits.
        # if logits_to_keep == 0:
        #     logits_to_keep = labels.shape[1] if labels is not None else input_ids.shape[1]

        # This forward() is only ever used to compute a loss (training or eval-loss);
        # real generation goes through generate() -> text_decoder.generate() directly
        # and never reaches here. A KV cache built here would be discarded on return --
        # and is actively unsafe under activation checkpointing: DynamicCache.update()
        # concatenates onto `self.keys`/`self.values` in place, so a checkpoint's
        # recompute pass (same cache object, same layer_idx) doubles the cached
        # sequence length instead of no-op'ing, corrupting the recomputed activations
        # (confirmed under FSDP2 with Qwen 3.5-2B). Ignore the caller's value.
        use_cache = False

        # We do not pass labels to the LLM and compute the loss ourselves
        outputs: CausalLMOutputWithPast = self.text_decoder(
            inputs_embeds=decoder_input_embs,
            attention_mask=attention_mask,
            input_features=input_features, # TODO: remove, it's a leftover?
            features_attention_mask=features_attention_mask, # TODO: remove, it's a leftover?
            audio_lengths=audio_lengths, # TODO: remove, it's a leftover?
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            logits_to_keep=logits_to_keep,
            **kwargs,
        )

        # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
        slice_indices = (
            slice(-logits_to_keep, None)
            if isinstance(logits_to_keep, int)
            else logits_to_keep
        )
        logits = outputs.logits[:, slice_indices, :]

        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.vocab_size,
                ignore_index=-100,
                **kwargs,
            )
            if aux_loss is not None:
                loss = loss + self._aux_loss_term(aux_loss)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def generate(
        self,
        input_ids: torch.Tensor,
        input_features: torch.FloatTensor | None = None,
        features_attention_mask: torch.FloatTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ):
        # 1. Extract text embeddings
        if inputs_embeds is None:
            inputs_embeds = self._get_text_embeddings(input_ids)

        # 2. If there's audio, compute and merge audio embeddings
        if input_features is not None:
            if attention_mask is None:
                raise ValueError(
                    "`attention_mask` must be provided to `generate()` when "
                    "`input_features` (audio) is supplied. The merged embeddings "
                    "produced by `_inject_tensor` are left-padded, and without "
                    "an attention mask the text decoder cannot distinguish pad "
                    "positions from real tokens."
                )
            kwargs_encoder = {
                k: v
                for k, v in kwargs.items()
                if k.startswith("encoder_")
            }
            encoder_hidden_states, encoder_outputs_mask, audio_lengths, _ = (
                self._get_audio_embeddings(
                    input_features=input_features,
                    features_attention_mask=features_attention_mask,
                    output_attentions=False,
                    output_hidden_states=False,
                    return_dict=True,
                    **kwargs_encoder,
                )
            )

            inputs_embeds, attention_mask, _ = self._merge_embeddings(
                decoder_input_embs=inputs_embeds,
                encoder_hidden_states=encoder_hidden_states,
                encoder_outputs_mask=encoder_outputs_mask,
                audio_lengths=audio_lengths,
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=None,
            )

        # 3. Delegate to the text decoder's generate, forwarding all
        #    generation parameters (temperature, top_p, max_new_tokens, etc.)
        generate_kwargs = {
            k: v for k, v in kwargs.items() if not k.startswith("encoder_")
        }
        return self.text_decoder.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            **generate_kwargs,
        )


class MELTForSequenceClassification(MELTPreTrainedModel):
    r"""
    MELT model for sequence classification, consisting of an audio encoder, audio adapter, and text decoder.

    The model takes audio features as input, processes them through an encoder, projects them to the
    text decoder's embedding space via an adapter, and predicts sequence labels.
    """

    # Same loading behavior as MELTForCausalLM for shared stacks.
    _keys_to_ignore_on_load_missing = ["audio_stack.encoder.*", "text_decoder.*"]

    def __init__(self, config: MELTConfig, load_backbones: bool = False):
        """See MELTForCausalLM.__init__ for the meaning of ``load_backbones``."""
        super().__init__(config)

        self._propagate_attn_implementation(config)

        # Initialize the text decoder (sequence classification model)
        self.text_decoder = self._create_text_stack(config, load_backbones)

        # Initialize the audio stack (encoder model + adapter)
        self.audio_stack = self._create_audio_stack(config, load_backbones)

        # Sync attention implementation between config and models
        self.config.audio_encoder_config._attn_implementation = (
            self.audio_stack.encoder.model.config._attn_implementation
        )
        self.config.text_decoder_config._attn_implementation = (
            self.text_decoder.config._attn_implementation
        )
        self.audio_stack.encoder.model.config = self.config.audio_encoder_config
        self.text_decoder.config = self.config.text_decoder_config

        # Initialize weights and apply final processing. post_init() merges
        # each child's own tied-weights keys automatically -- see
        # MELTForCausalLM.__init__.
        self.post_init()

    @staticmethod
    def _create_text_stack(config: MELTConfig, load_backbones: bool):
        """Instantiate the text decoder (sequence classification model)."""
        if load_backbones and config.text_decoder is not None:
            return AutoModelForSequenceClassification.from_pretrained(
                config.text_decoder, config=config.text_decoder_config
            )
        return AutoModelForSequenceClassification.from_config(config.text_decoder_config)

    @staticmethod
    def _create_audio_stack(config: MELTConfig, load_backbones: bool) -> MELTAudioStack:
        """Instantiate the audio stack (encoder + adapter)."""
        load_pretrained = bool(load_backbones and config.audio_encoder is not None)
        return MELTAudioStack(config, load_pretrained=load_pretrained)

    def _init_weights(self, module: nn.Module):
        """Initialise weights, skipping pre-trained sub-models."""
        if hasattr(self, "text_decoder") and module in self.text_decoder.modules():
            return
        if (
            hasattr(self, "audio_stack")
            and hasattr(self.audio_stack, "encoder")
            and hasattr(self.audio_stack.encoder, "model")
            and module in self.audio_stack.encoder.model.modules()
        ):
            return

        super()._init_weights(module)

    def get_input_embeddings(self):
        return self.text_decoder.get_input_embeddings()

    def get_output_embeddings(self):
        return self.text_decoder.get_output_embeddings()

    def set_input_embeddings(self, value):
        self.text_decoder.set_input_embeddings(value)

    def set_output_embeddings(self, new_embeddings):
        return self.text_decoder.set_output_embeddings(new_embeddings)

    def _inject_tensor(
        self,
        source_tensor: torch.Tensor,
        target_tensor: torch.Tensor,
        inject_token_id: int,
        input_ids: torch.Tensor,
        source_lengths: torch.Tensor,
        source_tensor_mask: torch.Tensor | None = None,
        pad_item: torch.Tensor | float = 0.0,
    ) -> torch.Tensor:
        """Inject source_tensor embeddings or masks into target_tensor."""
        ndim = target_tensor.ndim
        batch_size = target_tensor.shape[0]

        # The inject token must be present in at least one batch item.  If it
        # isn't, the caller is using the method incorrectly (no audio to inject
        # but _inject_tensor was still called).
        if not input_ids.eq(inject_token_id).any():
            raise ValueError(
                f"Inject token ID {inject_token_id} not found in any input_ids "
                f"(first row[:32]={input_ids[0, :32].tolist()}). "
                f"_inject_tensor must only be called when audio tokens are present in the batch."
            )

        if ndim == 3:
            hidden_size = target_tensor.shape[-1]
            eos_token_id = self.text_decoder.config.eos_token_id
            # Some decoders (chat-formatted ones in particular, see MELTForCausalLM
            # __init__) carry a *list* of valid stop tokens rather than a single id.
            # Only one embedding row is needed as a placeholder here, so take the
            # first -- matching MELTForCausalLM's own eos_id[0] fallback -- instead
            # of feeding the whole list to torch.tensor([eos_token_id]) and getting
            # an extra (num_eos, hidden_size) axis back where a single (D,) row is
            # expected.
            if isinstance(eos_token_id, list):
                eos_token_id = eos_token_id[0]
            pad_item = self.text_decoder.get_input_embeddings()(
                torch.tensor(
                    [eos_token_id], device=target_tensor.device, dtype=torch.long
                )
            ).squeeze(0)
        else:
            pad_item = torch.tensor(
                pad_item, device=target_tensor.device, dtype=target_tensor.dtype
            )

        merged_sequences = []

        for batch_idx in range(batch_size):
            input_id_seq = input_ids[batch_idx]
            item_lengths = source_lengths[batch_idx]
            valid_audio_lens = item_lengths[item_lengths > 0].tolist()

            if ndim == 3 and source_tensor_mask is not None:
                item_source_mask = source_tensor_mask[batch_idx]
                valid_source_tensor = source_tensor[batch_idx][item_source_mask]
            else:
                valid_source_tensor = source_tensor[batch_idx]

            inject_positions = torch.where(input_id_seq == inject_token_id)[0]

            if len(inject_positions) == 0 or len(valid_audio_lens) == 0:
                merged_sequences.append(target_tensor[batch_idx])
                continue

            slices = []
            prev_pos = 0
            source_pos = 0

            for audio_idx, pos in enumerate(inject_positions):
                if audio_idx >= len(valid_audio_lens):
                    break

                pos = pos.item()
                audio_len = int(valid_audio_lens[audio_idx])

                if pos > prev_pos:
                    slices.append(target_tensor[batch_idx, prev_pos:pos])

                audio_slice = valid_source_tensor[source_pos : source_pos + audio_len]
                slices.append(audio_slice)

                prev_pos = pos + 1
                source_pos += audio_len

            if prev_pos < target_tensor.shape[1]:
                slices.append(target_tensor[batch_idx, prev_pos:])

            if slices:
                merged_seq = torch.cat(slices, dim=0)
            else:
                merged_seq = target_tensor[batch_idx]

            merged_sequences.append(merged_seq)

        max_seq_len = max(seq.shape[0] for seq in merged_sequences)

        padded_sequences = []
        for seq in merged_sequences:
            seq_len = seq.shape[0]
            if seq_len < max_seq_len:
                pad_len = max_seq_len - seq_len
                if ndim == 3:
                    padding = pad_item.unsqueeze(0).expand(pad_len, hidden_size)
                else:
                    padding = pad_item.expand(pad_len)
                padded_seq = torch.cat([padding, seq], dim=0)
            else:
                padded_seq = seq
            padded_sequences.append(padded_seq)

        return torch.stack(padded_sequences, dim=0)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        # Pop MELT-specific sub-model kwargs before they reach transformers'
        # from_pretrained machinery (which would not know what to do with them).
        text_decoder_kwargs = kwargs.pop("text_decoder_kwargs", None) or {}
        audio_encoder_kwargs = kwargs.pop("audio_encoder_kwargs", None) or {}

        if text_decoder_kwargs or audio_encoder_kwargs:
            # Load (or reuse) the config and patch it in-place so that
            # _create_text_stack / _create_audio_stack pick the values up
            # naturally (e.g. AutoModelForSequenceClassification.from_pretrained
            # will receive num_labels through config.text_decoder_config).
            config = kwargs.pop("config", None)
            if config is None:
                config = MELTConfig.from_pretrained(pretrained_model_name_or_path)
            for k, v in text_decoder_kwargs.items():
                setattr(config.text_decoder_config, k, v)
            for k, v in audio_encoder_kwargs.items():
                setattr(config.audio_encoder_config, k, v)
            kwargs["config"] = config

        return super().from_pretrained(
            pretrained_model_name_or_path, *model_args, **kwargs
        )

    def _get_text_embeddings(self, input_ids):
        embedding = self.text_decoder.get_input_embeddings()
        return embedding(input_ids)

    def _get_audio_embeddings(
        self,
        input_features,
        features_attention_mask,
        output_attentions,
        output_hidden_states,
        return_dict,
        **kwargs_encoder,
    ):
        encoder_hidden_states, aux_loss = self.audio_stack(
            input_features,
            features_attention_mask=features_attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            **kwargs_encoder,
        )

        if features_attention_mask is not None:
            output_shape, encoder_outputs_mask = (
                self.audio_stack._get_output_features_shape(
                    input_features, features_attention_mask
                )
            )
        else:
            output_shape = encoder_hidden_states.shape
            encoder_outputs_mask = torch.ones(
                encoder_hidden_states.shape[:2],
                dtype=torch.long,
                device=encoder_hidden_states.device,
            )

        audio_lengths = encoder_outputs_mask.sum(dim=1).unsqueeze(-1)

        return encoder_hidden_states, encoder_outputs_mask, audio_lengths, aux_loss

    def _merge_embeddings(
        self,
        decoder_input_embs,
        encoder_hidden_states,
        encoder_outputs_mask,
        audio_lengths,
        input_ids,
        attention_mask,
        labels,
    ):
        """Replace placeholder audio tokens with actual audio embeddings."""
        decoder_input_embs = self._inject_tensor(
            source_tensor=encoder_hidden_states,
            target_tensor=decoder_input_embs,
            inject_token_id=self.config.audio_token_id,
            input_ids=input_ids,
            source_lengths=audio_lengths,
            source_tensor_mask=encoder_outputs_mask,
        )
        if attention_mask is not None and encoder_outputs_mask is not None:
            attention_mask = self._inject_tensor(
                source_tensor=encoder_outputs_mask,
                target_tensor=attention_mask,
                inject_token_id=self.config.audio_token_id,
                input_ids=input_ids,
                source_lengths=audio_lengths,
            )
        # We don't touch labels as they are of shape [batch_size, num_labels]
        return decoder_input_embs, attention_mask, labels

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        input_features: torch.FloatTensor | None = None,
        features_attention_mask: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        **kwargs,
    ):
        if input_ids is None:
            raise ValueError("input_ids must be provided")
        if input_ids.dtype != torch.long:
            raise TypeError(f"input_ids must be torch.long, got {input_ids.dtype}")

        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        kwargs_encoder = {
            argument: value
            for argument, value in kwargs.items()
            if argument.startswith("encoder_")
        }

        decoder_input_embs = self._get_text_embeddings(input_ids)

        # `aux_loss` is the MoE adapter's load-balancing loss (None for every other
        # adapter, and when there's no audio in the batch at all).
        aux_loss = None
        if input_features is not None:
            encoder_hidden_states, encoder_outputs_mask, audio_lengths, aux_loss = (
                self._get_audio_embeddings(
                    input_features=input_features,
                    features_attention_mask=features_attention_mask,
                    # The audio stack returns `encoder_outputs[0]` (the final
                    # layer's output) as a plain Tensor, so the per-layer
                    # attention probabilities and hidden states these flags
                    # collect are discarded immediately and nothing downstream
                    # can reach them.  Requesting them anyway pins all
                    # `num_hidden_layers` attention matrices alive at once
                    # instead of one at a time -- and they are quadratic in
                    # sequence length, so on long audio that dominates encoder
                    # memory and caps the usable batch size.  `generate()`
                    # already passes False here; this keeps the paths aligned.
                    output_attentions=False,
                    output_hidden_states=False,
                    return_dict=return_dict,
                    **kwargs_encoder,
                )
            )

            decoder_input_embs, attention_mask, labels = self._merge_embeddings(
                decoder_input_embs=decoder_input_embs,
                encoder_hidden_states=encoder_hidden_states,
                encoder_outputs_mask=encoder_outputs_mask,
                audio_lengths=audio_lengths,
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )

        # Same reasoning as MELTForCausalLM.forward(): this is only ever used to score
        # a full sequence in one pass, never to generate incrementally, so a KV cache
        # is both wasted and unsafe under activation checkpointing (see the comment
        # there). Force it off explicitly rather than leaving it to default to
        # self.config.use_cache.
        output = self.text_decoder(
            inputs_embeds=decoder_input_embs,
            attention_mask=attention_mask,
            labels=labels,
            use_cache=False,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        if output.loss is not None and aux_loss is not None:
            output.loss = output.loss + self._aux_loss_term(aux_loss)

        # It loss is above 500, print labels and logits for debugging
        if output.loss is not None and output.loss.item() > 500:
            logger.warning(
                f"Loss is very high ({output.loss.item()}), printing logits and labels for debugging."
            )
            logger.warning(f"Logits: {output.logits}")
            logger.warning(f"Labels: {labels}")

        return output


__all__ = [
    "MELTPreTrainedModel",
    "MELTForCausalLM",
    "MELTForSequenceClassification",
    "MELTAudioEncoder",
    "MELTAudioStack",
    "MELTAudioAdapter",
    "MELTMLPAdapter",
    "MELTQFormerAdapter",
    "MELTConformerAdapter",
    "MELTMoEAdapter",
]
