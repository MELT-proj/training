"""Tests for MELTForCausalLM and adapter components."""

import math
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from melt.modeling import (
    MELTAudioAdapter,
    MELTAudioStack,
    MELTConfig,
    MELTConformerAdapter,
    MELTForCausalLM,
    MELTForSequenceClassification,
    MELTMLPAdapter,
)


# ---------------------------------------------------------------------------
# Shared model identifiers (small models for fast CI).
# ---------------------------------------------------------------------------
AUDIO_ENCODER = "facebook/wav2vec2-base"
TEXT_DECODER = "gpt2"


def _make_melt_config(**kwargs):
    """Helper to create a MELTConfig with sensible small-model defaults."""
    defaults = dict(
        audio_encoder=AUDIO_ENCODER,
        text_decoder=TEXT_DECODER,
        adapter_config={"_type": "mlp"},
    )
    defaults.update(kwargs)
    config = MELTConfig(**defaults)
    config.audio_bos_token_id = 100
    # wav2vec2-base eats a raw waveform, so max_audio_seq_len is a SAMPLE count and
    # MELTAudioEncoder rejects a frame-sized one. 1 s of audio keeps these tiny.
    config.audio_encoder_config.max_audio_seq_len = 16_000
    return config


# ============================================================================
# Freeze helpers
# ============================================================================


@pytest.mark.hub
def test_freeze_audio_stack():
    """Ensure component-level freeze methods work correctly."""
    config = _make_melt_config()
    # Trim layers so the model is tiny
    config.audio_encoder_config.num_hidden_layers = 1
    config.text_decoder_config.n_layer = 1

    model = MELTForCausalLM(config, load_backbones=True)

    # Freeze the entire audio stack (encoder + adapter)
    ret = model.audio_stack.freeze()
    assert ret is model.audio_stack
    assert all(not p.requires_grad for p in model.audio_stack.parameters())

    # Text decoder should still be trainable
    assert any(p.requires_grad for p in model.text_decoder.parameters())


# ============================================================================
# MELTAudioEncoder.train(): stays in eval mode while frozen, opt-in
#
# HF's Trainer calls .train() on the WHOLE model, which recurses down through
# MELTAudioStack into MELTAudioEncoder via nn.Module's own default .train() -- so these
# tests call .train() on the STACK (and, once, on the full model), not on the encoder
# directly, to exercise that same recursive path rather than assume it works.
# ============================================================================


class TestEvalWhenFrozen:
    def _stack(self, eval_when_frozen=False):
        config = _local_melt_config(eval_when_frozen=eval_when_frozen)
        return MELTAudioStack(config, load_pretrained=False)

    def test_default_false_keeps_the_historical_behaviour(self):
        """A frozen encoder still enters train mode -- the bug this axis exists to fix."""
        stack = self._stack(eval_when_frozen=False)
        stack.encoder.freeze()

        stack.train()

        assert stack.encoder.training is True

    def test_true_keeps_a_fully_frozen_encoder_in_eval(self):
        stack = self._stack(eval_when_frozen=True)
        stack.encoder.freeze()

        stack.train()

        assert stack.encoder.training is False
        # nn.Module.train() is recursive; every submodule of the encoder followed too.
        assert all(not m.training for m in stack.encoder.modules())

    def test_true_does_nothing_to_a_trainable_encoder(self):
        """The gate is freeze state, not the flag alone -- a trainable encoder must train."""
        stack = self._stack(eval_when_frozen=True)
        assert any(p.requires_grad for p in stack.encoder.parameters())  # never frozen

        stack.train()

        assert stack.encoder.training is True

    def test_true_with_a_partially_frozen_encoder_still_trains(self):
        """A NO gate, not a mixed one (docstring): MELT never constructs this state today,
        but the check must not accidentally trigger on it if something ever does."""
        stack = self._stack(eval_when_frozen=True)
        next(stack.encoder.parameters()).requires_grad = False  # one parameter, not all

        stack.train()

        assert stack.encoder.training is True

    def test_explicit_eval_is_unaffected_either_way(self):
        for eval_when_frozen in (False, True):
            for frozen in (False, True):
                stack = self._stack(eval_when_frozen=eval_when_frozen)
                if frozen:
                    stack.encoder.freeze()

                stack.eval()

                assert stack.encoder.training is False

    def test_the_flag_survives_recursion_from_the_full_model_too(self):
        """The real call site is MELTForCausalLM.train(), not MELTAudioStack.train()."""
        config = _local_melt_config(eval_when_frozen=True)
        model = MELTForCausalLM(config, load_backbones=False)
        model.audio_stack.encoder.freeze()

        model.train()

        assert model.audio_stack.encoder.training is False
        # Not a global eval() call -- the rest of the model is unaffected.
        assert model.text_decoder.training is True


# ============================================================================
# Adapter output-shape tests
# ============================================================================


class TestAdapterOutputFeaturesShape:
    """Tests for the _get_output_features_shape method on all adapter types."""

    @pytest.fixture
    def mlp_config(self):
        """Create a config for MLP adapter testing."""
        config = MagicMock(spec=MELTConfig)
        config.adapter_config = MagicMock()
        config.adapter_config._type = "mlp"
        # Explicit, not left to the MagicMock's auto-vivified default: an
        # unset attribute on a plain MagicMock() is truthy and not an int, so
        # `self.stack_factor <= 1` etc. would silently take an unintended
        # branch rather than raising.
        config.adapter_config.stack_factor = 1
        config.audio_encoder_config = MagicMock()
        config.audio_encoder_config.hidden_size = 768
        config.audio_encoder_config.output_hidden_size = 768
        config.text_decoder_config = MagicMock()
        config.text_decoder_config.hidden_size = 1024
        return config

    def _stacked_mlp_config(self, mlp_config, stack_factor):
        mlp_config.adapter_config.stack_factor = stack_factor
        return mlp_config

    @pytest.fixture
    def qformer_config(self):
        """Create a config for Q-Former adapter testing."""
        config = MagicMock(spec=MELTConfig)
        config.adapter_config = MagicMock()
        config.adapter_config._type = "qformer"
        config.adapter_config.hidden_size = 768
        config.text_decoder_config = MagicMock()
        config.text_decoder_config.hidden_size = 1024
        config.downsample_rate = 5
        config.window_size = 15
        return config

    @pytest.fixture
    def conformer_config(self):
        """Create a config for Conformer adapter testing."""
        config = MagicMock(spec=MELTConfig)
        config.adapter_config = MagicMock()
        config.adapter_config._type = "conformer"
        config.adapter_config.num_adapter_layers = 2
        config.adapter_config.adapter_kernel_size = 3
        config.adapter_config.adapter_stride = 2
        config.adapter_config.layerdrop = 0.0
        config.audio_encoder_config = MagicMock()
        config.audio_encoder_config.hidden_size = 1024
        config.audio_encoder_config.output_hidden_size = 1024
        config.audio_encoder_config.num_adapter_layers = 2
        config.audio_encoder_config.adapter_kernel_size = 3
        config.audio_encoder_config.adapter_stride = 2
        config.audio_encoder_config.layerdrop = 0.0
        config.audio_encoder_config.layer_norm_eps = 1e-5
        config.text_decoder_config = MagicMock()
        config.text_decoder_config.hidden_size = 1024
        return config

    def test_mlp_adapter_preserves_sequence_length(self, mlp_config):
        """MLP adapter should preserve sequence length."""
        adapter = MELTMLPAdapter(mlp_config)

        batch_size = 2
        seq_len = 50
        input_hidden_size = 768

        input_features = torch.randn(batch_size, seq_len, input_hidden_size)
        attention_mask = torch.ones(batch_size, seq_len)

        output_shape, output_mask = adapter._get_output_features_shape(input_features.shape, attention_mask)

        assert output_shape == (batch_size, seq_len, 1024)
        assert torch.equal(output_mask, attention_mask)

    def test_mlp_adapter_without_attention_mask(self, mlp_config):
        """MLP adapter should handle None attention mask."""
        adapter = MELTMLPAdapter(mlp_config)

        batch_size = 2
        seq_len = 50
        input_hidden_size = 768

        input_features = torch.randn(batch_size, seq_len, input_hidden_size)

        output_shape, output_mask = adapter._get_output_features_shape(input_features.shape, None)

        assert output_shape == (batch_size, seq_len, 1024)
        assert output_mask is None

    def test_mlp_adapter_output_matches_shape_prediction(self, mlp_config):
        """Verify that actual forward output matches predicted shape."""
        adapter = MELTMLPAdapter(mlp_config)

        batch_size = 2
        seq_len = 50
        input_hidden_size = 768

        input_features = torch.randn(batch_size, seq_len, input_hidden_size)
        attention_mask = torch.ones(batch_size, seq_len)

        predicted_shape, _ = adapter._get_output_features_shape(input_features.shape, attention_mask)
        actual_output = adapter(input_features)

        assert actual_output.shape == predicted_shape

    # -- stack_factor -----------------------------------------------------
    # Concatenates k consecutive encoder frames along the feature axis before
    # fc1, lowering the adapter's own output frame rate by k
    # (`plan/01-interface-recipe.md` §4).

    def test_stack_factor_widens_fc1_input(self, mlp_config):
        """fc1 takes k x encoder hidden size, not just the encoder hidden size."""
        adapter = MELTMLPAdapter(self._stacked_mlp_config(mlp_config, stack_factor=4))
        assert adapter.fc1.in_features == 768 * 4

    def test_stack_factor_one_matches_pre_stacking_behavior(self, mlp_config):
        """stack_factor=1 (the default) is exactly the old, unstacked adapter."""
        adapter = MELTMLPAdapter(self._stacked_mlp_config(mlp_config, stack_factor=1))
        assert adapter.fc1.in_features == 768

    def test_stack_factor_downsamples_exact_multiple(self, mlp_config):
        """seq_len an exact multiple of k: output length is exactly seq_len / k."""
        adapter = MELTMLPAdapter(self._stacked_mlp_config(mlp_config, stack_factor=4))

        batch_size, seq_len = 2, 48
        input_features = torch.randn(batch_size, seq_len, 768)
        attention_mask = torch.ones(batch_size, seq_len)

        output_shape, output_mask = adapter._get_output_features_shape(
            input_features.shape, attention_mask
        )

        assert output_shape == (batch_size, 12, 1024)
        assert output_mask.shape == (batch_size, 12)
        assert output_mask.bool().all()

        actual_output = adapter(input_features)
        assert actual_output.shape == output_shape

    def test_stack_factor_pads_a_non_multiple_seq_len(self, mlp_config):
        """seq_len 50 with k=4 pads to 52 frames, i.e. ceil(50/4) = 13 output frames."""
        adapter = MELTMLPAdapter(self._stacked_mlp_config(mlp_config, stack_factor=4))

        batch_size, seq_len = 2, 50
        input_features = torch.randn(batch_size, seq_len, 768)

        output_shape, _ = adapter._get_output_features_shape(input_features.shape, None)
        assert output_shape == (batch_size, 13, 1024)

        actual_output = adapter(input_features)
        assert actual_output.shape == output_shape

    def test_stack_factor_subsamples_the_attention_mask(self, mlp_config):
        """Per-example valid length is subsampled by k, as a prefix mask."""
        adapter = MELTMLPAdapter(self._stacked_mlp_config(mlp_config, stack_factor=4))

        batch_size, seq_len = 2, 48
        input_features = torch.randn(batch_size, seq_len, 768)
        attention_mask = torch.zeros(batch_size, seq_len, dtype=torch.long)
        attention_mask[0, :48] = 1  # full 48 frames -> ceil(48/4) = 12
        attention_mask[1, :10] = 1  # 10 frames -> ceil(10/4) = 3

        output_shape, output_mask = adapter._get_output_features_shape(
            input_features.shape, attention_mask
        )

        assert output_shape == (batch_size, 12, 1024)
        assert output_mask.sum(-1).tolist() == [12, 3]
        # A prefix, not scattered.
        assert output_mask[1, :3].all() and not output_mask[1, 3:].any()

    def test_stack_factor_without_attention_mask(self, mlp_config):
        adapter = MELTMLPAdapter(self._stacked_mlp_config(mlp_config, stack_factor=4))
        input_features = torch.randn(2, 48, 768)

        output_shape, output_mask = adapter._get_output_features_shape(input_features.shape, None)

        assert output_shape == (2, 12, 1024)
        assert output_mask is None

    @staticmethod
    def _real_qformer_adapter(window_size=15, downsample_rate=5, encoder_width=64, qk_norm=False):
        """A Q-Former adapter built from real configs, no hub access."""
        from transformers import GPT2Config, Wav2Vec2Config

        from melt.modeling import MELTAdapterConfig, MELTQFormerAdapter

        config = SimpleNamespace(
            adapter_config=MELTAdapterConfig(
                _type="qformer",
                hidden_size=32,
                num_hidden_layers=2,
                intermediate_size=64,
                window_size=window_size,
                downsample_rate=downsample_rate,
                qk_norm=qk_norm,
            ),
            audio_encoder_config=Wav2Vec2Config(hidden_size=encoder_width),
            text_decoder_config=GPT2Config(n_embd=48),
        )
        return MELTQFormerAdapter(config).eval()

    def test_qformer_adapter_instantiates_and_downsamples(self):
        """Regression: the adapter used to fail at construction (no AutoModel maps
        MELTAdapterConfig), and its forward broadcast one query over B*nblocks."""
        adapter = self._real_qformer_adapter()
        features = torch.randn(2, 45, 64)

        out = adapter(features)
        shape, mask = adapter._get_output_features_shape(features.shape)

        # 45 frames / window 15 = 3 windows x 3 queries
        assert out.shape == (2, 9, 48) == shape
        assert mask.shape == (2, 9) and bool(mask.all())

    def test_qformer_adapter_pads_a_partial_window(self):
        adapter = self._real_qformer_adapter()
        out = adapter(torch.randn(2, 40, 64))
        assert out.shape == (2, 9, 48)

    def test_qformer_output_mask_follows_valid_windows(self):
        adapter = self._real_qformer_adapter()
        input_mask = torch.zeros(2, 45, dtype=torch.long)
        input_mask[0, :45] = 1
        input_mask[1, :16] = 1  # 16 frames touch two windows

        _, mask = adapter._get_output_features_shape((2, 45, 64), input_mask)

        assert mask.sum(dim=-1).tolist() == [9, 6]
        assert mask[1].tolist() == [1, 1, 1, 1, 1, 1, 0, 0, 0]

    def test_qformer_forward_is_finite_with_a_fully_padded_window(self):
        adapter = self._real_qformer_adapter().train()
        features = torch.randn(2, 45, 64, requires_grad=True)
        input_mask = torch.ones(2, 45, dtype=torch.long)
        input_mask[1, 10:] = 0  # windows 1 and 2 hold no real frame

        out = adapter(features, attention_mask=input_mask)
        out.sum().backward()

        assert torch.isfinite(out).all()
        assert torch.isfinite(features.grad).all()

    def test_qformer_padding_does_not_change_live_outputs(self):
        adapter = self._real_qformer_adapter()
        torch.manual_seed(0)
        short = torch.randn(1, 10, 64)
        padded = torch.cat([short, torch.randn(1, 20, 64)], dim=1)
        mask = torch.zeros(1, 30, dtype=torch.long)
        mask[0, :10] = 1

        alone = adapter(short)
        batched = adapter(padded, attention_mask=mask)

        # Window 0 holds frames 0-14: 10 real, 5 padding. Masked padding must not
        # leak into the first window's outputs.
        alone_masked = adapter(
            torch.nn.functional.pad(short, (0, 0, 0, 5)),
            attention_mask=torch.tensor([[1] * 10 + [0] * 5]),
        )
        assert torch.allclose(batched[:, :3], alone_masked, atol=1e-5)
        assert alone.shape == (1, 3, 48)

    def test_qformer_is_the_plain_adapter_unless_qk_norm_is_asked_for(self):
        """QK-norm changes the function the adapter computes, so a config that does not say
        so, as every checkpoint trained before the option, must build the historical adapter."""
        from transformers.models.blip_2.modeling_blip_2 import Blip2QFormerMultiHeadAttention

        adapter = self._real_qformer_adapter()
        attentions = [m for m in adapter.qformer.modules() if isinstance(m, Blip2QFormerMultiHeadAttention)]

        assert len(attentions) == 4
        for attn in attentions:
            assert type(attn.query) is torch.nn.Linear
            assert type(attn.key) is torch.nn.Linear
        assert not any("norm_weight" in name for name in adapter.state_dict())

    def test_qformer_queries_and_keys_are_normalised_per_head_in_every_attention(self):
        """Self- and cross-attention alike; the values stay plain projections."""
        from melt.modeling.modeling_melt import _HeadNormLinear
        from transformers.models.blip_2.modeling_blip_2 import Blip2QFormerMultiHeadAttention

        adapter = self._real_qformer_adapter(qk_norm=True)
        attentions = [m for m in adapter.qformer.modules() if isinstance(m, Blip2QFormerMultiHeadAttention)]

        assert len(attentions) == 4  # 2 layers, each with self- and cross-attention
        for attn in attentions:
            assert isinstance(attn.query, _HeadNormLinear)
            assert isinstance(attn.key, _HeadNormLinear)
            assert attn.query.head_size == attn.key.head_size == attn.attention_head_size
            assert type(attn.value) is torch.nn.Linear

    def test_qformer_attention_logits_do_not_follow_the_query_and_key_weights(self):
        """Unbounded logits made the gradient norm grow without bound once the learning rate
        peaked (board 2026-10-09): q and k must be normalised per head, whatever the scale of
        the projection weights or of the encoder features the keys read."""
        from transformers.models.blip_2.modeling_blip_2 import Blip2QFormerMultiHeadAttention

        adapter = self._real_qformer_adapter(qk_norm=True)
        cross = next(
            m
            for m in adapter.qformer.modules()
            if isinstance(m, Blip2QFormerMultiHeadAttention) and m.key.in_features == 64
        )
        queries = torch.randn(2, 3, 32)
        frames = torch.randn(2, 15, 64)

        def q_and_k_rms(frame_scale=1.0):
            with torch.no_grad():
                return [
                    cross.query(queries).pow(2).mean().sqrt().item(),
                    cross.key(frames * frame_scale).pow(2).mean().sqrt().item(),
                ]

        before = q_and_k_rms()
        with torch.no_grad():
            cross.query.weight.mul_(100)
            cross.key.weight.mul_(100)
        after = q_and_k_rms(frame_scale=100.0)  # and 100x larger encoder features

        for b, a in zip(before, after):
            assert a == pytest.approx(b, rel=0.1)

    def test_conformer_adapter_downsampling_single_layer(self):
        """Test Conformer adapter downsampling with a single layer."""
        config = MagicMock(spec=MELTConfig)
        config.adapter_config = MagicMock()
        config.adapter_config._type = "conformer"
        config.adapter_config.num_adapter_layers = 1
        config.adapter_config.adapter_kernel_size = 3
        config.adapter_config.adapter_stride = 2
        config.adapter_config.layerdrop = 0.0
        config.audio_encoder_config = MagicMock()
        config.audio_encoder_config.hidden_size = 1024
        config.audio_encoder_config.output_hidden_size = 1024
        config.audio_encoder_config.num_adapter_layers = 1
        config.audio_encoder_config.adapter_kernel_size = 3
        config.audio_encoder_config.adapter_stride = 2
        config.audio_encoder_config.layerdrop = 0.0
        config.audio_encoder_config.layer_norm_eps = 1e-5
        config.text_decoder_config = MagicMock()
        config.text_decoder_config.hidden_size = 1024

        with patch("melt.modeling.modeling_melt.Wav2Vec2BertAdapterLayer", new=lambda cfg: torch.nn.Identity()):
            adapter = MELTConformerAdapter(config)

        seq_len = 100
        expected_output_len = adapter._compute_output_seq_len(seq_len)

        pad = 3 // 2
        manual_calc = int((seq_len + 2 * pad - 3) / 2 + 1)
        assert expected_output_len == manual_calc

    def test_conformer_adapter_downsampling_multiple_layers(self):
        """Test Conformer adapter downsampling with multiple layers."""
        config = MagicMock(spec=MELTConfig)
        config.adapter_config = MagicMock()
        config.adapter_config._type = "conformer"
        config.adapter_config.num_adapter_layers = 2
        config.adapter_config.adapter_kernel_size = 3
        config.adapter_config.adapter_stride = 2
        config.adapter_config.layerdrop = 0.0
        config.audio_encoder_config = MagicMock()
        config.audio_encoder_config.hidden_size = 1024
        config.audio_encoder_config.output_hidden_size = 1024
        config.audio_encoder_config.num_adapter_layers = 2
        config.audio_encoder_config.adapter_kernel_size = 3
        config.audio_encoder_config.adapter_stride = 2
        config.audio_encoder_config.layerdrop = 0.0
        config.audio_encoder_config.layer_norm_eps = 1e-5
        config.text_decoder_config = MagicMock()
        config.text_decoder_config.hidden_size = 1024

        with patch("melt.modeling.modeling_melt.Wav2Vec2BertAdapterLayer", new=lambda cfg: torch.nn.Identity()):
            adapter = MELTConformerAdapter(config)

        seq_len = 100
        expected_output_len = adapter._compute_output_seq_len(seq_len)

        pad = 1
        after_layer1 = int((seq_len + 2 * pad - 3) / 2 + 1)
        after_layer2 = int((after_layer1 + 2 * pad - 3) / 2 + 1)

        assert expected_output_len == after_layer2
        assert expected_output_len == 25

    def test_conformer_get_output_features_shape(self):
        """Test full _get_output_features_shape for Conformer adapter."""
        config = MagicMock(spec=MELTConfig)
        config.adapter_config = MagicMock()
        config.adapter_config._type = "conformer"
        config.adapter_config.num_adapter_layers = 2
        config.adapter_config.adapter_kernel_size = 3
        config.adapter_config.adapter_stride = 2
        config.adapter_config.layerdrop = 0.0
        config.audio_encoder_config = MagicMock()
        config.audio_encoder_config.hidden_size = 1024
        config.audio_encoder_config.output_hidden_size = 1024
        config.audio_encoder_config.num_adapter_layers = 2
        config.audio_encoder_config.adapter_kernel_size = 3
        config.audio_encoder_config.adapter_stride = 2
        config.audio_encoder_config.layerdrop = 0.0
        config.audio_encoder_config.layer_norm_eps = 1e-5
        config.text_decoder_config = MagicMock()
        config.text_decoder_config.hidden_size = 2048

        with patch("melt.modeling.modeling_melt.Wav2Vec2BertAdapterLayer", new=lambda cfg: torch.nn.Identity()):
            adapter = MELTConformerAdapter(config)

        batch_size = 2
        seq_len = 100
        input_features = torch.randn(batch_size, seq_len, 1024)
        attention_mask = torch.ones(batch_size, seq_len)

        output_shape, output_mask = adapter._get_output_features_shape(input_features.shape, attention_mask)

        assert output_shape == (batch_size, 25, 2048)
        assert output_mask.shape == (batch_size, 25)

    def test_conformer_attention_mask_subsampling(self):
        """Test that attention mask is correctly subsampled."""
        config = MagicMock(spec=MELTConfig)
        config.adapter_config = MagicMock()
        config.adapter_config._type = "conformer"
        config.adapter_config.num_adapter_layers = 1
        config.adapter_config.adapter_kernel_size = 3
        config.adapter_config.adapter_stride = 2
        config.adapter_config.layerdrop = 0.0
        config.audio_encoder_config = MagicMock()
        config.audio_encoder_config.hidden_size = 1024
        config.audio_encoder_config.output_hidden_size = 1024
        config.audio_encoder_config.num_adapter_layers = 1
        config.audio_encoder_config.adapter_kernel_size = 3
        config.audio_encoder_config.adapter_stride = 2
        config.audio_encoder_config.layerdrop = 0.0
        config.audio_encoder_config.layer_norm_eps = 1e-5
        config.text_decoder_config = MagicMock()
        config.text_decoder_config.hidden_size = 1024

        with patch("melt.modeling.modeling_melt.Wav2Vec2BertAdapterLayer", new=lambda cfg: torch.nn.Identity()):
            adapter = MELTConformerAdapter(config)

        batch_size = 2
        seq_len = 100
        input_features = torch.randn(batch_size, seq_len, 1024)

        attention_mask = torch.ones(batch_size, seq_len)
        attention_mask[1, 50:] = 0

        output_shape, output_mask = adapter._get_output_features_shape(input_features.shape, attention_mask)

        assert output_shape[1] == 50
        assert output_mask.shape == (batch_size, 50)
        assert output_mask[0].sum() == 50

        expected_valid_batch1 = int((50 + 2 * 1 - 3) / 2 + 1)
        assert output_mask[1].sum() == expected_valid_batch1

    def test_melt_audio_adapter_delegates_correctly(self, mlp_config):
        """Test that MELTAudioAdapter delegates to underlying adapter."""
        adapter = MELTAudioAdapter(mlp_config)

        batch_size = 2
        seq_len = 50
        input_hidden_size = 768

        input_features = torch.randn(batch_size, seq_len, input_hidden_size)
        attention_mask = torch.ones(batch_size, seq_len)

        output_shape, output_mask = adapter._get_output_features_shape(input_features.shape, attention_mask)
        inner_shape, inner_mask = adapter.adapter._get_output_features_shape(input_features.shape, attention_mask)

        assert output_shape == inner_shape
        assert torch.equal(output_mask, inner_mask)


# ============================================================================
# Attention implementation plumbing
# ============================================================================


def _local_melt_config(audio_encoder_config=None, **config_kwargs):
    """A MELTConfig whose sub-configs are built in-process, so no Hub access."""
    from transformers import LlamaConfig, Wav2Vec2BertConfig

    if audio_encoder_config is None:
        audio_encoder_config = Wav2Vec2BertConfig(
            hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
            intermediate_size=64, feature_projection_input_dim=16,
            output_hidden_size=32,
        )
    return MELTConfig(
        audio_encoder_config=audio_encoder_config,
        text_decoder_config=LlamaConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
        ),
        adapter_config={"_type": "mlp"},
        **config_kwargs,
    )


class TestAttnImplementationPropagation:
    """`from_pretrained(attn_implementation=...)` has to reach the backbones.

    It did not: MELTConfig deliberately refuses to broadcast the value, and
    nothing carried it down, so an inference run silently got transformers'
    sdpa default no matter what it asked for. On an H100 that dispatches the
    decode step to the cuDNN backend, whose output is not reproducible across
    identical calls (MELT-proj/training#118).
    """

    def test_the_wrapper_admits_it_supports_flash_attention(self):
        # Both backbones do, and every campaign run trains with it. Note this
        # has to be True explicitly: transformers' own default is False, so
        # deleting the attribute would not enable anything.
        assert MELTForCausalLM._supports_flash_attn is True

    def test_request_reaches_the_decoder_sub_config(self):
        config = _local_melt_config()
        config._attn_implementation = "flash_attention_2"

        MELTForCausalLM._propagate_attn_implementation(config)

        assert config.text_decoder_config._attn_implementation == "flash_attention_2"

    def test_an_encoder_without_the_kernel_keeps_its_default(self):
        """Wav2Vec2BertModel has no flash-attention kernel in transformers 5.16.1.

        Forcing the decoder's choice onto it makes the model unloadable
        ("Wav2Vec2BertModel does not support Flash Attention 2 yet").
        """
        config = _local_melt_config()
        config._attn_implementation = "flash_attention_2"

        MELTForCausalLM._propagate_attn_implementation(config)

        assert config.audio_encoder_config._attn_implementation is None

    def test_an_encoder_with_the_kernel_takes_the_request(self):
        """The check is per encoder, not a blanket exemption for all of them.

        Whisper, Wav2Vec2, HuBERT and Qwen2-Audio all carry the kernel, so
        swapping the encoder must be enough to get flash attention there too.
        """
        from transformers import WhisperConfig

        config = _local_melt_config(
            audio_encoder_config=WhisperConfig(
                d_model=32, encoder_layers=1, decoder_layers=1,
                encoder_attention_heads=2, decoder_attention_heads=2,
                encoder_ffn_dim=64, decoder_ffn_dim=64, vocab_size=64,
            )
        )
        config._attn_implementation = "flash_attention_2"

        MELTForCausalLM._propagate_attn_implementation(config)

        assert config.audio_encoder_config._attn_implementation == "flash_attention_2"

    def test_sdpa_reaches_an_encoder_that_has_no_flash_kernel(self):
        """The gate is per implementation, not "this encoder gets nothing"."""
        config = _local_melt_config()
        config._attn_implementation = "sdpa"

        MELTForCausalLM._propagate_attn_implementation(config)

        assert config.audio_encoder_config._attn_implementation == "sdpa"

    def test_an_explicit_decoder_value_is_not_overwritten(self):
        """train.py sets the decoder's implementation directly; it must stick."""
        config = _local_melt_config()
        config.text_decoder_config._attn_implementation = "flash_attention_2"
        config._attn_implementation = "sdpa"

        MELTForCausalLM._propagate_attn_implementation(config)

        assert config.text_decoder_config._attn_implementation == "flash_attention_2"

    def test_nothing_requested_leaves_the_sub_configs_alone(self):
        config = _local_melt_config()
        config._attn_implementation = None

        MELTForCausalLM._propagate_attn_implementation(config)

        assert config.text_decoder_config._attn_implementation is None
        assert config.audio_encoder_config._attn_implementation is None

    def test_it_runs_on_every_construction_path_not_just_from_pretrained(self):
        """`__init__` is the hook, so a fresh scaffold goes through it too.

        `MELTForCausalLM(config, load_backbones=True)` -- the training path that
        builds a new model over pretrained backbones -- reaches the same
        `__init__` as `from_pretrained`, so the decoder is constructed with
        whatever was asked for either way.
        """
        config = _local_melt_config()
        config._attn_implementation = "sdpa"

        model = MELTForCausalLM(config, load_backbones=False)

        assert model.text_decoder.config._attn_implementation == "sdpa"

    def test_the_fresh_training_path_is_unaffected(self):
        """`prepare_melt_config` already sets the decoder's implementation.

        It passes `decoder_kwargs={"attn_implementation": ...}`, which lands
        directly on the decoder sub-config, so on that path this propagation
        finds an explicit value and leaves it alone. The behaviour change is
        confined to configs that arrive with the value unset, which is what a
        round-tripped checkpoint gives you.

        Uses eager rather than flash_attention_2 only so the assertion survives
        a CPU-only runner, where instantiating a flash-attention config raises.
        """
        config = _local_melt_config()
        config.text_decoder_config._attn_implementation = "eager"
        config._attn_implementation = "sdpa"

        model = MELTForCausalLM(config, load_backbones=False)

        assert model.text_decoder.config._attn_implementation == "eager"


# ============================================================================
# Generation stops at the merged turn-end id when the backbones come from the Hub
#
# setup._merge_chat_template_eos_token_id puts the chat template's turn-end id into
# text_decoder_config.eos_token_id, which is where transformers derives the decoder's
# generation_config from -- but only on the from_config path. `from_pretrained`
# (load_backbones=True) replaces it with one rebuilt from the Hub's files, so a run that
# started from raw Hub components decoded every sample to max_new_tokens while a run
# that started from a saved checkpoint stopped at the turn end (#124, from-scratch half).
# ============================================================================


class TestFromScratchGenerationStopsAtTurnEnd:
    RAW_EOS, HUB_ONLY_EOS, TURN_END = 4, 9, 7

    def _build(self, tmp_path, hub_generation_eos):
        """What train.py builds when `model.ckpt` is unset, over on-disk stand-ins for Hub repos.

        `hub_generation_eos` is the stop list in the decoder repo's generation_config.json, or
        None for a repo with no such file (Qwen/Qwen3.5-2B ships none).
        """
        from transformers import AutoModel, AutoModelForCausalLM, GenerationConfig

        source = _local_melt_config()
        source.text_decoder_config.eos_token_id = self.RAW_EOS
        AutoModelForCausalLM.from_config(source.text_decoder_config).save_pretrained(tmp_path / "decoder")
        AutoModel.from_config(source.audio_encoder_config).save_pretrained(tmp_path / "encoder")
        (tmp_path / "decoder" / "generation_config.json").unlink(missing_ok=True)
        if hub_generation_eos is not None:
            GenerationConfig(eos_token_id=hub_generation_eos).save_pretrained(tmp_path / "decoder")

        config = MELTConfig(
            audio_encoder=str(tmp_path / "encoder"),
            text_decoder=str(tmp_path / "decoder"),
            adapter_config={"_type": "mlp"},
        )
        config.text_decoder_config.eos_token_id = [self.RAW_EOS, self.TURN_END]  # as setup.py merges it
        return MELTForCausalLM(config, load_backbones=True)

    @pytest.mark.parametrize(
        "hub_generation_eos", [None, [RAW_EOS]], ids=["no-generation-config", "generation-config"]
    )
    def test_generation_stops_at_the_turn_end_token(self, tmp_path, hub_generation_eos):
        from transformers import LogitsProcessor, LogitsProcessorList

        turn_end = self.TURN_END

        class EmitTurnEnd(LogitsProcessor):
            def __call__(self, input_ids, scores):
                forced = torch.full_like(scores, float("-inf"))
                forced[:, turn_end] = 0.0
                return forced

        model = self._build(tmp_path, hub_generation_eos)
        input_ids = torch.tensor([[1, 5, 6]])
        generated = model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=8,
            do_sample=False,
            logits_processor=LogitsProcessorList([EmitTurnEnd()]),
        )

        assert generated.shape[-1] == 1

    def test_a_stop_id_only_the_hubs_generation_config_lists_is_kept(self, tmp_path):
        """A Hub generation_config.json can list stop ids its config.json lacks (EuroLLM-1.7B-Instruct-2512:
        [4, 2] against 4); overwriting with the config's list would drop them."""
        model = self._build(tmp_path, [self.RAW_EOS, self.HUB_ONLY_EOS])

        assert model.text_decoder.generation_config.eos_token_id == [
            self.RAW_EOS,
            self.HUB_ONLY_EOS,
            self.TURN_END,
        ]


# ============================================================================
# Conformer adapter: the layers follow the adapter's own stride and kernel,
# for any encoder (audio-stack crossing, 10 Hz via stride 5 / kernel 5)
#
# The adapter's length bookkeeping reads adapter_config, but the HF layer it wraps
# reads whatever config it is handed. Handed the encoder's, the two disagreed (w2v-BERT
# at stride 5 emitted 25 Hz while the bookkeeping said 10), and only w2v-BERT's config
# has the attributes the layer needs at all. These use the real layer, unlike the
# mocked shape tests above, because a mock cannot see either failure.
# ============================================================================


def _tiny_encoder_config(family: str, width: int = 64):
    """A small in-memory encoder config of one family, so no Hub access."""
    from transformers import HubertConfig, Wav2Vec2BertConfig, Wav2Vec2Config, WhisperConfig

    if family == "w2v-bert":
        return Wav2Vec2BertConfig(
            hidden_size=width, output_hidden_size=width, num_hidden_layers=1,
            num_attention_heads=2, intermediate_size=2 * width,
            feature_projection_input_dim=16,
        )
    if family == "whisper":
        return WhisperConfig(
            d_model=width, encoder_layers=1, decoder_layers=1, encoder_attention_heads=2,
            decoder_attention_heads=2, encoder_ffn_dim=2 * width, decoder_ffn_dim=2 * width,
            vocab_size=64, num_mel_bins=16,
        )
    if family == "wav2vec2":
        return Wav2Vec2Config(
            hidden_size=width, num_hidden_layers=1, num_attention_heads=2,
            intermediate_size=2 * width,
        )
    if family == "hubert":
        return HubertConfig(
            hidden_size=width, num_hidden_layers=1, num_attention_heads=2,
            intermediate_size=2 * width,
        )
    raise ValueError(family)


def _conformer_adapter(encoder_config, **adapter_kwargs):
    config = _local_melt_config(audio_encoder_config=encoder_config)
    config.adapter_config._type = "conformer"
    for key, value in adapter_kwargs.items():
        setattr(config.adapter_config, key, value)
    return MELTConformerAdapter(config)


def _run(adapter, seq_len=100, width=64):
    """(frames emitted, frames the adapter predicts) for a batch with one padded row."""
    x = torch.randn(2, seq_len, width)
    mask = torch.ones(2, seq_len, dtype=torch.long)
    mask[1, seq_len // 2:] = 0
    with torch.no_grad():
        out = adapter.eval()(x, attention_mask=mask)
    predicted, _ = adapter._get_output_features_shape(tuple(x.shape), mask)
    return out.shape[1], predicted[1]


class TestConformerAdapterLayers:
    def test_the_convs_follow_the_adapters_stride_and_kernel_not_the_encoders(self):
        encoder = _tiny_encoder_config("w2v-bert")
        assert (encoder.adapter_stride, encoder.adapter_kernel_size) == (2, 3)

        adapter = _conformer_adapter(encoder, adapter_stride=5, adapter_kernel_size=5)

        conv = adapter.layers[0].residual_conv
        assert (conv.stride, conv.kernel_size) == ((5,), (5,))
        emitted, predicted = _run(adapter)
        assert emitted == predicted == 20, "100 frames at stride 5: 10 Hz from a 50 Hz encoder"

    def test_the_encoders_own_config_is_left_alone(self):
        """Its adapter_* keys are its own checkpoint's; this adapter must not rewrite them."""
        encoder = _tiny_encoder_config("w2v-bert")

        _conformer_adapter(encoder, adapter_stride=5, adapter_kernel_size=5)

        assert (encoder.adapter_stride, encoder.adapter_kernel_size) == (2, 3)

    @pytest.mark.parametrize("family", ["w2v-bert", "whisper", "wav2vec2", "hubert"])
    def test_it_builds_and_runs_on_every_encoder_family(self, family):
        """Only w2v-BERT's config carries `conformer_conv_dropout` and friends."""
        adapter = _conformer_adapter(
            _tiny_encoder_config(family), adapter_stride=5, adapter_kernel_size=5
        )

        emitted, predicted = _run(adapter)

        assert emitted == predicted == 20

    def test_the_layers_take_the_encoders_width(self):
        for width in (48, 96):
            adapter = _conformer_adapter(_tiny_encoder_config("whisper", width))
            assert adapter.layers[0].residual_layer_norm.normalized_shape == (width,)

    def test_the_default_layer_is_the_one_w2vbert_always_had(self):
        """A default Wav2Vec2BertConfig is w2v-BERT 2.0's own (1024 wide, 16 heads, 4096
        feed-forward, ReLU, 1e-5), so building from the width alone must reproduce it."""
        from transformers import Wav2Vec2BertConfig
        from transformers.models.wav2vec2_bert.modeling_wav2vec2_bert import Wav2Vec2BertAdapterLayer

        encoder = Wav2Vec2BertConfig()
        config = _local_melt_config(audio_encoder_config=encoder)
        config.adapter_config._type = "conformer"

        ours = MELTConformerAdapter(config).layers[0]
        original = Wav2Vec2BertAdapterLayer(encoder)

        assert {k: tuple(v.shape) for k, v in ours.state_dict().items()} == {
            k: tuple(v.shape) for k, v in original.state_dict().items()
        }

    def test_the_layers_are_the_plain_ones_unless_qk_norm_is_asked_for(self):
        """QK-norm changes the function the adapter computes, so a config that does not say
        so, as every checkpoint trained before the option, must build the historical layer."""
        adapter = _conformer_adapter(_tiny_encoder_config("whisper", 64))
        attn = adapter.layers[0].self_attn

        assert type(attn.linear_q) is torch.nn.Linear
        assert type(attn.linear_k) is torch.nn.Linear
        assert not any("norm_weight" in name for name in adapter.state_dict())

    def test_qk_norm_normalises_queries_and_keys_and_leaves_the_values_plain(self):
        from melt.modeling.modeling_melt import _HeadNormLinear

        adapter = _conformer_adapter(_tiny_encoder_config("whisper", 64), qk_norm=True)
        attn = adapter.layers[0].self_attn

        assert isinstance(attn.linear_q, _HeadNormLinear)
        assert isinstance(attn.linear_k, _HeadNormLinear)
        assert attn.linear_q.head_size == attn.linear_k.head_size == attn.head_size
        assert type(attn.linear_v) is torch.nn.Linear

    def test_the_attention_logits_do_not_follow_the_query_and_key_weights(self):
        """Unbounded logits saturate the softmax under full-LR Adam and overflow the backward
        in bf16 (board 2026-09-29): q and k must be normalised per head."""
        adapter = _conformer_adapter(_tiny_encoder_config("whisper", 64), qk_norm=True).eval()
        attn = adapter.layers[0].self_attn
        x = torch.randn(2, 20, 64)

        def q_and_k_rms():
            with torch.no_grad():
                return [getattr(attn, n)(x).pow(2).mean().sqrt().item() for n in ("linear_q", "linear_k")]

        before = q_and_k_rms()
        with torch.no_grad():
            attn.linear_q.weight.mul_(100)
            attn.linear_k.weight.mul_(100)
        after = q_and_k_rms()

        for b, a in zip(before, after):
            assert a == pytest.approx(b, rel=0.1)

    def test_the_layers_attention_is_sdpa_whatever_the_encoder_runs(self):
        """Wav2Vec2BertSelfAttention has no flash path."""
        encoder = _tiny_encoder_config("wav2vec2")
        encoder._attn_implementation = "eager"

        adapter = _conformer_adapter(encoder)

        assert adapter.layers[0].config._attn_implementation == "sdpa"

    @pytest.mark.parametrize("kernel, stride", [(3, 5), (5, 3), (2, 5)])
    def test_a_kernel_and_stride_that_pad_differently_are_refused(self, kernel, stride):
        """The layer pads by stride // 2, the length bookkeeping by kernel // 2. Where
        those differ the adapter reports one length and emits another."""
        with pytest.raises(ValueError, match="pad differently"):
            _conformer_adapter(
                _tiny_encoder_config("w2v-bert"), adapter_stride=stride, adapter_kernel_size=kernel
            )

    @pytest.mark.parametrize("stride", [1, 2, 4, 5, 10])
    def test_a_kernel_equal_to_the_stride_always_agrees_with_the_layer(self, stride):
        """The route the crossing takes: predicted length matches the emitted one."""
        adapter = _conformer_adapter(
            _tiny_encoder_config("w2v-bert"), adapter_stride=stride, adapter_kernel_size=stride
        )

        emitted, predicted = _run(adapter, seq_len=100)

        assert emitted == predicted


# ============================================================================
# _inject_tensor tests (2D attention mask case – no real decoder needed)
# ============================================================================


@pytest.mark.hub
class TestInjectTensor:
    """Test _inject_tensor using the 2-D (attention mask) path which does not
    require a live text_decoder instance."""

    @pytest.fixture
    def model(self):
        """Create a real MELTForCausalLM (tiny) for _inject_tensor testing."""
        config = _make_melt_config()
        config.audio_encoder_config.num_hidden_layers = 1
        config.text_decoder_config.n_layer = 1
        return MELTForCausalLM(config, load_backbones=True)

    def test_single_injection_mask(self, model):
        """Inject one audio mask into one text mask."""
        inject_id = model.config.audio_bos_token_id
        # text tokens: [3, inject, 3, 3]
        input_ids = torch.tensor([[3, inject_id, 3, 3]])
        target_mask = torch.ones(1, 4)  # (1, 4)
        source_mask = torch.ones(1, 3) * 0.5  # (1, 3)
        source_lengths = torch.tensor([[3]])

        result = model._inject_tensor(
            source_tensor=source_mask,
            target_tensor=target_mask,
            inject_token_id=inject_id,
            input_ids=input_ids,
            source_lengths=source_lengths,
            source_tensor_mask=None,
            pad_item=0.0,
        )

        # inject token replaced by 3 source tokens → seq_len = 4 - 1 + 3 = 6
        assert result.shape == (1, 6)

    def test_no_injection_when_no_token_raises(self, model):
        """If inject token is absent, _inject_tensor must raise ValueError."""
        inject_id = model.config.audio_bos_token_id
        input_ids = torch.tensor([[3, 3, 3, 3]])
        target_mask = torch.ones(1, 4)
        source_mask = torch.ones(1, 2) * 0.5
        source_lengths = torch.tensor([[2]])

        with pytest.raises(ValueError, match=r"not found in any input_ids"):
            model._inject_tensor(
                source_tensor=source_mask,
                target_tensor=target_mask,
                inject_token_id=inject_id,
                input_ids=input_ids,
                source_lengths=source_lengths,
                source_tensor_mask=None,
                pad_item=0.0,
            )


# ============================================================================
# MELTForSequenceClassification._inject_tensor -- a *separate* method from
# MELTForCausalLM's above, and the only one that reads
# text_decoder.config.eos_token_id directly rather than a pre-cached scalar
# (see MELTForCausalLM.__init__'s self._eos_token_id). A chat-formatted
# decoder's eos_token_id is a list of valid stop tokens (issue #124's fix, in
# melt.training.setup._merge_chat_template_eos_token_id), so this must not
# break when the two batch items below merge to different lengths and force
# the embedding padding path to actually run.
# ============================================================================


class _FakeTextDecoderForInjectTensor:
    """Exposes only what _inject_tensor touches -- no real HF model needed."""

    def __init__(self, eos_token_id):
        self.config = SimpleNamespace(eos_token_id=eos_token_id)
        self._embedding = torch.nn.Embedding(num_embeddings=16, embedding_dim=4)

    def get_input_embeddings(self):
        return self._embedding


class TestInjectTensorSequenceClassificationEosTokenId:
    def _call(self, eos_token_id):
        fake_self = SimpleNamespace(
            text_decoder=_FakeTextDecoderForInjectTensor(eos_token_id)
        )
        inject_id = 9
        # Item 0 injects a 1-frame audio span, item 1 a 3-frame one -- the
        # two batch items merge to different lengths (4 vs 6), which is what
        # exercises the `pad_item.unsqueeze(0).expand(...)` padding path.
        input_ids = torch.tensor([[1, inject_id, 2, 0], [1, inject_id, 2, 0]])
        target_tensor = torch.zeros(2, 4, 4)  # (batch, seq_len, hidden_size)
        source_tensor = torch.ones(2, 3, 4)
        source_tensor_mask = torch.tensor(
            [[True, False, False], [True, True, True]]
        )
        source_lengths = torch.tensor([[1], [3]])

        return MELTForSequenceClassification._inject_tensor(
            fake_self,
            source_tensor=source_tensor,
            target_tensor=target_tensor,
            inject_token_id=inject_id,
            input_ids=input_ids,
            source_lengths=source_lengths,
            source_tensor_mask=source_tensor_mask,
        )

    def test_scalar_eos_token_id(self):
        assert self._call(eos_token_id=5).shape == (2, 6, 4)

    def test_list_eos_token_id_does_not_break_padding(self):
        """Pre-fix, torch.tensor([[5, 7]]) gave a (1, 2, hidden) embedding
        instead of (hidden,), and `.expand(pad_len, hidden_size)` on that
        raised RuntimeError as soon as padding was needed."""
        assert self._call(eos_token_id=[5, 7]).shape == (2, 6, 4)


# ============================================================================
# MELTForCausalLM._merge_embeddings with several audios in one sample. Each audio's encoder
# output is padded to a fixed window with its valid frames first (Whisper's
# 30 s window), so the second audio's valid frames are not contiguous with the
# first's. The attention mask must be filtered by encoder_outputs_mask like the
# embeddings are; unfiltered, it read the first audio's padding for the second
# audio and masked it out of attention entirely.
# ============================================================================


def _fake_merge_self(cls, inject_id: int) -> SimpleNamespace:
    """A stand-in ``self`` carrying only what ``_merge_embeddings`` touches."""
    fake_self = SimpleNamespace(
        config=SimpleNamespace(audio_token_id=inject_id),
        text_decoder=_FakeTextDecoderForInjectTensor(eos_token_id=0),
        _eos_token_id=0,
    )
    fake_self._inject_tensor = lambda **kwargs: cls._inject_tensor(fake_self, **kwargs)
    return fake_self


class TestMergeEmbeddingsMultipleAudios:
    INJECT_ID = 9

    def _merge(self, input_ids, encoder_hidden_states, encoder_outputs_mask, audio_lengths):
        cls = MELTForCausalLM
        fake_self = _fake_merge_self(cls, self.INJECT_ID)
        return cls._merge_embeddings(
            fake_self,
            decoder_input_embs=torch.zeros(*input_ids.shape, 4),
            encoder_hidden_states=encoder_hidden_states,
            encoder_outputs_mask=encoder_outputs_mask,
            audio_lengths=audio_lengths,
            input_ids=input_ids,
            attention_mask=torch.ones(input_ids.shape, dtype=torch.long),
            labels=None,
        )

    def test_every_audio_is_attended_at_its_placeholder(self):
        """Audio A (2 valid frames) then B (3), each padded to a 5-frame window."""
        i = self.INJECT_ID
        input_ids = torch.tensor([[1, i, 2, i, 3]])
        hidden = torch.full((1, 10, 4), -1.0)  # padding frames are -1
        hidden[0, 0:2] = 1.0  # A's valid frames
        hidden[0, 5:8] = 2.0  # B's valid frames
        mask = torch.tensor([[1, 1, 0, 0, 0, 1, 1, 1, 0, 0]])

        embeds, attention_mask, _ = self._merge(input_ids, hidden, mask, torch.tensor([[2, 3]]))

        assert embeds[0, :, 0].tolist() == [0.0, 1.0, 1.0, 0.0, 2.0, 2.0, 2.0, 0.0]
        assert attention_mask.tolist() == [[1] * 8]

    def test_one_audio_per_sample_is_unchanged(self):
        """The single-audio (training) case: right-padded encoder outputs, left-padded merge."""
        i = self.INJECT_ID
        input_ids = torch.tensor([[1, i, 2], [1, i, 2]])
        hidden = torch.ones(2, 3, 4)
        mask = torch.tensor([[1, 0, 0], [1, 1, 1]])

        embeds, attention_mask, _ = self._merge(input_ids, hidden, mask, torch.tensor([[1], [3]]))

        assert embeds.shape == (2, 5, 4)
        assert attention_mask.tolist() == [[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]]
