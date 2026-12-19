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

import torch
from torch import nn
from transformers.modeling_outputs import BaseModelOutputWithPast
from trl.trainer.dpo_trainer import DataCollatorForPreference

from ..modeling import MELTForCausalLM, MELTProcessor


class MELTDPOModel(nn.Module):
    """MELT behind the two-entry interface TRL's fused LM head expects."""

    def __init__(self, melt: MELTForCausalLM):
        super().__init__()
        self._melt = melt
        self.last_aux_loss: torch.Tensor | None = None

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
        for i, example in enumerate(examples):
            audio = example.get("audio")
            if not audio:
                raise ValueError(f"row {i}: missing audio")
            sampling_rate = audio.get("sampling_rate")
            if sampling_rate != 16000:
                raise ValueError(f"row {i}: sampling_rate must be 16000, got {sampling_rate}")
            array = audio.get("array")
            if array is None or len(array) == 0:
                raise ValueError(f"row {i}: missing audio")

        batch = super().__call__(examples)
        n = len(examples)
        for i in range(n):
            if int(batch["completion_mask"][i].sum()) == 0:
                raise ValueError(f"row {i}: no completion token survives max_length")
            if int(batch["completion_mask"][n + i].sum()) == 0:
                raise ValueError(f"row {i}: no completion token survives max_length")

        audio_inputs, _ = self.processor._process_audio(
            [[example["audio"]["array"]] for example in examples],
            is_batched=True,
            audio_kwargs={"sampling_rate": 16000, "return_attention_mask": True, "return_tensors": "pt"},
        )
        input_features = audio_inputs["input_features"]
        batch["input_features"] = torch.cat([input_features, input_features])
        features_attention_mask = audio_inputs.get("features_attention_mask")
        if features_attention_mask is not None:
            batch["features_attention_mask"] = torch.cat([features_attention_mask, features_attention_mask])
        return {k: v for k, v in batch.items() if torch.is_tensor(v)}
