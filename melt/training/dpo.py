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

from ..modeling import MELTForCausalLM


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
