# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration for standalone DFly2 speculative draft checkpoints."""

from transformers import PreTrainedConfig


class DFly2Config(PreTrainedConfig):
    """HuggingFace config for DFly2 drafters exported by AngelSpec."""

    model_type = "dfly2"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 262144,
        hidden_size: int = 3072,
        intermediate_size: int = 9216,
        num_hidden_layers: int = 4,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 1,
        head_dim: int = 256,
        hidden_act: str = "silu",
        max_position_embeddings: int = 1048576,
        rms_norm_eps: float = 1e-5,
        tie_word_embeddings: bool = False,
        markov_rank: int = 0,
        confidence_head_with_markov: bool = False,
        enable_confidence_head: bool = False,
        enable_hidden_correction: bool = True,
        hidden_correction_intermediate_size: int | None = None,
        enable_logit_correction: bool = False,
        mtp_fusion: str = "slot0",
        sample_from_anchor: bool = False,
        draft_mlp_type: str = "dense",
        **kwargs,
    ) -> None:
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            hidden_act=hidden_act,
            **kwargs,
        )
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.markov_rank = markov_rank
        self.confidence_head_with_markov = confidence_head_with_markov
        self.enable_confidence_head = enable_confidence_head
        self.enable_hidden_correction = enable_hidden_correction
        self.hidden_correction_intermediate_size = hidden_correction_intermediate_size
        self.enable_logit_correction = enable_logit_correction
        self.mtp_fusion = mtp_fusion
        self.sample_from_anchor = sample_from_anchor
        self.draft_mlp_type = draft_mlp_type
