# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DFly2 speculator configuration for Mistral 5 (NemoChonk-95B-Nano)."""

from collections.abc import Callable
from copy import deepcopy
from functools import partial
from typing import TYPE_CHECKING

from transformers import PreTrainedConfig

from vllm.v1.worker.gpu.spec_decode.dfly.config import DFlySpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig


def _derive_mistral5_dfly_config(
    hf_config: PreTrainedConfig,
    *,
    target_config: PreTrainedConfig,
    target_model_type: str = "mistral5",
) -> PreTrainedConfig:
    """Validate and adapt a standalone DFly2 HF config against a Mistral 5 target."""
    if hf_config.model_type.startswith("dummy_"):
        return hf_config
    target_text = target_config.get_text_config()
    if target_text.model_type != target_model_type:
        raise ValueError(f"DFly requires a {target_model_type} target model")
    if hf_config.model_type != "dfly2":
        raise ValueError(
            f"Mistral5 DFly requires a standalone 'dfly2' draft checkpoint, "
            f"got model_type={hf_config.model_type!r}"
        )

    config = deepcopy(hf_config)
    config.architectures = ["Mistral5DFlyForCausalLM"]
    config.v_head_dim = getattr(config, "v_head_dim", None) or getattr(
        config, "head_dim", 256
    )
    if getattr(config, "target_hidden_size", None) is None:
        config.target_hidden_size = target_text.hidden_size
    if getattr(config, "target_num_hidden_layers", None) is None:
        config.target_num_hidden_layers = target_text.num_hidden_layers
    if getattr(config, "target_index_topk", None) is None:
        config.target_index_topk = getattr(target_text, "index_topk", None)
    if (
        getattr(config, "enable_hidden_correction", True)
        and getattr(config, "hidden_correction_intermediate_size", None) is None
    ):
        config.hidden_correction_intermediate_size = config.hidden_size
    if (
        getattr(config, "head_dtype", None) is None
        and getattr(target_text, "head_dtype", None) is not None
    ):
        config.head_dtype = target_text.head_dtype
    if getattr(config, "dfly_enable_lm_head_fp32", None) is None:
        config.dfly_enable_lm_head_fp32 = (
            getattr(config, "head_dtype", None) == "float32"
        )
    config.dsa_fp8_kv_cache = bool(getattr(target_text, "dsa_fp8_kv_cache", False))
    config.dsa_fp8_kv_cache_scale_floor = float(
        getattr(target_text, "dsa_fp8_kv_cache_scale_floor", 0.0)
    )
    if getattr(config, "max_position_embeddings", None) is None:
        config.max_position_embeddings = target_text.max_position_embeddings
    return config


class Mistral5DFlySpeculatorConfig(DFlySpeculatorConfig):
    """Mistral 5 DFly2 configuration for standalone HF draft checkpoints."""

    speculator_class = (
        "vllm.models.mistral.mistral5.nvidia.dfly_speculator.Mistral5DFlySpeculator"
    )
    target_model_type = "mistral5"
    supported_options = DFlySpeculatorConfig.supported_options | {
        "use_confidence_head",
    }
    supports_adaptive_verification = True
    # DFly2 predicts per-position acceptance with its own confidence head.
    adaptive_verification_uses_draft_logits = False

    @classmethod
    def draft_config_format(cls, spec: "SpeculativeConfig") -> str:
        return "hf"

    @classmethod
    def default_model(cls, spec: "SpeculativeConfig") -> str:
        if spec.model is None:
            raise ValueError(
                "Mistral5 DFly requires speculative_config.model to point to "
                "the standalone DFly2 draft checkpoint."
            )
        return spec.model

    @classmethod
    def derive_draft_hf_config(
        cls,
        hf_config: PreTrainedConfig,
        *,
        target_config: PreTrainedConfig,
    ) -> PreTrainedConfig:
        return _derive_mistral5_dfly_config(
            hf_config,
            target_config=target_config,
            target_model_type=cls.target_model_type,
        )

    @classmethod
    def verify_target_parallel_config(cls, spec: "SpeculativeConfig") -> None:
        for field in (
            "pipeline_parallel_size",
            "prefill_context_parallel_size",
            "decode_context_parallel_size",
        ):
            if getattr(spec.target_parallel_config, field) != 1:
                raise ValueError(f"DFly requires {field}=1")

    @classmethod
    def draft_hf_overrides(
        cls, spec: "SpeculativeConfig"
    ) -> Callable[[PreTrainedConfig], PreTrainedConfig]:
        target = spec.target_model_config
        if target is None:
            raise ValueError("DFly requires target_model_config")
        if spec.model is None:
            raise ValueError(
                "Mistral5 DFly requires speculative_config.model to point to "
                "the standalone DFly2 draft checkpoint."
            )
        return partial(
            cls.derive_draft_hf_config,
            target_config=deepcopy(target.hf_config),
        )

    @classmethod
    def resolve_num_speculative_tokens(cls, spec: "SpeculativeConfig") -> None:
        n = spec.num_speculative_tokens
        hf_config = spec.draft_model_config.hf_config
        sample_from_anchor = bool(getattr(hf_config, "sample_from_anchor", False))
        if n is None:
            block_size = getattr(hf_config, "block_size", None)
            if block_size is None:
                block_size = getattr(hf_config, "dfly_block_size", None)
            if block_size is not None:
                if sample_from_anchor:
                    if type(block_size) is not int or not 1 <= block_size <= 16:
                        raise ValueError(
                            "Mistral5 DFly with sample_from_anchor requires "
                            "block_size in [1, 16]"
                        )
                    n = block_size
                else:
                    if type(block_size) is not int or not 2 <= block_size <= 17:
                        raise ValueError("Mistral5 DFly requires block_size in [2, 17]")
                    n = block_size - 1
        if n is None:
            raise ValueError(
                "Mistral5 DFly requires num_speculative_tokens (or "
                "block_size/dfly_block_size in the draft config)"
            )
        if type(n) is not int or not 1 <= n <= 16:
            raise ValueError("Mistral5 DFly requires num_speculative_tokens in [1, 16]")
        spec.num_speculative_tokens = n

    @classmethod
    def adapt_draft_model_config(cls, spec: "SpeculativeConfig") -> None:
        target = spec.target_model_config
        draft = spec.draft_model_config
        target_text = target.hf_text_config
        config = draft.hf_config

        if target_text.model_type != cls.target_model_type:
            raise ValueError(f"DFly requires a {cls.target_model_type} target model")
        if config.model_type != "dfly2":
            raise ValueError("Mistral5 DFly requires a dfly2 draft checkpoint")
        if str(target.dtype) != "torch.bfloat16":
            raise ValueError("DFly requires a BF16 target dtype")
        if draft.quantization is not None or spec.quantization is not None:
            raise ValueError("Mistral5 DFly does not support quantized draft weights")

        parallel = spec.target_parallel_config
        cls.verify_target_parallel_config(spec)
        if spec.draft_tensor_parallel_size not in (
            None,
            parallel.tensor_parallel_size,
        ):
            raise ValueError("DFly draft and target must use the same TP size")

        if getattr(config, "tie_word_embeddings", False):
            raise ValueError("Mistral5 DFly requires untied embeddings")
        if getattr(target_text, "tie_word_embeddings", False):
            raise ValueError("Mistral5 DFly requires an untied target model")

        if getattr(config, "draft_mlp_type", "dense") != "dense":
            raise ValueError("Mistral5 DFly requires dense FFNs")
        if getattr(config, "attention_type", "mistral5_mqa") != "mistral5_mqa":
            raise ValueError("Mistral5 DFly requires attention_type='mistral5_mqa'")
        if bool(getattr(config, "enable_logit_correction", False)):
            raise ValueError("Mistral5 DFly does not support enable_logit_correction")
        if int(getattr(config, "markov_rank", 0)) != 0:
            raise ValueError("Mistral5 DFly requires markov_rank=0")
        if getattr(config, "mtp_fusion", "slot0") not in (
            "slot0",
            "slot1",
            "broadcast",
            "fuse012",
        ):
            raise ValueError(
                f"Unsupported mtp_fusion={getattr(config, 'mtp_fusion', None)!r}"
            )

        num_layers = getattr(config, "num_hidden_layers", None)
        if type(num_layers) is not int or num_layers < 1:
            raise ValueError("Mistral5 DFly requires positive num_hidden_layers")

        for field in (
            "vocab_size",
            "hidden_size",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
        ):
            if getattr(config, field, None) != getattr(target_text, field, None):
                raise ValueError(f"DFly and target must have the same {field}")
        if config.num_key_value_heads != 1:
            raise ValueError("Mistral5 DFly requires MQA (num_key_value_heads=1)")
        if config.head_dim != 256:
            raise ValueError("Mistral5 DFly requires head_dim=256")
        draft_vocab_size = getattr(config, "draft_vocab_size", None)
        if draft_vocab_size not in (None, config.vocab_size):
            raise ValueError(
                "Mistral5 DFly requires draft_vocab_size to match vocab_size"
            )
        if getattr(config, "target_hidden_size", None) != target.get_hidden_size():
            raise ValueError("DFly target_hidden_size disagrees with the target")

        mask_token_id = getattr(config, "mask_token_id", None)
        if type(mask_token_id) is not int or not (
            0 <= mask_token_id < config.vocab_size
        ):
            raise ValueError("DFly mask_token_id is outside the vocabulary")

        context_local_window = getattr(config, "context_local_window", None)
        if context_local_window is not None and (
            type(context_local_window) is not int or context_local_window < 0
        ):
            raise ValueError(
                "DFly context_local_window must be None or a non-negative integer"
            )

        enable_hc = bool(getattr(config, "enable_hidden_correction", True))
        hc_inter = getattr(config, "hidden_correction_intermediate_size", None)
        if enable_hc and (type(hc_inter) is not int or hc_inter <= 0):
            raise ValueError(
                "DFly hidden_correction_intermediate_size must be positive"
            )

        divisible_sizes = [
            config.num_attention_heads,
            config.intermediate_size,
            config.vocab_size,
        ]
        if enable_hc:
            divisible_sizes.append(hc_inter)
        for size in divisible_sizes:
            if size % parallel.tensor_parallel_size:
                raise ValueError(
                    "DFly heads, FFN, and vocab dimensions must be divisible by TP"
                )

        target_layers = target_text.num_hidden_layers
        if getattr(config, "target_num_hidden_layers", None) not in (
            None,
            target_layers,
        ):
            raise ValueError("DFly target_num_hidden_layers disagrees with the target")

        target_topk = getattr(target_text, "index_topk", None)
        if (
            type(getattr(config, "target_index_topk", None)) is not int
            or config.target_index_topk <= 0
            or config.target_index_topk != target_topk
        ):
            raise ValueError("DFly target_index_topk disagrees with the target")

        indices = getattr(config, "target_index_layer", None)
        if isinstance(indices, int) and not isinstance(indices, bool):
            indices = [indices] * num_layers
        kv_layers = getattr(config, "target_kv_layers", None)
        if isinstance(kv_layers, int) and not isinstance(kv_layers, bool):
            kv_layers = [kv_layers] * num_layers

        layer_types = getattr(target_text, "layer_types", None)
        topk_pattern = getattr(target_text, "index_topk_pattern", None)
        validated: dict[str, list[int]] = {}
        for name, selected in (
            ("target_index_layer", indices),
            ("target_kv_layers", kv_layers),
        ):
            if (
                not isinstance(selected, list)
                or len(selected) != num_layers
                or any(
                    type(i) is not int or not 0 <= i < target_layers for i in selected
                )
            ):
                raise ValueError(
                    f"DFly {name} needs one valid target layer per draft layer"
                )
            validated_layers: list[int] = selected
            for idx in validated_layers:
                if layer_types is not None and layer_types[idx] != "full_attention":
                    raise ValueError(
                        f"DFly {name} layer {idx} must be sparse full_attention, "
                        f"got {layer_types[idx]!r}"
                    )
                if topk_pattern is not None and topk_pattern[idx] != "F":
                    raise ValueError(
                        f"DFly {name} layer {idx} must run a full indexer, "
                        f"got {topk_pattern[idx]!r}"
                    )
            validated[name] = validated_layers

        kv_layer_ids = validated["target_kv_layers"]
        index_layer_ids = validated["target_index_layer"]
        if len(set(kv_layer_ids)) != num_layers:
            raise ValueError("DFly requires distinct target KV layers")
        config.target_index_layer = index_layer_ids
        config.target_kv_layers = kv_layer_ids

        target_layer_ids = getattr(config, "target_layer_ids", None)
        if target_layer_ids is not None and list(target_layer_ids) != [
            layer - 1 for layer in kv_layer_ids
        ]:
            raise ValueError(
                "DFly target_layer_ids must equal [L - 1 for L in target_kv_layers]"
            )

        compact_rope_theta = getattr(config, "compact_rope_theta", 0.0)
        if compact_rope_theta:
            raise ValueError(
                "Mistral5 DFly currently supports NoPE only "
                f"(got compact_rope_theta={compact_rope_theta!r})"
            )

        if getattr(spec, "use_confidence_head", None) is False:
            config.enable_confidence_head = False

        super().adapt_draft_model_config(spec)

    @classmethod
    def apply_options(cls, spec: "SpeculativeConfig") -> None:
        if spec.kv_cache_dtype not in (None, "auto", "bfloat16", "fp8_ds_mla"):
            raise ValueError(
                "Mistral5 DFly requires BF16 or fp8_ds_mla sparse MQA KV cache"
            )
        if spec.attention_backend is not None:
            raise ValueError(
                "Mistral5 DFly does not support a draft attention backend override"
            )
        super().apply_options(spec)
