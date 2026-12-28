# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for DFly2 HF config and Mistral5DFlySpeculatorConfig."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm.config import LoadConfig, ModelConfig, ParallelConfig
from vllm.config.speculative import SpeculativeConfig
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.model_executor.models.registry import ModelRegistry
from vllm.models.mistral.mistral5.dfly_config import Mistral5DFlySpeculatorConfig
from vllm.transformers_utils.config import get_config
from vllm.transformers_utils.configs.dfly2 import DFly2Config
from vllm.transformers_utils.configs.mistral import adapt_config_dict
from vllm.v1.worker.gpu.spec_decode.speculator_config import get_method_config_class

NANO_PATTERN = (
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
)


def _nemochonk_params() -> dict:
    sharing = ["off"] * len(NANO_PATTERN)
    for idx, ch in enumerate(NANO_PATTERN):
        if ch == "*":
            sharing[idx] = "full"
    return {
        "dim": 3072,
        "n_layers": len(NANO_PATTERN),
        "head_dim": 256,
        "hidden_dim": 12288,
        "n_heads": 16,
        "n_kv_heads": 1,
        "norm_eps": 1e-5,
        "vocab_size": 262144,
        "tied_embeddings": False,
        "max_position_embeddings": 1048576,
        "hybrid_layer_pattern": NANO_PATTERN,
        "layer_naming_convention": "megatron",
        "nope": "nope",
        "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": 24,
            "n_v_heads": 24,
            "qk_head_dim": 128,
            "v_head_dim": 64,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": None},
            "num_householder": 3,
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "retention": {"max_forget": 0.1},
            }
        },
        "dsa": {
            "topk": 2048,
            "n_heads": 4,
            "head_dim": 128,
            "rope_head_dim": 0,
            "norm_eps": 1e-6,
            "fp8_indexer": True,
            "fp8_kv_cache": True,
            "fp8_kv_cache_scale_floor": 0.0,
            "sharing": ",".join(sharing),
        },
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "quantization": {"qformat_weight": "fp8_e4m3"},
        "converted": {"PackMxfp4RoutedExperts": True},
        "moe": {
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "expert_hidden_dim": 4096,
            "num_shared_experts": 1,
            "expert_latent_dim": 768,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "router_bias_space": "score",
        },
        "dtype": torch.bfloat16,
    }


def _nemochonk_dfly2_dict() -> dict:
    return {
        "architectures": ["DFly2DraftModel"],
        "model_type": "dfly2",
        "model_arch": "dflash",
        "layer_arch": "dflash",
        "hidden_size": 3072,
        "intermediate_size": 9216,
        "num_hidden_layers": 4,
        "num_attention_heads": 16,
        "num_key_value_heads": 1,
        "head_dim": 256,
        "vocab_size": 262144,
        "max_position_embeddings": 1048576,
        "rms_norm_eps": 1e-5,
        "hidden_act": "silu",
        "tie_word_embeddings": False,
        "num_target_layers": 4,
        "target_hidden_size": 3072,
        "target_num_hidden_layers": 40,
        "target_layer_ids": [21, 26, 31, 35],
        "mask_token_id": 999,
        "target_kv_layers": [22, 27, 32, 36],
        "target_index_layer": [22, 27, 32, 36],
        "target_index_topk": 2048,
        "target_attn_init_layers": [22, 27, 32, 36],
        "attention_type": "mistral5_mqa",
        "draft_mlp_type": "dense",
        "dsa_backend": "grouped",
        "mtp_fusion": "slot0",
        "mtp_fusion_init": "random",
        "enable_hidden_correction": True,
        "hidden_correction_intermediate_size": 3072,
        "attentive_correction": False,
        "enable_confidence_head": True,
        "confidence_on_prenorm_hidden": False,
        "markov_rank": 0,
        "confidence_head_with_markov": False,
        "dtype": "bfloat16",
    }


def _make_target_model_config(
    *,
    dtype: torch.dtype = torch.bfloat16,
    tie_word_embeddings: bool = False,
) -> SimpleNamespace:
    params = _nemochonk_params()
    params["tied_embeddings"] = tie_word_embeddings
    hf_config = adapt_config_dict(params, defaults={})
    return SimpleNamespace(
        model="/tmp/nemochonk-target",
        hf_config=hf_config,
        hf_text_config=hf_config.get_text_config(),
        dtype=dtype,
        quantization="mistral5",
        config_format="mistral",
        tokenizer="/tmp/nemochonk-target",
        tokenizer_mode="mistral",
        trust_remote_code=False,
        allowed_local_media_path="",
        allowed_media_domains=None,
        seed=0,
        tokenizer_revision=None,
        max_model_len=1048576,
        enforce_eager=False,
        max_logprobs=20,
        hf_overrides=None,
        get_hidden_size=lambda: hf_config.get_text_config().hidden_size,
    )


def _make_spec(
    tmp_path: Path,
    *,
    draft_overrides: dict | None = None,
    num_speculative_tokens: int | None = 7,
    tp_size: int = 1,
    pp_size: int = 1,
    pcp_size: int = 1,
    dcp_size: int = 1,
    draft_tp: int | None = None,
    spec_quantization: str | None = None,
    kv_cache_dtype: str | None = None,
    attention_backend=None,
    target_dtype: torch.dtype = torch.bfloat16,
    target_tied: bool = False,
) -> SimpleNamespace:
    draft_dir = tmp_path / "dfly2_draft"
    draft_dir.mkdir(parents=True, exist_ok=True)
    cfg = _nemochonk_dfly2_dict()
    if draft_overrides:
        cfg.update(draft_overrides)
    (draft_dir / "config.json").write_text(json.dumps(cfg))

    target = _make_target_model_config(
        dtype=target_dtype, tie_word_embeddings=target_tied
    )
    loaded_draft_cfg = get_config(str(draft_dir), trust_remote_code=False)
    derived_draft_cfg = Mistral5DFlySpeculatorConfig.derive_draft_hf_config(
        loaded_draft_cfg, target_config=target.hf_config
    )
    draft_model_config = SimpleNamespace(
        model=str(draft_dir),
        hf_config=derived_draft_cfg,
        hf_text_config=derived_draft_cfg,
        quantization=spec_quantization,
        config_format="hf",
        architectures=derived_draft_cfg.architectures,
    )
    parallel = SimpleNamespace(
        tensor_parallel_size=tp_size,
        data_parallel_size=1,
        pipeline_parallel_size=pp_size,
        prefill_context_parallel_size=pcp_size,
        decode_context_parallel_size=dcp_size,
    )
    return SimpleNamespace(
        custom_method=None,
        method="dfly",
        model=str(draft_dir),
        num_speculative_tokens=num_speculative_tokens,
        target_model_config=target,
        draft_model_config=draft_model_config,
        target_parallel_config=parallel,
        draft_tensor_parallel_size=draft_tp,
        quantization=spec_quantization,
        kv_cache_dtype=kv_cache_dtype,
        attention_backend=attention_backend,
        enable_adaptive_verification=False,
        rejection_sample_method="standard",
    )


def test_dfly2_hf_config_parsing(tmp_path: Path):
    draft_dir = tmp_path / "dfly2"
    draft_dir.mkdir()
    (draft_dir / "config.json").write_text(json.dumps(_nemochonk_dfly2_dict()))

    cfg = get_config(str(draft_dir), trust_remote_code=False)
    assert isinstance(cfg, DFly2Config)
    assert cfg.model_type == "dfly2"
    assert cfg.hidden_size == 3072
    assert cfg.intermediate_size == 9216
    assert cfg.num_hidden_layers == 4
    assert cfg.num_attention_heads == 16
    assert cfg.num_key_value_heads == 1
    assert cfg.head_dim == 256
    assert cfg.vocab_size == 262144
    assert cfg.tie_word_embeddings is False
    assert cfg.target_kv_layers == [22, 27, 32, 36]
    assert cfg.target_index_layer == [22, 27, 32, 36]
    assert cfg.target_layer_ids == [21, 26, 31, 35]
    assert DFly2Config().enable_confidence_head is False


def test_mistral5_dfly_registry_and_method_lookup(tmp_path: Path):
    assert "Mistral5DFlyForCausalLM" in ModelRegistry.get_supported_archs()
    spec = _make_spec(tmp_path)
    config_cls = get_method_config_class(spec)
    assert config_cls is Mistral5DFlySpeculatorConfig
    assert config_cls.draft_config_format(spec) == "hf"
    assert config_cls.default_model(spec) == spec.model
    with pytest.raises(ValueError, match="speculative_config.model"):
        config_cls.default_model(SimpleNamespace(model=None))


def test_mistral5_dfly_end_to_end_speculative_config(tmp_path: Path):
    target_dir = tmp_path / "target"
    target_dir.mkdir()
    params = _nemochonk_params()
    # Keep dtype as string in JSON params.json
    params["dtype"] = "bfloat16"
    (target_dir / "params.json").write_text(json.dumps(params))
    # Minimal tekkenizer / tokenizer config so ModelConfig doesn't need hub
    (target_dir / "tokenizer_config.json").write_text(json.dumps({}))

    draft_dir = tmp_path / "draft"
    draft_dir.mkdir()
    draft_dict = _nemochonk_dfly2_dict()
    draft_dict["block_size"] = 8
    (draft_dir / "config.json").write_text(json.dumps(draft_dict))

    target_mc = ModelConfig(
        model=str(target_dir),
        config_format="mistral",
        tokenizer_mode="auto",
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=32768,
    )
    spec = SpeculativeConfig(
        method="dfly",
        model=str(draft_dir),
        target_model_config=target_mc,
        target_parallel_config=ParallelConfig(),
    )
    assert spec.num_speculative_tokens == 7
    assert spec.draft_model_config.config_format == "hf"
    assert spec.draft_model_config.hf_config.model_type == "dfly2"
    assert spec.draft_model_config.architectures == ["Mistral5DFlyForCausalLM"]
    assert spec.draft_model_config.hf_config.dfly_enable_lm_head_fp32 is True
    assert spec.draft_model_config.hf_config.dsa_fp8_kv_cache is True

    # get_draft_load_config falls back from load_format='mistral' to 'auto'
    # for standalone HF drafts, while keeping 'mistral' for mistral-format drafts.
    vllm_cfg = SimpleNamespace(
        speculative_config=spec,
        load_config=LoadConfig(load_format="mistral"),
    )
    draft_load_cfg = get_draft_load_config(vllm_cfg)
    assert draft_load_cfg.load_format == "auto"

    mtp_vllm_cfg = SimpleNamespace(
        speculative_config=SimpleNamespace(
            draft_load_config=None,
            draft_model_config=SimpleNamespace(config_format="mistral"),
        ),
        load_config=LoadConfig(load_format="mistral"),
    )
    assert get_draft_load_config(mtp_vllm_cfg).load_format == "mistral"


def test_mistral5_dfly_resolve_num_speculative_tokens(tmp_path: Path):
    spec = _make_spec(tmp_path, num_speculative_tokens=None)
    with pytest.raises(ValueError, match="num_speculative_tokens"):
        Mistral5DFlySpeculatorConfig.resolve_num_speculative_tokens(spec)

    spec_block = _make_spec(
        tmp_path,
        draft_overrides={"block_size": 8},
        num_speculative_tokens=None,
    )
    Mistral5DFlySpeculatorConfig.resolve_num_speculative_tokens(spec_block)
    assert spec_block.num_speculative_tokens == 7

    spec_anchor = _make_spec(
        tmp_path,
        draft_overrides={"dfly_block_size": 8, "sample_from_anchor": True},
        num_speculative_tokens=None,
    )
    Mistral5DFlySpeculatorConfig.resolve_num_speculative_tokens(spec_anchor)
    assert spec_anchor.num_speculative_tokens == 8


def test_mistral5_dfly_validates_nemochonk_constraints(tmp_path: Path):
    valid = _make_spec(tmp_path, tp_size=4)
    Mistral5DFlySpeculatorConfig.adapt_draft_model_config(valid)
    Mistral5DFlySpeculatorConfig.apply_options(valid)

    # Valid context_local_window values
    for cw in (None, 0, 16):
        Mistral5DFlySpeculatorConfig.adapt_draft_model_config(
            _make_spec(tmp_path, draft_overrides={"context_local_window": cw})
        )

    # Valid KV cache dtypes
    for kv_dtype in (None, "auto", "bfloat16", "fp8_ds_mla"):
        Mistral5DFlySpeculatorConfig.apply_options(
            _make_spec(tmp_path, kv_cache_dtype=kv_dtype)
        )

    with pytest.raises(ValueError, match="BF16 or fp8_ds_mla"):
        Mistral5DFlySpeculatorConfig.apply_options(
            _make_spec(tmp_path, kv_cache_dtype="fp8")
        )

    with pytest.raises(ValueError, match="attention backend"):
        Mistral5DFlySpeculatorConfig.apply_options(
            _make_spec(tmp_path, attention_backend="FLASH_ATTN")
        )

    bad_cases = [
        ({"tie_word_embeddings": True}, {}, "untied embeddings"),
        ({"num_key_value_heads": 4}, {}, "num_key_value_heads"),
        ({"head_dim": 128}, {}, "head_dim"),
        ({"hidden_size": 4096}, {}, "hidden_size"),
        ({"vocab_size": 131072}, {}, "vocab_size"),
        ({"target_kv_layers": [21, 27, 32, 36]}, {}, "full_attention"),
        ({"target_kv_layers": [22, 22, 32, 36]}, {}, "distinct"),
        ({"target_layer_ids": [20, 26, 31, 35]}, {}, "target_layer_ids"),
        ({"context_local_window": -1}, {}, "context_local_window"),
        ({"context_local_window": True}, {}, "context_local_window"),
        ({"context_local_window": "16"}, {}, "context_local_window"),
        ({"context_local_window": 1.5}, {}, "context_local_window"),
        ({"compact_rope_theta": 10000.0}, {}, "NoPE only"),
        ({}, {"pp_size": 2}, "pipeline_parallel_size=1"),
        ({}, {"pcp_size": 2}, "prefill_context_parallel_size=1"),
        ({}, {"dcp_size": 2}, "decode_context_parallel_size=1"),
        ({}, {"tp_size": 4, "draft_tp": 1}, "same TP size"),
        ({}, {"spec_quantization": "fp8"}, "quantized draft"),
        ({}, {"target_dtype": torch.float16}, "BF16 target"),
        ({}, {"target_tied": True}, "untied target"),
    ]
    for draft_ov, spec_kw, err_match in bad_cases:
        spec = _make_spec(tmp_path, draft_overrides=draft_ov, **spec_kw)
        with pytest.raises(ValueError, match=err_match):
            Mistral5DFlySpeculatorConfig.adapt_draft_model_config(spec)


def test_dfly_env_vars_registered(monkeypatch: pytest.MonkeyPatch):
    import vllm.envs as envs

    assert "VLLM_DFLY_HC_TOPK" in envs.environment_variables
    assert "VLLM_DFLY_LM_HEAD_DTYPE" in envs.environment_variables
    monkeypatch.delenv("VLLM_DFLY_HC_TOPK", raising=False)
    monkeypatch.delenv("VLLM_DFLY_LM_HEAD_DTYPE", raising=False)
    assert envs.VLLM_DFLY_HC_TOPK is None
    assert envs.VLLM_DFLY_LM_HEAD_DTYPE is None
    monkeypatch.setenv("VLLM_DFLY_HC_TOPK", "32")
    monkeypatch.setenv("VLLM_DFLY_LM_HEAD_DTYPE", "bf16")
    assert envs.VLLM_DFLY_HC_TOPK == 32
    assert envs.VLLM_DFLY_LM_HEAD_DTYPE == "bf16"
