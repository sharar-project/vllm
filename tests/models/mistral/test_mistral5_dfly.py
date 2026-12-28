# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit and CUDA smoke tests for Mistral 5 DFly2 (NemoChonk-95B-Nano)."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import (
    CacheConfig,
    CompilationConfig,
    CUDAGraphMode,
    DeviceConfig,
    LoadConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    supports_eagle3,
)
from vllm.models.mistral.mistral5.nvidia.dfly import (
    Mistral5DFlyForCausalLM,
    Mistral5DFlyTargetReuse,
)
from vllm.models.mistral.mistral5.nvidia.dfly_speculator import (
    Mistral5DFlySpeculator,
)
from vllm.models.mistral.mistral5.nvidia.model import (
    Mistral5ForCausalLM,
    Mistral5Model,
)
from vllm.models.mistral.mistral5.nvidia.wide_residual import (
    WideRead,
    WideResidualConnection,
    WideResidualReadout,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.core.kv_cache_config_builder import get_kv_cache_config_builder
from vllm.v1.core.kv_cache_planning import get_kv_cache_groups_from_builder
from vllm.v1.worker.gpu.attn_utils import (
    build_slot_mappings_by_layer,
    get_kv_cache_layer_configs,
    init_attn_backend,
    init_kv_cache,
)
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states import init_model_state

SMALL_PATTERN = "M*M*"
_NEEDS_CUDA = not (current_platform.is_cuda() and torch.cuda.is_available())


def _small_mistral5_params() -> dict:
    return {
        "dim": 256,
        "n_layers": len(SMALL_PATTERN),
        "head_dim": 256,
        "hidden_dim": 512,
        "n_heads": 16,
        "n_kv_heads": 1,
        "norm_eps": 1e-5,
        "vocab_size": 1024,
        "tied_embeddings": False,
        "max_position_embeddings": 1024,
        "hybrid_layer_pattern": SMALL_PATTERN,
        "layer_naming_convention": "megatron",
        "nope": "nope",
        "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": 4,
            "n_v_heads": 4,
            "qk_head_dim": 64,
            "v_head_dim": 64,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": None},
            "num_householder": 1,
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "retention": {"max_forget": 0.1},
            }
        },
        "dsa": {
            "topk": 128,
            "n_heads": 4,
            "head_dim": 128,
            "rope_head_dim": 0,
            "norm_eps": 1e-6,
            "fp8_indexer": True,
            "fp8_kv_cache": True,
            "fp8_kv_cache_scale_floor": 0.0,
            "sharing": "off,full,off,full",
        },
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "quantization": None,
        "converted": None,
        "moe": {
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "expert_hidden_dim": 256,
            "num_shared_experts": 1,
            "expert_latent_dim": 128,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "router_bias_space": "score",
        },
        "dtype": "bfloat16",
    }


def _small_dfly2_dict() -> dict:
    return {
        "architectures": ["DFly2DraftModel"],
        "model_type": "dfly2",
        "model_arch": "dflash",
        "layer_arch": "dflash",
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_hidden_layers": 2,
        "num_attention_heads": 16,
        "num_key_value_heads": 1,
        "head_dim": 256,
        "vocab_size": 1024,
        "max_position_embeddings": 1024,
        "rms_norm_eps": 1e-5,
        "hidden_act": "silu",
        "tie_word_embeddings": False,
        "num_target_layers": 2,
        "target_hidden_size": 256,
        "target_num_hidden_layers": 4,
        "target_layer_ids": [0, 2],
        "mask_token_id": 999,
        "target_kv_layers": [1, 3],
        "target_index_layer": [1, 3],
        "target_index_topk": 128,
        "target_attn_init_layers": [1, 3],
        "attention_type": "mistral5_mqa",
        "draft_mlp_type": "dense",
        "dsa_backend": "grouped",
        "mtp_fusion": "slot0",
        "mtp_fusion_init": "random",
        "enable_hidden_correction": True,
        "hidden_correction_intermediate_size": 256,
        "attentive_correction": False,
        "enable_confidence_head": True,
        "confidence_on_prenorm_hidden": False,
        "markov_rank": 0,
        "confidence_head_with_markov": False,
        "dtype": "bfloat16",
    }


def _make_vllm_config(
    tmp_path: Path,
    *,
    cache_dtype: str = "bfloat16",
    num_speculative_tokens: int = 3,
    enable_adaptive_verification: bool = False,
) -> VllmConfig:
    target_dir = tmp_path / "target"
    target_dir.mkdir(parents=True, exist_ok=True)
    params = _small_mistral5_params()
    params["dsa"]["fp8_kv_cache"] = cache_dtype == "fp8_ds_mla"
    (target_dir / "params.json").write_text(json.dumps(params))
    (target_dir / "tokenizer_config.json").write_text(json.dumps({}))

    draft_dir = tmp_path / "draft"
    draft_dir.mkdir(parents=True, exist_ok=True)
    (draft_dir / "config.json").write_text(json.dumps(_small_dfly2_dict()))

    target_mc = ModelConfig(
        model=str(target_dir),
        config_format="mistral",
        tokenizer_mode="auto",
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=256,
        enforce_eager=not enable_adaptive_verification,
    )
    parallel_cfg = ParallelConfig()
    spec_cfg = SpeculativeConfig(
        method="dfly",
        model=str(draft_dir),
        num_speculative_tokens=num_speculative_tokens,
        target_model_config=target_mc,
        target_parallel_config=parallel_cfg,
        enable_adaptive_verification=enable_adaptive_verification,
    )
    cache_cfg = CacheConfig(
        block_size=64,
        gpu_memory_utilization=0.5,
        cache_dtype=cache_dtype,
        enable_prefix_caching=False,
    )
    sched_cfg = SchedulerConfig(
        max_num_batched_tokens=128,
        max_num_seqs=8,
        max_model_len=256,
        is_multimodal_model=False,
        is_encoder_decoder=False,
    )
    vllm_config = VllmConfig(
        model_config=target_mc,
        cache_config=cache_cfg,
        parallel_config=parallel_cfg,
        scheduler_config=sched_cfg,
        device_config=DeviceConfig(device="cuda"),
        load_config=LoadConfig(load_format="dummy"),
        compilation_config=CompilationConfig(
            mode=0,
            cudagraph_mode=(
                CUDAGraphMode.FULL_DECODE_ONLY
                if enable_adaptive_verification
                else CUDAGraphMode.NONE
            ),
        ),
        speculative_config=spec_cfg,
    )
    return vllm_config


def test_attention_writes_shared_kv_cache(monkeypatch: pytest.MonkeyPatch):
    from vllm.model_executor.layers.attention import attention as attn_mod

    vllm_config = VllmConfig()
    with set_current_vllm_config(vllm_config):
        layer0 = Attention(
            num_heads=4,
            head_size=64,
            scale=0.125,
            num_kv_heads=1,
            prefix="layers.0.self_attn.attn",
        )
        layer1_ro = Attention(
            num_heads=4,
            head_size=64,
            scale=0.125,
            num_kv_heads=1,
            prefix="layers.1.self_attn.attn",
            kv_sharing_target_layer_name="layers.0.self_attn.attn",
        )
        layer2_rw = Attention(
            num_heads=4,
            head_size=64,
            scale=0.125,
            num_kv_heads=1,
            prefix="layers.2.self_attn.attn",
            kv_sharing_target_layer_name="layers.0.self_attn.attn",
            writes_shared_kv_cache=True,
        )

    assert layer0.writes_kv_cache is True
    assert layer1_ro.writes_kv_cache is False
    assert layer2_rw.writes_kv_cache is True

    calls: list[str] = []
    monkeypatch.setattr(
        attn_mod,
        "unified_kv_cache_update",
        lambda k, v, name: calls.append(f"update:{name}") or k.new_empty(0),
    )
    monkeypatch.setattr(
        attn_mod,
        "unified_attention_with_output",
        lambda q, k, v, out, name, **kw: calls.append(f"attn:{name}"),
    )

    for layer in (layer1_ro, layer2_rw):
        layer.use_direct_call = True

    q = torch.empty(2, 4 * 64)
    k = torch.empty(2, 64)
    v = torch.empty(2, 64)

    layer1_ro(q, k, v)
    assert calls == ["attn:layers.1.self_attn.attn"]

    calls.clear()
    layer2_rw(q, k, v)
    assert calls == [
        "update:layers.2.self_attn.attn",
        "attn:layers.2.self_attn.attn",
    ]


@pytest.mark.skipif(_NEEDS_CUDA, reason="needs CUDA")
def test_mistral5_model_aux_hidden_states_pre_and_post_norm(
    monkeypatch: pytest.MonkeyPatch,
):
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.models.mistral.mistral5.nvidia import model as m5_model_mod

    monkeypatch.setattr(
        m5_model_mod,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True, world_size=1),
    )

    class _DummyWideBlock(nn.Module):
        def __init__(self, hidden_size: int, delta: float) -> None:
            super().__init__()
            self.input_layernorm = RMSNorm(hidden_size, eps=1e-5)
            self.attention_wide_residual = WideResidualConnection(3, 0.1)
            with torch.no_grad():
                self.attention_wide_residual.read_logit.fill_(0.2 * (delta + 1))
                self.attention_wide_residual.write_logit.fill_(0.1 * (delta + 1))
                self.attention_wide_residual.retention_logit.fill_(1.0)
            self.delta = delta
            self.next_wide_reads = None

        def forward(
            self,
            positions,
            residual_streams,
            block_input=None,
            *,
            sp_residual=False,
        ):
            del positions, block_input, sp_residual
            update = torch.full(
                (residual_streams.shape[0], self.input_layernorm.weight.shape[0]),
                self.delta,
                dtype=residual_streams.dtype,
                device=residual_streams.device,
            )
            if self.next_wide_reads is None:
                return (
                    self.attention_wide_residual.write(residual_streams, update),
                    None,
                )
            return self.attention_wide_residual.write_and_read(
                residual_streams, update, None, self.next_wide_reads()
            )

    torch.manual_seed(0)
    hidden_size = 16
    device = torch.device("cuda")
    model = Mistral5Model.__new__(Mistral5Model)
    nn.Module.__init__(model)
    model.aux_hidden_state_layers = ()
    model.num_residual_streams = 3
    model.residual_in_fp32 = False
    model.sp_residual = None
    model.start_layer, model.end_layer = 0, 2
    with (
        set_default_torch_dtype(torch.bfloat16),
        torch.device(device),
        set_current_vllm_config(VllmConfig()),
    ):
        model.layers = nn.ModuleList(
            [_DummyWideBlock(hidden_size, 1.5), _DummyWideBlock(hidden_size, -0.5)]
        )
        model.wide_residual_readout = WideResidualReadout(3)
        with torch.no_grad():
            model.wide_residual_readout.read_logit.copy_(torch.tensor([0.3, -0.2, 0.5]))
        model.norm = RMSNorm(hidden_size, eps=1e-5)
        with torch.no_grad():
            model.norm.weight.copy_(torch.linspace(0.5, 1.5, hidden_size))
    model.layers[1].next_wide_reads = lambda: (
        WideRead(model.wide_residual_readout, model.norm),
    )

    wrapper = Mistral5ForCausalLM.__new__(Mistral5ForCausalLM)
    nn.Module.__init__(wrapper)
    wrapper.model = model
    assert supports_eagle3(wrapper)
    assert isinstance(model, EagleModelMixin)

    embeds = torch.randn(3, hidden_size, dtype=torch.bfloat16, device=device)
    positions = torch.arange(3, dtype=torch.int64, device=device)

    # Without aux layers: returns post-norm tensor only
    with torch.no_grad():
        plain_out = model(None, positions, inputs_embeds=embeds)
    assert isinstance(plain_out, torch.Tensor)

    # Capture layer 0, layer 1, and final pre-norm readout (layer 2 == end_layer)
    wrapper.set_aux_hidden_state_layers((0, 1, 2))
    with torch.no_grad():
        out, aux = model(None, positions, inputs_embeds=embeds)

    torch.testing.assert_close(out, plain_out)
    assert len(aux) == 3

    # Manually trace residual streams to verify exact pre-attention_norm & pre-norm taps
    s0 = embeds.repeat(1, 3)
    expected_aux0 = model.layers[0].attention_wide_residual.read(s0)
    s1 = model.layers[0].attention_wide_residual.write(
        s0, torch.full_like(embeds, 1.5)
    )
    expected_aux1 = model.layers[1].attention_wide_residual.read(s1)
    s2 = model.layers[1].attention_wide_residual.write(
        s1, torch.full_like(embeds, -0.5)
    )
    expected_aux2 = model.wide_residual_readout.read(s2)
    expected_post = model.wide_residual_readout.read_normed(s2, model.norm)

    torch.testing.assert_close(aux[0], expected_aux0, atol=1e-2, rtol=3e-2)
    torch.testing.assert_close(aux[1], expected_aux1, atol=1e-2, rtol=3e-2)
    torch.testing.assert_close(aux[2], expected_aux2, atol=1e-2, rtol=3e-2)
    torch.testing.assert_close(out, expected_post, atol=1e-2, rtol=3e-2)
    assert not torch.allclose(aux[2], out)

    # Verify sp_residual branch captures and all-gathers pre-norm aux hidden states
    class _FakeSPResidual:
        def applies(self, n: int) -> bool:
            return n > 0

        def active(self):
            from contextlib import nullcontext

            return nullcontext()

    model.sp_residual = _FakeSPResidual()  # type: ignore[assignment]
    monkeypatch.setattr(m5_model_mod, "sp_shard", lambda x: x[:2])
    monkeypatch.setattr(
        m5_model_mod,
        "sp_residual_ops",
        lambda n: (lambda x: torch.cat([x, x], dim=0)[:n], lambda x: x),
    )
    with torch.no_grad():
        sp_out, sp_aux = model(None, positions, inputs_embeds=embeds)
    assert sp_out.shape == out.shape
    assert [t.shape for t in sp_aux] == [t.shape for t in aux]
    # First 2 tokens (on shard 0) match the non-SP pre-norm captures identically.
    for sp_t, ref_t in zip(sp_aux, aux, strict=True):
        torch.testing.assert_close(sp_t[:2], ref_t[:2])


@pytest.mark.skipif(_NEEDS_CUDA, reason="needs CUDA")
def test_mistral5_sparse_mqa_topk_snapshot_under_torch_compile():
    device = torch.device("cuda")
    snapshot = torch.full((16, 8), -1, dtype=torch.int32, device=device)
    buf = torch.full((16, 8), -1, dtype=torch.int32, device=device)

    @support_torch_compile
    class _SnapshotModule(nn.Module):
        def __init__(self, topk_buf: torch.Tensor, snap: torch.Tensor) -> None:
            super().__init__()
            self.topk_indices_buffer = topk_buf
            self.topk_snapshot = snap

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            num_tokens = x.shape[0]
            self.topk_indices_buffer[:num_tokens].copy_(
                torch.arange(num_tokens * 8, dtype=torch.int32, device=x.device).view(
                    num_tokens, 8
                )
            )
            torch.ops.vllm.mistral5_copy_topk_snapshot(
                self.topk_indices_buffer, self.topk_snapshot, num_tokens
            )
            return x + 1

    vllm_config = VllmConfig(
        device_config=DeviceConfig(device="cuda"),
        compilation_config=CompilationConfig(mode=1),
    )
    with set_current_vllm_config(vllm_config):
        mod = _SnapshotModule(buf, snapshot)
        for n in (3, 5):
            x = torch.zeros(n, 4, dtype=torch.bfloat16, device=device)
            with set_forward_context(None, vllm_config, num_tokens=n):
                out = mod(x)
            assert out.shape == (n, 4)
            expected = torch.arange(n * 8, dtype=torch.int32, device=device).view(n, 8)
            torch.testing.assert_close(snapshot[:n], expected)


@pytest.fixture
def dist_init():
    import os
    import tempfile

    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )

    fd, temp_file = tempfile.mkstemp()
    os.close(fd)
    try:
        with set_current_vllm_config(VllmConfig()):
            init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method=f"file://{temp_file}",
                local_rank=0,
                backend=current_platform.dist_backend,
            )
            initialize_model_parallel(1, 1)
            yield
        destroy_model_parallel()
        destroy_distributed_environment()
    finally:
        if os.path.exists(temp_file):
            os.unlink(temp_file)


@pytest.mark.skipif(_NEEDS_CUDA, reason="needs CUDA")
def test_mistral5_dfly_model_load_flat_angelspec_weights(
    tmp_path: Path, dist_init
):
    del dist_init
    from vllm.v1.worker.workspace import init_workspace_manager

    vllm_config = _make_vllm_config(tmp_path, cache_dtype="bfloat16")
    device = torch.device("cuda")
    init_workspace_manager(device)
    with set_default_torch_dtype(torch.bfloat16), torch.device(device):
        with set_current_vllm_config(vllm_config):
            _target = Mistral5ForCausalLM(vllm_config=vllm_config, prefix="")
        draft_vllm_cfg = VllmConfig(
            model_config=vllm_config.speculative_config.draft_model_config,
            cache_config=vllm_config.cache_config,
            parallel_config=vllm_config.parallel_config,
            scheduler_config=vllm_config.scheduler_config,
            device_config=vllm_config.device_config,
            load_config=vllm_config.load_config,
            compilation_config=vllm_config.compilation_config,
            speculative_config=vllm_config.speculative_config,
        )
        with set_current_vllm_config(draft_vllm_cfg):
            draft = Mistral5DFlyForCausalLM(
                vllm_config=draft_vllm_cfg, prefix="dfly"
            )

    assert draft.logits_processor.head_dtype == torch.float32
    assert draft.get_draft_kv_cache_layer_names() == [
        "dfly.model.layers.0.self_attn.attn",
        "dfly.model.layers.1.self_attn.attn",
    ]

    torch.manual_seed(42)
    h, inter, vocab = 256, 512, 1024
    flat_state: dict[str, torch.Tensor] = {
        "embed_tokens.weight": torch.randn(vocab, h, dtype=torch.bfloat16),
        "final_norm.weight": torch.randn(h, dtype=torch.bfloat16),
        "mtp_fusion.enorm.weight": torch.randn(h, dtype=torch.bfloat16),
        "mtp_fusion.hnorm.weight": torch.randn(h, dtype=torch.bfloat16),
        "mtp_fusion.eh_proj.weight": torch.randn(h, 2 * h, dtype=torch.bfloat16),
        "mtp_fusion.gate": torch.randn(h, dtype=torch.bfloat16),
        "hidden_correction.hidden_norm.weight": torch.randn(h, dtype=torch.bfloat16),
        "hidden_correction.embed_norm.weight": torch.randn(h, dtype=torch.bfloat16),
        "hidden_correction.gate_proj.weight": torch.randn(
            h, 2 * h, dtype=torch.bfloat16
        ),
        "hidden_correction.up_proj.weight": torch.randn(
            h, 2 * h, dtype=torch.bfloat16
        ),
        "hidden_correction.down_proj.weight": torch.randn(h, h, dtype=torch.bfloat16),
        "confidence_head.proj.weight": torch.randn(1, h, dtype=torch.bfloat16),
        "confidence_head.proj.bias": torch.randn(1, dtype=torch.bfloat16),
    }
    for i in range(2):
        flat_state.update(
            {
                f"layers.{i}.input_layernorm.weight": torch.randn(
                    h, dtype=torch.bfloat16
                ),
                f"layers.{i}.post_attention_layernorm.weight": torch.randn(
                    h, dtype=torch.bfloat16
                ),
                f"layers.{i}.self_attn.q_proj.weight": torch.randn(
                    16 * 256, h, dtype=torch.bfloat16
                ),
                f"layers.{i}.self_attn.k_proj.weight": torch.randn(
                    256, h, dtype=torch.bfloat16
                ),
                f"layers.{i}.self_attn.v_proj.weight": torch.randn(
                    256, h, dtype=torch.bfloat16
                ),
                f"layers.{i}.self_attn.o_proj.weight": torch.randn(
                    h, 16 * 256, dtype=torch.bfloat16
                ),
                f"layers.{i}.mlp.gate_proj.weight": torch.randn(
                    inter, h, dtype=torch.bfloat16
                ),
                f"layers.{i}.mlp.up_proj.weight": torch.randn(
                    inter, h, dtype=torch.bfloat16
                ),
                f"layers.{i}.mlp.down_proj.weight": torch.randn(
                    h, inter, dtype=torch.bfloat16
                ),
            }
        )

    loaded = draft.load_weights(flat_state.items())
    assert draft.has_own_embed_tokens is True
    assert len(loaded) > 0

    torch.testing.assert_close(
        draft.model.norm.weight.cpu(), flat_state["final_norm.weight"]
    )
    torch.testing.assert_close(
        draft.model.hidden_correction.gate_up_proj.weight.cpu(),
        torch.cat(
            [
                flat_state["hidden_correction.gate_proj.weight"],
                flat_state["hidden_correction.up_proj.weight"],
            ],
            dim=0,
        ),
    )
    for i in range(2):
        torch.testing.assert_close(
            draft.model.layers[i].self_attn.qkv_proj.weight.cpu(),
            torch.cat(
                [
                    flat_state[f"layers.{i}.self_attn.q_proj.weight"],
                    flat_state[f"layers.{i}.self_attn.k_proj.weight"],
                    flat_state[f"layers.{i}.self_attn.v_proj.weight"],
                ],
                dim=0,
            ),
        )
        torch.testing.assert_close(
            draft.model.layers[i].mlp.gate_up_proj.weight.cpu(),
            torch.cat(
                [
                    flat_state[f"layers.{i}.mlp.gate_proj.weight"],
                    flat_state[f"layers.{i}.mlp.up_proj.weight"],
                ],
                dim=0,
            ),
        )

    with pytest.raises(ValueError, match="Unexpected DFly weight"):
        draft.load_weights([("bogus.weight", torch.empty(1, dtype=torch.bfloat16))])

    partial = {k: v for k, v in flat_state.items() if k != "final_norm.weight"}
    with pytest.raises(ValueError, match="Missing required DFly weights"):
        draft.load_weights(partial.items())

    # FP32 weights targeting BF16 parameters are cast automatically
    fp32_state = dict(flat_state)
    fp32_norm = torch.randn(h, dtype=torch.float32)
    fp32_state["final_norm.weight"] = fp32_norm
    draft.load_weights(fp32_state.items())
    torch.testing.assert_close(
        draft.model.norm.weight.cpu(), fp32_norm.to(torch.bfloat16)
    )

    # Non-FP32 mismatched dtypes (e.g. float16) still raise ValueError
    fp16_state = dict(flat_state)
    fp16_state["final_norm.weight"] = torch.randn(h, dtype=torch.float16)
    with pytest.raises(ValueError, match="requires torch.bfloat16"):
        draft.load_weights(fp16_state.items())


@pytest.mark.skipif(_NEEDS_CUDA, reason="needs CUDA")
@pytest.mark.parametrize("cache_dtype", ["bfloat16", "fp8_ds_mla"])
def test_mistral5_dfly_speculator_propose_with_kv_reuse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dist_init,
    cache_dtype: str,
):
    del dist_init
    from vllm.v1.attention.backends.utils import (
        get_supported_kv_cache_layouts,
        resolve_kv_cache_layout,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    device = torch.device("cuda")
    init_workspace_manager(device)
    vllm_config = _make_vllm_config(
        tmp_path,
        cache_dtype=cache_dtype,
        num_speculative_tokens=3,
        enable_adaptive_verification=True,
    )

    with set_default_torch_dtype(torch.bfloat16), torch.device(device):
        with set_current_vllm_config(vllm_config):
            target = Mistral5ForCausalLM(vllm_config=vllm_config, prefix="")
        # Initialize non-NaN dummy weights
        for p in target.parameters():
            if p.dtype.is_floating_point:
                nn.init.normal_(p, std=0.02)

        speculator = Mistral5DFlySpeculator(vllm_config, device)
        draft_cfg = speculator.attn_vllm_config
        assert (
            draft_cfg.attention_config.sparse_mla_prefill_workspace_factor is not None
        )
        assert draft_cfg.model_config.hf_text_config.dsa_fp8_kv_cache_scale_floor == 0.0
        assert draft_cfg.quant_config is None
        assert draft_cfg.parallel_config.enable_expert_parallel is False
        assert draft_cfg.parallel_config.is_moe_model is False

        # Avoid disk load: return a fresh dummy-initialized Mistral5DFlyForCausalLM
        def _build_dummy_draft(*, vllm_config, model_config, load_config, prefix):
            del model_config, load_config
            with set_current_vllm_config(vllm_config):
                d = Mistral5DFlyForCausalLM(vllm_config=vllm_config, prefix=prefix)
            for p in d.parameters():
                if p.dtype.is_floating_point:
                    nn.init.normal_(p, std=0.02)
            d.has_own_embed_tokens = False
            d.model.embed_tokens = None
            return d

        from vllm.models.mistral.mistral5.nvidia import dfly_speculator as ds_mod

        monkeypatch.setattr(ds_mod, "get_model", _build_dummy_draft)
        speculator.load_model(target)
        assert isinstance(speculator.reuse, Mistral5DFlyTargetReuse)
        assert speculator.use_confidence_head is True
        assert speculator.use_acceptance_estimator is False

    # Build KV cache config (shared groups across target & draft) and allocate caches
    layer_configs = get_kv_cache_layer_configs(vllm_config)
    backends = [
        m.get_attn_backend()
        for m in vllm_config.compilation_config.static_forward_context.values()
        if hasattr(m, "get_attn_backend")
    ]
    layout_names = [layout.name for layout in get_supported_kv_cache_layouts(backends)]
    resolve_kv_cache_layout(vllm_config, [layout_names], layer_configs.values())
    builder = get_kv_cache_config_builder(vllm_config)
    kv_cache_groups = get_kv_cache_groups_from_builder(
        builder, vllm_config, layer_configs
    )
    kv_cache_config = builder.get_kv_cache_config_from_groups(
        vllm_config, kv_cache_groups, num_blocks=8
    )

    target_attn_groups, _, kernel_block_sizes = init_attn_backend(
        kv_cache_config,
        vllm_config,
        device,
        active_layer_names=set(vllm_config.compilation_config.static_forward_context)
        - speculator.draft_attn_layer_names,
    )
    init_kv_cache(
        vllm_config.compilation_config.static_forward_context,
        kv_cache_config,
        device,
        kernel_block_sizes,
        vllm_config,
        attn_groups=[g for gs in target_attn_groups for g in gs],
    )
    speculator.reuse.validate_groups(kv_cache_config)
    speculator.reuse.validate_storage()

    # Verify target and draft layers point to the exact same KV cache buffer
    for src, dst in speculator.reuse.layer_pairs:
        assert src.attn.kv_cache.data_ptr() == dst.attn.kv_cache.data_ptr()

    # Set up ModelState, BlockTables, InputBuffers, and speculator attention
    input_buffers = InputBuffers(max_num_reqs=8, max_num_tokens=128, device=device)
    block_tables = BlockTables(
        block_sizes=kernel_block_sizes,
        max_num_reqs=8,
        max_num_batched_tokens=128,
        max_num_blocks_per_group=[8] * len(kv_cache_config.kv_cache_groups),
        device=device,
        cp_size=1,
        cp_rank=0,
        cp_interleave=1,
    )
    model_state = init_model_state(vllm_config, target, None, device)
    speculator.set_attn(
        model_state,
        kv_cache_config,
        block_tables,
        input_buffers,
        target_attn_groups,
        kernel_block_sizes,
    )
    speculator.init_cudagraph_manager(CUDAGraphMode.NONE)

    # Populate block table for 1 active request with 4 context tokens at positions 0..3
    num_reqs = 1
    ctx_len = 4
    for gid in range(len(block_tables.input_block_tables)):
        block_tables.input_block_tables[gid][0, 0] = 1

    positions = torch.arange(ctx_len, dtype=torch.int64, device=device)
    input_ids = torch.tensor([10, 20, 30, 40], dtype=torch.int32, device=device)
    slot_map = torch.arange(64, 64 + ctx_len, dtype=torch.int64, device=device)
    block_tables.slot_mappings[:, :ctx_len].copy_(slot_map)
    input_buffers.positions[:ctx_len].copy_(positions)
    input_buffers.input_ids[:ctx_len].copy_(input_ids)
    input_buffers.seq_lens[0] = ctx_len
    input_buffers.query_start_loc[0] = 0
    input_buffers.query_start_loc[1] = ctx_len

    batch = InputBatch(
        req_ids=["req-0"],
        num_reqs=num_reqs,
        num_reqs_after_padding=num_reqs,
        idx_mapping=torch.tensor([0], dtype=torch.int32, device=device),
        idx_mapping_np=np.array([0], dtype=np.int32),
        expanded_idx_mapping=torch.tensor([0], dtype=torch.int32, device=device),
        expanded_local_pos=torch.tensor([0], dtype=torch.int32, device=device),
        num_scheduled_tokens=np.array([ctx_len], dtype=np.int32),
        num_tokens=ctx_len,
        num_tokens_after_padding=ctx_len,
        num_draft_tokens=0,
        num_draft_tokens_per_req=None,
        query_start_loc=input_buffers.query_start_loc[:2],
        query_start_loc_np=np.array([0, ctx_len], dtype=np.int32),
        seq_lens=input_buffers.seq_lens[:1],
        seq_lens_cpu_upper_bound=torch.tensor([ctx_len], dtype=torch.int32),
        dcp_local_seq_lens=None,
        num_computed_tokens_np=np.array([0], dtype=np.int32),
        prefill_len_np=np.array([ctx_len], dtype=np.int32),
        num_computed_prefill_tokens_np=np.array([0], dtype=np.int32),
        is_prefilling_np=np.array([True], dtype=bool),
        has_prefill=True,
        decode_graph_eligible=False,
        input_ids=input_ids,
        positions=positions,
        is_padding=torch.zeros(ctx_len, dtype=torch.bool, device=device),
        logits_indices=torch.tensor([ctx_len - 1], dtype=torch.int64, device=device),
        cu_num_logits=torch.tensor([0, 1], dtype=torch.int32, device=device),
        cu_num_logits_np=np.array([0, 1], dtype=np.int32),
        has_structured_output_reqs=False,
        prompt_lens=None,
    )

    target_attn_meta = model_state.prepare_attn(
        batch,
        CUDAGraphMode.NONE,
        tuple(bt[:1] for bt in block_tables.input_block_tables),
        block_tables.slot_mappings[:, :ctx_len],
        target_attn_groups,
        kv_cache_config,
    )
    target_slot_mappings = build_slot_mappings_by_layer(
        block_tables.slot_mappings[:, :ctx_len], kv_cache_config
    )

    with torch.inference_mode(), set_forward_context(
        target_attn_meta,
        vllm_config,
        num_tokens=ctx_len,
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
        slot_mapping=target_slot_mappings,
        is_padding=batch.is_padding,
    ):
        last_hidden_states = target(input_ids=input_ids, positions=positions)

    # Target snapshot at sparse layers [1, 3] was recorded
    assert (speculator.reuse.snapshots[:, :ctx_len, 0] >= 0).all()

    last_sampled = torch.zeros((8, 4), dtype=torch.int64, device=device)
    last_sampled[0, 0] = 77
    next_prefill_tokens = torch.zeros((1, 8), dtype=torch.int64, device=device)
    temperature = torch.zeros(8, dtype=torch.float32, device=device)
    seeds = torch.zeros(8, dtype=torch.int64, device=device)

    captured_target_hidden: list[torch.Tensor] = []
    norm_calls = 0

    h1 = speculator.model.model.mtp_fusion.register_forward_hook(
        lambda _mod, args, _out: captured_target_hidden.append(args[1].detach().clone())
    )
    h2 = target.model.norm.register_forward_hook(
        lambda _mod, _args, _out: _inc_norm()
    )

    def _inc_norm() -> None:
        nonlocal norm_calls
        norm_calls += 1

    try:
        draft_tokens = speculator.propose(
            input_batch=batch,
            attn_metadata=target_attn_meta,
            slot_mappings=target_slot_mappings,
            last_hidden_states=last_hidden_states,
            aux_hidden_states=None,
            num_sampled=torch.tensor([1], dtype=torch.int32, device=device),
            num_rejected=torch.tensor([0], dtype=torch.int32, device=device),
            last_sampled=last_sampled,
            next_prefill_tokens=next_prefill_tokens,
            temperature=temperature,
            seeds=seeds,
        )
    finally:
        h1.remove()
        h2.remove()
    assert draft_tokens.shape == (1, 3)
    assert ((draft_tokens >= 0) & (draft_tokens < 1024)).all()
    assert norm_calls == 0
    assert len(captured_target_hidden) == 1
    torch.testing.assert_close(
        captured_target_hidden[0][0], last_hidden_states[ctx_len - 1]
    )
    probs = speculator.draft_token_confidence_probs[0]
    assert ((probs > 0.0) & (probs < 1.0)).all()
    # Verify draft layers wrote KV for query slots 4..7 into block 1 of shared cache
    for src, _ in speculator.reuse.layer_pairs:
        written = src.attn.kv_cache[1, 0, ctx_len : ctx_len + 4]
        assert written.abs().sum().item() > 0

    # Verify inactive request (num_sampled == 0) emits -1 draft tokens
    inactive_drafts = speculator.propose(
        input_batch=batch,
        attn_metadata=target_attn_meta,
        slot_mappings=target_slot_mappings,
        last_hidden_states=last_hidden_states,
        aux_hidden_states=None,
        num_sampled=torch.tensor([0], dtype=torch.int32, device=device),
        num_rejected=torch.tensor([0], dtype=torch.int32, device=device),
        last_sampled=last_sampled,
        next_prefill_tokens=next_prefill_tokens,
        temperature=temperature,
        seeds=seeds,
    )
    assert torch.equal(
        inactive_drafts, torch.full((1, 3), -1, dtype=torch.int32, device=device)
    )

    # Verify update_max_model_len keeps _draft_vllm_config in sync and shutdown
    # clears topk_snapshot hooks on target attention layers.
    speculator.update_max_model_len(128)
    assert speculator.attn_vllm_config.model_config.max_model_len == 128
    assert speculator.max_model_len_gpu.item() == 128
    speculator.shutdown()
    for attn in speculator.reuse.index_layers.values():
        assert attn.topk_snapshot is None


@pytest.mark.skipif(_NEEDS_CUDA, reason="needs CUDA")
@pytest.mark.parametrize("d", [128, 3072])
def test_fused_dual_rmsnorm_cat_parity(d: int):
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.models.mistral.mistral5.nvidia.dfly import fused_dual_rmsnorm_cat

    torch.manual_seed(7 + d)
    device = torch.device("cuda")
    with set_current_vllm_config(VllmConfig()):
        norm_x = RMSNorm(d, eps=1e-5).to(device=device, dtype=torch.bfloat16)
        norm_y = RMSNorm(d, eps=1e-5).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        norm_x.weight.copy_(torch.randn(d, device=device, dtype=torch.bfloat16))
        norm_y.weight.copy_(torch.randn(d, device=device, dtype=torch.bfloat16))

    # Strided x (like blocks[:, 0]) and mixed-dtype y (fp32 target_hidden)
    blocks = torch.randn(3, 8, d, device=device, dtype=torch.bfloat16)
    x = blocks[:, 0]
    y = torch.randn(3, d, device=device, dtype=torch.float32)

    out = fused_dual_rmsnorm_cat(x, y, norm_x, norm_y)
    ref = torch.cat((norm_x(x), norm_y(y.to(x.dtype))), dim=-1)
    assert out.shape == (3, 2 * d)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)

    # Empty batch (m=0)
    x0 = torch.empty(0, d, device=device, dtype=torch.bfloat16)
    y0 = torch.empty(0, d, device=device, dtype=torch.float32)
    out0 = fused_dual_rmsnorm_cat(x0, y0, norm_x, norm_y)
    assert out0.shape == (0, 2 * d)
    assert out0.dtype == torch.bfloat16


def test_fused_dual_rmsnorm_cat_cpu_fallback():
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.models.mistral.mistral5.nvidia.dfly import fused_dual_rmsnorm_cat

    torch.manual_seed(7)
    d = 128
    with set_current_vllm_config(VllmConfig()):
        norm_x = RMSNorm(d, eps=1e-5).to(torch.bfloat16)
        norm_y = RMSNorm(d, eps=1e-5).to(torch.bfloat16)
    with torch.no_grad():
        norm_x.weight.copy_(torch.randn(d, dtype=torch.bfloat16))
        norm_y.weight.copy_(torch.randn(d, dtype=torch.bfloat16))

    blocks = torch.randn(3, 8, d, dtype=torch.bfloat16)
    x = blocks[:, 0]
    y = torch.randn(3, d, dtype=torch.float32)

    out = fused_dual_rmsnorm_cat(x, y, norm_x, norm_y)
    ref = torch.cat((norm_x(x), norm_y(y.to(x.dtype))), dim=-1)
    assert out.shape == (3, 2 * d)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


def test_resolve_dfly_env_overrides(monkeypatch: pytest.MonkeyPatch):
    from vllm.models.mistral.mistral5.nvidia.dfly import (
        _resolve_dfly_lm_head_dtype_override,
    )
    from vllm.models.mistral.mistral5.nvidia.dfly_speculator import (
        _resolve_dfly_hc_topk,
    )

    monkeypatch.delenv("VLLM_DFLY_LM_HEAD_DTYPE", raising=False)
    assert _resolve_dfly_lm_head_dtype_override() is None

    for raw, expected in (
        ("", None),
        ("bf16", torch.bfloat16),
        ("bfloat16", torch.bfloat16),
        ("FP32", torch.float32),
        ("float32", torch.float32),
    ):
        monkeypatch.setenv("VLLM_DFLY_LM_HEAD_DTYPE", raw)
        assert _resolve_dfly_lm_head_dtype_override() is expected

    monkeypatch.setenv("VLLM_DFLY_LM_HEAD_DTYPE", "fp16")
    with pytest.raises(ValueError, match="Invalid VLLM_DFLY_LM_HEAD_DTYPE"):
        _resolve_dfly_lm_head_dtype_override()

    monkeypatch.delenv("VLLM_DFLY_HC_TOPK", raising=False)
    assert _resolve_dfly_hc_topk(SimpleNamespace(hidden_correction_topk=0)) == 0
    assert _resolve_dfly_hc_topk(SimpleNamespace(hidden_correction_topk=32)) == 32
    with pytest.raises(ValueError, match="hidden_correction_topk must be >= 0"):
        _resolve_dfly_hc_topk(SimpleNamespace(hidden_correction_topk=-1))


@pytest.mark.parametrize(
    "device_str",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(_NEEDS_CUDA, reason="needs CUDA"),
        ),
    ],
)
@pytest.mark.parametrize("num_steps", [2, 6, 7])
@pytest.mark.parametrize("sample_from_anchor", [False, True])
@pytest.mark.parametrize("head_dtype", [torch.float32, torch.bfloat16])
def test_mistral5_dfly_parallel_kxk_matches_sequential(
    device_str: str,
    num_steps: int,
    sample_from_anchor: bool,
    head_dtype: torch.dtype,
):
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.models.mistral.mistral5.nvidia.dfly import (
        Mistral5DFlyConfidenceHead,
        Mistral5DFlyForCausalLM,
        fused_dual_rmsnorm_cat,
    )
    from vllm.models.mistral.mistral5.nvidia.dfly_speculator import (
        Mistral5DFlyQueryModel,
    )

    torch.manual_seed(123 + num_steps + int(sample_from_anchor))
    device = torch.device(device_str)
    batch = 3
    vocab = 96
    d = 32
    qw = num_steps if sample_from_anchor else num_steps + 1

    class _FakeLMHead(nn.Module):
        def __init__(self, weight: torch.Tensor) -> None:
            super().__init__()
            self.weight = nn.Parameter(weight, requires_grad=False)
            self.tp_size = 1
            self.shard_indices = SimpleNamespace(
                org_vocab_start_index=0,
                org_vocab_end_index=weight.shape[0],
                num_org_vocab_padding=0,
            )
            self.quant_method = UnquantizedLinearMethod()

    class _FakeFusion(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(d, d, bias=False).to(
                device=device, dtype=torch.bfloat16
            )

        def forward(
            self, blocks: torch.Tensor, target_hidden: torch.Tensor
        ) -> torch.Tensor:
            # Mutate blocks[:, 0] in-place (just like Mistral5DFlyFusion slot0)
            delta = 0.1 * self.proj(target_hidden.to(blocks.dtype))
            blocks[:, 0] = blocks[:, 0] + delta
            return blocks

    class _FakeHC(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_norm = RMSNorm(d, eps=1e-5).to(
                device=device, dtype=torch.bfloat16
            )
            self.embed_norm = RMSNorm(d, eps=1e-5).to(
                device=device, dtype=torch.bfloat16
            )
            self.proj = nn.Linear(2 * d, d, bias=False).to(
                device=device, dtype=torch.bfloat16
            )
            with torch.no_grad():
                self.proj.weight.mul_(0.05)

        def forward(
            self, hidden: torch.Tensor, previous_embed: torch.Tensor
        ) -> torch.Tensor:
            cat = fused_dual_rmsnorm_cat(
                hidden, previous_embed, self.hidden_norm, self.embed_norm
            )
            return hidden + self.proj(cat)

    class _FakeBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab, d).to(
                device=device, dtype=torch.bfloat16
            )
            self.mtp_fusion = _FakeFusion()
            self.hidden_correction = _FakeHC()
            self.confidence_head = Mistral5DFlyConfidenceHead(d).to(
                device=device, dtype=torch.bfloat16
            )
            self.norm = RMSNorm(d, eps=1e-5).to(device=device, dtype=torch.bfloat16)
            self.proj = nn.Linear(d, d, bias=False).to(
                device=device, dtype=torch.bfloat16
            )
            self.query_width = qw
            self.sample_from_anchor = sample_from_anchor

        def forward(self, input_ids, positions, inputs_embeds):
            del input_ids, positions
            return self.proj(inputs_embeds)

    draft = Mistral5DFlyForCausalLM.__new__(Mistral5DFlyForCausalLM)
    nn.Module.__init__(draft)
    draft.config = SimpleNamespace(vocab_size=vocab, hidden_size=d)
    with set_current_vllm_config(VllmConfig()):
        draft.model = _FakeBackbone()
        draft.lm_head = _FakeLMHead(
            torch.randn(vocab, d, device=device, dtype=torch.bfloat16)
        )
        draft.logits_processor = LogitsProcessor(vocab)
    draft.logits_processor.head_dtype = head_dtype

    input_ids = torch.randint(0, vocab, (batch * qw,), dtype=torch.int32, device=device)
    positions = torch.arange(batch * qw, dtype=torch.int64, device=device)
    target_hidden = torch.randn(batch, d, dtype=torch.bfloat16, device=device)
    active = torch.tensor([True, True, False], dtype=torch.bool, device=device)

    seq_tokens = torch.zeros(batch, num_steps, dtype=torch.int64, device=device)
    seq_conf = torch.zeros(batch, num_steps, dtype=torch.float32, device=device)

    def _seq_sample(step, sample_in, *, slot_hidden=None, logits_as_input=False):
        del logits_as_input
        seq_conf[:batch, step] = draft.compute_confidence(slot_hidden)
        return draft.compute_logits(sample_in).argmax(dim=-1)

    qm_seq = Mistral5DFlyQueryModel(
        draft,
        seq_tokens,
        _seq_sample,
        num_steps,
        hc_topk=0,
        allow_parallel_kxk=False,
        use_confidence_head=True,
        confidence_probs=seq_conf,
    )

    kxk_tokens = torch.zeros(batch, num_steps, dtype=torch.int64, device=device)
    kxk_conf = torch.zeros(batch, num_steps, dtype=torch.float32, device=device)
    # Use K = vocab - 1 to cover virtually full vocab while exercising KxK path
    qm_kxk = Mistral5DFlyQueryModel(
        draft,
        kxk_tokens,
        _seq_sample,
        num_steps,
        hc_topk=vocab - 1,
        allow_parallel_kxk=True,
        use_confidence_head=True,
        confidence_probs=kxk_conf,
    )
    assert qm_kxk._effective_kxk() == vocab - 1

    with torch.no_grad():
        out_seq = qm_seq(input_ids, positions, target_hidden, active).clone()
        out_kxk = qm_kxk(input_ids, positions, target_hidden, active).clone()

    assert torch.equal(
        out_kxk[2], torch.full((num_steps,), -1, dtype=torch.int64, device=device)
    )
    if head_dtype == torch.float32:
        assert torch.equal(out_kxk, out_seq)
        torch.testing.assert_close(kxk_conf, seq_conf, atol=1e-4, rtol=1e-4)
    else:
        # In bf16, two distinct tokens can quantize to the exact same top logit,
        # in which case topk vs argmax may break the tie differently. Verify
        # every mismatch is an exact bf16 logit tie at step 0, and exact match
        # whenever no tie occurred.
        if not torch.equal(out_kxk, out_seq):
            emb = draft.embed_input_ids(input_ids).view(batch, qw, d)
            anc = emb[:, 0].clone()
            emb = draft.model.mtp_fusion(emb, target_hidden)
            hid = draft(input_ids, positions, emb.reshape(-1, d)).view(batch, qw, d)
            slot_off = 0 if sample_from_anchor else 1
            c0 = draft.apply_hidden_correction_with_embeds(hid[:, slot_off], anc)
            l0 = draft.compute_logits(c0)
            for b in range(batch):
                if active[b] and out_kxk[b, 0] != out_seq[b, 0]:
                    assert l0[b, out_kxk[b, 0]] == l0[b, out_seq[b, 0]]
            assert torch.equal(out_kxk[:, 1:], out_seq[:, 1:])


def test_mistral5_sparse_mqa_adaptive_verification_support(tmp_path: Path):
    from vllm.models.mistral.mistral5.nvidia.sparse_mqa import (
        MistralSparseMQABackend,
        SparseMQAMetadataBuilder,
    )

    assert MistralSparseMQABackend.supports_device_cpu_query_lens_mismatch() is True
    vllm_config = _make_vllm_config(
        tmp_path,
        num_speculative_tokens=6,
        enable_adaptive_verification=True,
    )
    assert (
        SparseMQAMetadataBuilder.get_varlen_cudagraph_max_query_len(vllm_config, None)
        == 7
    )
    assert (
        vllm_config.speculative_config.speculator_config.adaptive_verification_uses_draft_logits
        is False
    )


@pytest.mark.skipif(_NEEDS_CUDA, reason="needs CUDA")
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("decay_lower_bound", [None, -2.0])
@pytest.mark.parametrize("use_num_accepted", [True, False])
@pytest.mark.parametrize("heads_cfg", [(4, 4), (2, 4)])
def test_mistral5_varlen_gdp_decode_matches_fla(
    state_dtype: torch.dtype,
    decay_lower_bound: float | None,
    use_num_accepted: bool,
    heads_cfg: tuple[int, int],
):
    from vllm.models.mistral.mistral5.nvidia.gdp import (
        compute_log_decay,
        gated_delta_net_decode,
    )
    from vllm.models.mistral.mistral5.nvidia.gdp_varlen_decode import (
        varlen_gated_delta_net_decode,
    )

    torch.manual_seed(17)
    device = torch.device("cuda")
    h_k, h_v = heads_cfg
    hk, hv, u, slots = 128, 64, 3, 32
    num_tokens = 8

    q = torch.randn(num_tokens, h_k, hk, dtype=torch.bfloat16, device=device)
    k = torch.randn(num_tokens, h_k, u, hk, dtype=torch.bfloat16, device=device)
    v = torch.randn(num_tokens, h_v, u, hv, dtype=torch.bfloat16, device=device)
    # Strided decay and beta_logits matching w_decay_beta split layout in gdp.py
    decay_beta = torch.randn(
        num_tokens, h_v * (1 + u), dtype=torch.bfloat16, device=device
    )
    decay, beta_flat = decay_beta.split([h_v, h_v * u], dim=-1)
    beta_logits = beta_flat.unflatten(-1, (h_v, u))
    assert not decay.is_contiguous() and not beta_logits.is_contiguous()

    a_log = torch.randn(h_v, dtype=torch.float32, device=device) * 0.5
    dt_bias = torch.randn(h_v, dtype=torch.float32, device=device) * 0.5
    init_state = (
        torch.randn(slots, h_v, hv, hk, dtype=state_dtype, device=device) * 0.1
    )

    # Ragged 8-slot adaptive batch: seq0=5 tokens, seq1=3 tokens, seq2..7=0 tokens
    si = torch.full((8, 8), -1, dtype=torch.int32, device=device)
    si[0, :5] = torch.arange(1, 6, dtype=torch.int32, device=device)
    si[1, :3] = torch.arange(10, 13, dtype=torch.int32, device=device)
    qsl = torch.tensor([0, 5, 8, 8, 8, 8, 8, 8, 8], dtype=torch.int32, device=device)
    acc = (
        torch.tensor([2, 1, 1, 1, 1, 1, 1, 1], dtype=torch.int32, device=device)
        if use_num_accepted
        else None
    )

    s_ref = init_state.clone()
    g_ref = compute_log_decay(a_log, decay, dt_bias, decay_lower_bound)
    o_ref = gated_delta_net_decode(
        q, k, v, g_ref, beta_logits.float().sigmoid(), s_ref, si, qsl, acc
    )

    s_tri = init_state.clone()
    o_tri = torch.full_like(o_ref, float("nan"))
    varlen_gated_delta_net_decode(
        q,
        k,
        v,
        decay,
        beta_logits,
        a_log,
        dt_bias,
        decay_lower_bound,
        s_tri,
        si,
        qsl,
        acc,
        o_tri,
    )

    atol = 2e-2 if state_dtype == torch.bfloat16 else 1e-3
    rtol = 2e-2 if state_dtype == torch.bfloat16 else 1e-3
    s_atol = 2e-2 if state_dtype == torch.bfloat16 else 1e-4
    torch.testing.assert_close(o_tri, o_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(s_tri, s_ref, atol=s_atol, rtol=rtol)


@pytest.mark.skipif(_NEEDS_CUDA, reason="needs CUDA")
@pytest.mark.parametrize("tail_mode", ["empty", "null", "valid"])
def test_mistral5_varlen_gdp_decode_null_slot_and_padding_zeroing(
    tail_mode: str,
):
    from vllm.models.mistral.mistral5.nvidia.gdp_varlen_decode import (
        varlen_gated_delta_net_decode,
    )
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

    torch.manual_seed(23)
    device = torch.device("cuda")
    h_k, h_v, hk, hv, u, slots = 2, 4, 128, 64, 2, 16
    num_tokens = 12

    q = torch.randn(num_tokens, h_k, hk, dtype=torch.bfloat16, device=device)
    k = torch.randn(num_tokens, h_k, u, hk, dtype=torch.bfloat16, device=device)
    v = torch.randn(num_tokens, h_v, u, hv, dtype=torch.bfloat16, device=device)
    decay = torch.randn(num_tokens, h_v, dtype=torch.bfloat16, device=device)
    beta_logits = torch.randn(num_tokens, h_v, u, dtype=torch.bfloat16, device=device)
    a_log = torch.randn(h_v, dtype=torch.float32, device=device) * 0.5
    dt_bias = torch.randn(h_v, dtype=torch.float32, device=device) * 0.5
    ssm_state = torch.randn(slots, h_v, hv, hk, dtype=torch.float32, device=device)
    null_state_before = ssm_state[NULL_BLOCK_ID].clone()

    # seq0: valid [0, 3), seq1: NULL_BLOCK_ID [3, 5), seq2: -1 slot [5, 7)
    # Trailing CUDA-graph padding tokens follow qsl[-1] < num_tokens == 12
    if tail_mode == "empty":
        num_seqs = 4
        qsl = torch.tensor([0, 3, 5, 7, 7], dtype=torch.int32, device=device)
        acc = torch.tensor([99, 1, 0, 1], dtype=torch.int32, device=device)
    elif tail_mode == "null":
        num_seqs = 3
        qsl = torch.tensor([0, 3, 5, 7], dtype=torch.int32, device=device)
        acc = torch.tensor([99, 1, 0], dtype=torch.int32, device=device)
    else:
        num_seqs = 4
        qsl = torch.tensor([0, 3, 5, 7, 9], dtype=torch.int32, device=device)
        acc = torch.tensor([99, 1, 0, 2], dtype=torch.int32, device=device)

    si = torch.full((num_seqs, 4), -1, dtype=torch.int32, device=device)
    si[0, :4] = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=device)
    si[1, :2] = NULL_BLOCK_ID
    # seq2 stays -1 (negative slot)
    if tail_mode == "valid":
        si[3, :2] = torch.tensor([6, 7], dtype=torch.int32, device=device)

    out = torch.full(
        (num_tokens, h_v, hv), float("nan"), dtype=torch.bfloat16, device=device
    )
    varlen_gated_delta_net_decode(
        q, k, v, decay, beta_logits, a_log, dt_bias, -2.0, ssm_state, si, qsl, acc, out
    )

    # Valid seq0 produces finite non-zero output (and acc=99 clamped to col 3)
    assert torch.isfinite(out[:3]).all()
    assert out[:3].abs().sum().item() > 0
    # NULL_BLOCK_ID seq1 and negative-slot seq2 are zeroed
    assert torch.equal(out[3:7], torch.zeros_like(out[3:7]))
    if tail_mode == "valid":
        assert torch.isfinite(out[7:9]).all()
        assert out[7:9].abs().sum().item() > 0
        assert torch.equal(out[9:], torch.zeros_like(out[9:]))
    else:
        assert torch.equal(out[7:], torch.zeros_like(out[7:]))
    # NULL_BLOCK_ID state row was not modified
    torch.testing.assert_close(ssm_state[NULL_BLOCK_ID], null_state_before)


def test_mistral5_dfly_compute_kxk_hc_logits_tp_sharded(
    monkeypatch: pytest.MonkeyPatch,
):
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.models.mistral.mistral5.nvidia import dfly as dfly_mod
    from vllm.models.mistral.mistral5.nvidia.dfly import Mistral5DFlyForCausalLM

    torch.manual_seed(99)
    batch, num_steps, k, d, vocab = 2, 6, 8, 32, 64
    full_w = torch.randn(vocab, d, dtype=torch.bfloat16)
    corr_step1 = torch.randn(batch, 1, d, dtype=torch.bfloat16)
    corr_rest = torch.randn(batch, num_steps - 2, k, d, dtype=torch.bfloat16)
    cand_next = torch.randint(0, vocab, (batch, num_steps - 1, k), dtype=torch.int64)

    # Reference single-rank computation
    ref_w = full_w[cand_next].float()  # [B, N-1, K, D]
    ref_l1 = torch.bmm(corr_step1.float(), ref_w[:, 0].transpose(1, 2)).squeeze(1)
    ref_lr = torch.bmm(
        corr_rest.float().reshape(batch * (num_steps - 2), k, d),
        ref_w[:, 1:].reshape(batch * (num_steps - 2), k, d).transpose(1, 2),
    ).view(batch, num_steps - 2, k, k)

    # Simulate TP=2 sharding: run rank 0 and rank 1 locally and sum their partials
    partials: list[tuple[torch.Tensor, torch.Tensor]] = []
    monkeypatch.setattr(dfly_mod, "tensor_model_parallel_all_reduce", lambda x: x)
    half = vocab // 2
    for rank in (0, 1):
        draft = Mistral5DFlyForCausalLM.__new__(Mistral5DFlyForCausalLM)
        nn.Module.__init__(draft)
        draft.lm_head = SimpleNamespace(
            weight=full_w[rank * half : (rank + 1) * half],
            bias=None,
            tp_size=2,
            shard_indices=SimpleNamespace(
                org_vocab_start_index=rank * half,
                org_vocab_end_index=(rank + 1) * half,
                num_org_vocab_padding=0,
            ),
        )
        with set_current_vllm_config(VllmConfig()):
            draft.logits_processor = LogitsProcessor(vocab)
        draft.logits_processor.head_dtype = torch.float32
        l1_r, lr_r = draft.compute_kxk_hc_logits(corr_step1, corr_rest, cand_next)
        assert lr_r is not None
        partials.append((l1_r, lr_r))

    l1_sum = partials[0][0] + partials[1][0]
    lr_sum = partials[0][1] + partials[1][1]
    torch.testing.assert_close(l1_sum, ref_l1, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(lr_sum, ref_lr, atol=1e-4, rtol=1e-4)
