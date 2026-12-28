# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DFly2 draft model and target sparse-MQA reuse for Mistral 5."""

import os
from collections.abc import Iterable, Iterator
from copy import deepcopy

import torch
from torch import nn
from transformers import PreTrainedConfig

from vllm.config import VllmConfig, get_layers_from_vllm_config
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    maybe_prefix,
)
from vllm.models.hy_v4.common.dfly_inputs import build_dfly_reuse_indices
from vllm.models.mistral.mistral5.dfly_config import Mistral5DFlySpeculatorConfig
from vllm.models.mistral.mistral5.nvidia.sparse_mqa import MistralSparseMQAAttention
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.math_utils import round_up
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.worker.utils import customize_attention_spec

if HAS_TRITON:

    @triton.jit
    def _fused_dual_rmsnorm_cat_kernel(
        x_ptr,
        y_ptr,
        wx_ptr,
        wy_ptr,
        out_ptr,
        stride_xm,
        stride_ym,
        stride_om,
        eps,
        D: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        half = tl.program_id(1)
        cols = tl.arange(0, BLOCK_SIZE).to(tl.int64)
        mask = cols < D
        if half == 0:
            v = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0)
            w = tl.load(wx_ptr + cols, mask=mask, other=0.0)
            out_offset = row * stride_om + cols
        else:
            v = tl.load(y_ptr + row * stride_ym + cols, mask=mask, other=0.0)
            v = v.to(out_ptr.dtype.element_ty)
            w = tl.load(wy_ptr + cols, mask=mask, other=0.0)
            out_offset = row * stride_om + D + cols
        v_f32 = v.to(tl.float32)
        var = tl.sum(v_f32 * v_f32, axis=0) / D
        inv_rms = tl.rsqrt(var + eps)
        res = (v_f32 * inv_rms) * w.to(tl.float32)
        tl.store(out_ptr + out_offset, res.to(out_ptr.dtype.element_ty), mask=mask)


def fused_dual_rmsnorm_cat(
    x: torch.Tensor,
    y: torch.Tensor,
    norm_x: RMSNorm,
    norm_y: RMSNorm,
) -> torch.Tensor:
    """Compute cat(norm_x(x), norm_y(y.to(x.dtype)), dim=-1) in a single kernel."""
    d = x.shape[-1]
    if (
        not x.is_cuda
        or not y.is_cuda
        or not HAS_TRITON
        or x.shape != y.shape
        or d > 8192
        or norm_x.weight is None
        or norm_y.weight is None
        or norm_x.variance_epsilon != norm_y.variance_epsilon
    ):
        return torch.cat((norm_x(x), norm_y(y.to(x.dtype))), dim=-1)

    orig_shape = x.shape[:-1]
    x2 = x if x.ndim == 2 else x.reshape(-1, d)
    y2 = y if y.ndim == 2 else y.reshape(-1, d)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    if y2.stride(-1) != 1:
        y2 = y2.contiguous()
    m = x2.shape[0]
    out = torch.empty((m, 2 * d), dtype=x2.dtype, device=x2.device)
    if m == 0:
        return out.view(*orig_shape, 2 * d)
    block_size = triton.next_power_of_2(d)
    num_warps = 8 if block_size >= 2048 else 4
    _fused_dual_rmsnorm_cat_kernel[(m, 2)](
        x2,
        y2,
        norm_x.weight,
        norm_y.weight,
        out,
        x2.stride(0),
        y2.stride(0),
        out.stride(0),
        float(norm_x.variance_epsilon),
        D=d,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return out.view(*orig_shape, 2 * d)


def _resolve_dfly_lm_head_dtype_override() -> torch.dtype | None:
    raw = os.environ.get("VLLM_DFLY_LM_HEAD_DTYPE", "").strip().lower()
    if not raw:
        return None
    if raw in ("bf16", "bfloat16"):
        return torch.bfloat16
    if raw in ("fp32", "float32"):
        return torch.float32
    raise ValueError(
        f"Invalid VLLM_DFLY_LM_HEAD_DTYPE={raw!r}; "
        "expected one of 'bf16', 'bfloat16', 'fp32', 'float32'"
    )


def target_kv_layer_names(
    vllm_config: VllmConfig, target_kv_layers: list[int]
) -> list[str]:
    """Target SparseMQA Attention layer names whose KV storage draft layers share."""
    target_layers = get_layers_from_vllm_config(vllm_config, Attention)
    names = []
    for index in target_kv_layers:
        suffix = f".layers.{index}.self_attn.attn"
        matches = [name for name in target_layers if name.endswith(suffix)]
        if len(matches) != 1:
            raise ValueError(
                f"DFly target KV layer {index} must exist on the last pipeline "
                f"stage (matched {matches})"
            )
        names.append(matches[0])
    return names


class Mistral5DFlyTargetReuse:
    """Attaches top-k snapshots and validates shared sparse-MQA KV storage."""

    def __init__(
        self,
        target: nn.Module,
        draft: "Mistral5DFlyForCausalLM",
        vllm_config: VllmConfig,
    ) -> None:
        config = draft.config
        if vllm_config.cache_config.cache_dtype not in (
            "auto",
            "bfloat16",
            "fp8_ds_mla",
        ):
            raise ValueError("Mistral5 DFly requires BF16 or fp8_ds_mla KV cache")
        language_model = (
            target.get_language_model()
            if hasattr(target, "get_language_model")
            else target
        )
        target_layers = language_model.model.layers
        self.index_layers: dict[int, MistralSparseMQAAttention] = {}
        self.layer_pairs: list[
            tuple[MistralSparseMQAAttention, MistralSparseMQAAttention]
        ] = []
        self.aliases: dict[str, str] = {}
        self.draft = draft
        self.config = config

        def target_attention(index: int) -> MistralSparseMQAAttention:
            if isinstance(target_layers[index], PPMissingLayer):
                raise ValueError(
                    f"DFly target layer {index} must be on the last pipeline stage"
                )
            attn = target_layers[index].self_attn
            if not isinstance(attn, MistralSparseMQAAttention):
                raise ValueError(
                    f"DFly target layer {index} is not MistralSparseMQAAttention"
                )
            return attn

        for index in config.target_index_layer:
            attn = target_attention(index)
            if attn.indexer is None or attn.topk_indices_buffer is None:
                raise ValueError(
                    f"DFly target index layer {index} must run its own indexer"
                )
            if attn.topk_indices_buffer.shape[-1] != config.target_index_topk:
                raise ValueError(
                    f"DFly target index layer {index} has incompatible top-k width"
                )
            self.index_layers[index] = attn

        for layer, index in zip(draft.model.layers, config.target_kv_layers):
            source, dest = target_attention(index), layer.self_attn
            if (
                source.num_heads != dest.num_heads
                or source.num_kv_heads != dest.num_kv_heads
                or source.head_dim != dest.head_dim
                or source.v_head_dim != dest.v_head_dim
            ):
                raise ValueError(
                    f"DFly target KV layer {index} has incompatible attention geometry"
                )
            storage_specs: list[AttentionSpec] = []
            for attn in (source, dest):
                kv_cfg = attn.attn.get_kv_cache_config(vllm_config)
                if kv_cfg is None or not isinstance(kv_cfg.spec, AttentionSpec):
                    raise ValueError(
                        "Mistral5 DFly requires AttentionSpec KV cache specs"
                    )
                customized_spec = customize_attention_spec(
                    attn.attn.get_attn_backend(), kv_cfg.spec, attn.attn.layer_name
                )
                if not isinstance(customized_spec, AttentionSpec):
                    raise ValueError(
                        "Mistral5 DFly backend must preserve the AttentionSpec"
                    )
                storage_specs.append(customized_spec)
            if storage_specs[0] != storage_specs[1]:
                raise ValueError(
                    f"DFly target KV layer {index} has incompatible cache spec"
                )
            self.layer_pairs.append((source, dest))
            self.aliases[dest.attn.layer_name] = source.attn.layer_name

        if len(set(self.aliases.values())) != len(self.aliases):
            raise ValueError("DFly needs a distinct target KV layer per draft layer")

        index_layer_ids = list(self.index_layers)
        first = next(iter(self.index_layers.values())).topk_indices_buffer
        assert first is not None
        self.snapshots = torch.full(
            (len(index_layer_ids), *first.shape),
            -1,
            dtype=first.dtype,
            device=first.device,
        )
        for slot, index in enumerate(index_layer_ids):
            self.index_layers[index].topk_snapshot = self.snapshots[slot]
        self.layer_snapshot_slots = torch.tensor(
            [index_layer_ids.index(i) for i in config.target_index_layer],
            dtype=torch.int32,
            device=first.device,
        )

    def validate_groups(self, config: KVCacheConfig) -> None:
        groups = {
            name: i
            for i, group in enumerate(config.kv_cache_groups)
            for name in group.layer_names
        }
        for draft, target in self.aliases.items():
            if draft not in groups or groups[draft] != groups.get(target):
                raise ValueError(
                    f"DFly alias {draft} and {target} must share a KV group"
                )

    def validate_storage(self) -> None:
        for source, dest in self.layer_pairs:
            a, b = source.attn.kv_cache, dest.attn.kv_cache
            if (
                a.numel() == 0
                or a.data_ptr() != b.data_ptr()
                or a.shape != b.shape
                or a.stride() != b.stride()
                or a.dtype != b.dtype
            ):
                raise ValueError(
                    "DFly query and target KV must alias the same local layout"
                )

    def update_indices(
        self,
        active: torch.Tensor,
        source_rows: torch.Tensor,
        anchors: torch.Tensor,
        padded_batch: int,
    ) -> None:
        build_dfly_reuse_indices(
            self.draft.model.topk_indices,
            self.snapshots,
            self.layer_snapshot_slots,
            active,
            source_rows,
            anchors,
            self.config.target_index_topk,
            getattr(self.config, "context_local_window", None) or 0,
            self.draft.model.query_width,
            padded_batch,
        )


class Mistral5DFlyFusion(nn.Module):
    """MTP input fusion matching AngelSpec's `MTPFusion`."""

    def __init__(
        self,
        config: PreTrainedConfig,
        prefix: str,
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__()
        d = config.hidden_size
        self.mode = getattr(config, "mtp_fusion", "slot0")
        self.enorm = RMSNorm(d, eps=config.rms_norm_eps)
        self.hnorm = RMSNorm(d, eps=config.rms_norm_eps)
        self.eh_proj = ReplicatedLinear(
            2 * d,
            d,
            bias=False,
            prefix=f"{prefix}.eh_proj",
            quant_config=quant_config,
        )
        self.gate = nn.Parameter(torch.empty(d), requires_grad=False)
        self.mask_gate: nn.Parameter | None = (
            nn.Parameter(torch.empty(d), requires_grad=False)
            if self.mode == "broadcast"
            else None
        )
        self.gate1: nn.Parameter | None = (
            nn.Parameter(torch.empty(d), requires_grad=False)
            if self.mode == "fuse012"
            else None
        )
        self.gate2: nn.Parameter | None = (
            nn.Parameter(torch.empty(d), requires_grad=False)
            if self.mode == "fuse012"
            else None
        )

    def forward(
        self, blocks: torch.Tensor, target_hidden: torch.Tensor
    ) -> torch.Tensor:
        if blocks.ndim == 2:
            fused, _ = self.eh_proj(
                fused_dual_rmsnorm_cat(blocks, target_hidden, self.enorm, self.hnorm)
            )
            return blocks + self.gate.to(fused.dtype) * fused
        anchors = blocks[:, 0]
        fused, _ = self.eh_proj(
            fused_dual_rmsnorm_cat(anchors, target_hidden, self.enorm, self.hnorm)
        )
        if self.mode == "slot0":
            blocks[:, 0] = anchors + self.gate.to(fused.dtype) * fused
        elif self.mode == "slot1":
            if blocks.shape[1] > 1:
                blocks[:, 1] = blocks[:, 1] + self.gate.to(fused.dtype) * fused
        elif self.mode == "broadcast":
            blocks[:, 0] = anchors + self.gate.to(fused.dtype) * fused
            if self.mask_gate is not None and blocks.shape[1] > 1:
                blocks[:, 1:] = blocks[:, 1:] + self.mask_gate.to(
                    fused.dtype
                ) * fused.unsqueeze(1)
        elif self.mode == "fuse012":
            blocks[:, 0] = anchors + self.gate.to(fused.dtype) * fused
            if self.gate1 is not None and blocks.shape[1] > 1:
                blocks[:, 1] = blocks[:, 1] + self.gate1.to(fused.dtype) * fused
            if self.gate2 is not None and blocks.shape[1] > 2:
                blocks[:, 2] = blocks[:, 2] + self.gate2.to(fused.dtype) * fused
        return blocks


class Mistral5DFlyHiddenCorrection(nn.Module):
    """TreeFlash hidden-states correction head."""

    def __init__(
        self,
        config: PreTrainedConfig,
        prefix: str,
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__()
        d = config.hidden_size
        intermediate = (
            getattr(config, "hidden_correction_intermediate_size", None) or d
        )
        self.hidden_norm = RMSNorm(d, eps=config.rms_norm_eps)
        self.embed_norm = RMSNorm(d, eps=config.rms_norm_eps)
        self.gate_up_proj = MergedColumnParallelLinear(
            2 * d,
            [intermediate, intermediate],
            bias=False,
            prefix=f"{prefix}.gate_up_proj",
            quant_config=quant_config,
        )
        self.act = SiluAndMul()
        self.down_proj = RowParallelLinear(
            intermediate,
            d,
            bias=False,
            prefix=f"{prefix}.down_proj",
            quant_config=quant_config,
        )

    def forward(
        self, hidden: torch.Tensor, previous_embed: torch.Tensor
    ) -> torch.Tensor:
        combined = fused_dual_rmsnorm_cat(
            hidden, previous_embed, self.hidden_norm, self.embed_norm
        )
        gate_up, _ = self.gate_up_proj(combined)
        delta, _ = self.down_proj(self.act(gate_up))
        return hidden + delta


class Mistral5DFlyConfidenceHead(nn.Module):
    """Per-position acceptance predictor."""

    def __init__(self, input_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(input_size, 1)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.proj(hidden.to(self.proj.weight.dtype)).squeeze(-1).float()


class Mistral5DFlyMLP(nn.Module):
    """SwiGLU dense FFN matching `DFlashMLP`."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str = "silu",
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if hidden_act != "silu":
            raise ValueError(f"Mistral5 DFly MLP requires silu, got {hidden_act!r}")
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size, intermediate_size],
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.act_fn = SiluAndMul()
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


class Mistral5DFlyDecoderLayer(nn.Module):
    """DFly2 decoder block using Mistral 5's SparseMQA (writable shared KV)."""

    def __init__(
        self,
        config: PreTrainedConfig,
        vllm_config: VllmConfig,
        *,
        topk_indices_buffer: torch.Tensor,
        kv_sharing_target_layer_name: str,
        prefix: str,
    ) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = MistralSparseMQAAttention(
            vllm_config=vllm_config,
            config=config,
            has_indexer=False,
            topk_indices_buffer=topk_indices_buffer,
            prefix=f"{prefix}.self_attn",
            kv_sharing_target_layer_name=kv_sharing_target_layer_name,
            writes_shared_kv_cache=True,
        )
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.mlp = Mistral5DFlyMLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=getattr(config, "hidden_act", "silu"),
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.mlp",
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(hidden_states)
        hidden_states, residual = self.post_attention_layernorm(
            hidden_states, residual
        )
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class Mistral5DFlyModel(nn.Module):
    """Mistral 5 DFly2 draft backbone."""

    def __init__(self, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        spec = vllm_config.speculative_config
        assert spec is not None
        config = deepcopy(spec.draft_model_config.hf_config)
        if config.model_type != "dfly2":
            raise ValueError(
                f"Expected a dfly2 configuration, got {config.model_type!r}"
            )
        self.config = config
        self._vllm_config = vllm_config
        self.quant_config = vllm_config.quant_config
        self.sample_from_anchor = bool(getattr(config, "sample_from_anchor", False))
        self.query_width = (
            spec.num_speculative_tokens
            if self.sample_from_anchor
            else spec.num_speculative_tokens + 1
        )
        local_window = getattr(config, "context_local_window", None) or 0
        self.reuse_topk_width = round_up(
            int(config.target_index_topk) + int(local_window) + self.query_width,
            128,
        )
        self.embed_tokens: VocabParallelEmbedding | None = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )
        max_rows = vllm_config.scheduler_config.max_num_batched_tokens
        self.register_buffer(
            "topk_indices",
            torch.full(
                (config.num_hidden_layers, max_rows, self.reuse_topk_width),
                -1,
                dtype=torch.int32,
            ),
            persistent=False,
        )
        kv_targets = target_kv_layer_names(vllm_config, config.target_kv_layers)
        self.layers = nn.ModuleList(
            [
                Mistral5DFlyDecoderLayer(
                    config,
                    vllm_config,
                    topk_indices_buffer=self.topk_indices[i],
                    kv_sharing_target_layer_name=kv_targets[i],
                    prefix=maybe_prefix(prefix, f"layers.{i}"),
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mtp_fusion = Mistral5DFlyFusion(
            config,
            maybe_prefix(prefix, "mtp_fusion"),
            quant_config=self.quant_config,
        )
        self.hidden_correction: Mistral5DFlyHiddenCorrection | None = (
            Mistral5DFlyHiddenCorrection(
                config,
                maybe_prefix(prefix, "hidden_correction"),
                quant_config=self.quant_config,
            )
            if getattr(config, "enable_hidden_correction", True)
            else None
        )
        self.confidence_head: Mistral5DFlyConfidenceHead | None = (
            Mistral5DFlyConfidenceHead(config.hidden_size)
            if bool(getattr(config, "enable_confidence_head", False))
            else None
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del positions
        if inputs_embeds is None:
            assert self.embed_tokens is not None, "DFly embedding is not bound"
            inputs_embeds = self.embed_tokens(input_ids.clamp_min(0))
        hidden = inputs_embeds
        residual: torch.Tensor | None = None
        for layer in self.layers:
            hidden, residual = layer(hidden, residual)
        if residual is not None:
            hidden, _ = self.norm(hidden, residual)
        else:
            hidden = self.norm(hidden)
        return hidden


class Mistral5DFlyForCausalLM(nn.Module):
    """Standalone HF DFly2 draft model for Mistral 5."""

    speculator_config_class = Mistral5DFlySpeculatorConfig
    checkpoint_prefix = ""
    fall_back_to_pt_during_load = False
    allow_patterns_overrides = ["*.safetensors"]
    has_own_lm_head = False
    draft_id_to_target_id = None
    packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
    }
    _weight_mapper = WeightsMapper(
        orig_to_new_stacked={
            ".gate_proj.": (".gate_up_proj.", 0),
            ".up_proj.": (".gate_up_proj.", 1),
            ".q_proj.": (".qkv_proj.", "q"),
            ".k_proj.": (".qkv_proj.", "k"),
            ".v_proj.": (".qkv_proj.", "v"),
        }
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        if not current_platform.is_cuda():
            raise NotImplementedError("Mistral5 DFly currently requires NVIDIA CUDA")
        self.model = Mistral5DFlyModel(vllm_config, maybe_prefix(prefix, "model"))
        self.config = self.model.config
        self.has_own_embed_tokens = False
        self.has_own_lm_head = bool(getattr(self.config, "has_own_lm_head", False))
        self.lm_head: ParallelLMHead | None = None
        if self.has_own_lm_head:
            self.lm_head = ParallelLMHead(
                self.config.vocab_size,
                self.config.hidden_size,
                quant_config=self.model.quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        self.logits_processor = LogitsProcessor(self.config.vocab_size)
        self.logits_processor.use_all_gather = True
        head_dtype_override = _resolve_dfly_lm_head_dtype_override()
        if head_dtype_override is not None:
            self.logits_processor.head_dtype = head_dtype_override
        elif getattr(self.config, "dfly_enable_lm_head_fp32", None) is True or (
            getattr(self.config, "head_dtype", None) == "float32"
        ):
            self.logits_processor.head_dtype = torch.float32

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        if self.checkpoint_prefix and not name.startswith(self.checkpoint_prefix):
            return True
        local = name.removeprefix(self.checkpoint_prefix)
        if self.model.confidence_head is None and local.startswith("confidence_head."):
            return True
        return not self.has_own_lm_head and local.startswith("lm_head.")

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        assert self.model.embed_tokens is not None, "DFly embedding is not bound"
        return self.model.embed_tokens(input_ids.clamp_min(0))

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, inputs_embeds)

    def apply_hidden_correction(
        self, hidden: torch.Tensor, previous_ids: torch.Tensor
    ) -> torch.Tensor:
        if self.model.hidden_correction is None:
            return hidden
        return self.model.hidden_correction(hidden, self.embed_input_ids(previous_ids))

    def apply_hidden_correction_with_embeds(
        self, hidden: torch.Tensor, previous_embeds: torch.Tensor
    ) -> torch.Tensor:
        if self.model.hidden_correction is None:
            return hidden
        return self.model.hidden_correction(hidden, previous_embeds)

    def compute_confidence(self, head_hidden: torch.Tensor) -> torch.Tensor:
        assert self.model.confidence_head is not None
        return torch.sigmoid(self.model.confidence_head(head_hidden))

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.lm_head is None:
            raise RuntimeError(
                "DFly requires the target LM head before computing logits"
            )
        return self.logits_processor(self.lm_head, hidden_states)

    def get_top_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.lm_head is None:
            raise RuntimeError(
                "DFly requires the target LM head before computing logits"
            )
        return self.logits_processor.get_top_tokens(self.lm_head, hidden_states)

    def get_top_k_tokens(
        self, hidden_states: torch.Tensor, k: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.lm_head is None:
            raise RuntimeError(
                "DFly requires the target LM head before computing logits"
            )
        return self.logits_processor.get_top_k_tokens(self.lm_head, hidden_states, k)

    def compute_kxk_hc_logits(
        self,
        corr_step1: torch.Tensor,
        corr_rest: torch.Tensor | None,
        cand_next: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute K-vocab logits for parallelized KxK hidden correction.

        Each TP rank gathers only the local rows of `lm_head.weight` it owns,
        computes local masked dot products for step 1 (`[B, K]`) and steps
        `2..N-1` (`[B, N-2, K, K]`), and all-reduces only the tiny logits
        tensor (`O(B * (K + (N-2)*K^2))`) instead of full weights or full vocab.
        """
        if self.lm_head is None:
            raise RuntimeError(
                "DFly requires the target LM head before computing logits"
            )
        lm_head = self.lm_head
        v_start = lm_head.shard_indices.org_vocab_start_index
        v_end = lm_head.shard_indices.org_vocab_end_index
        owned = (cand_next >= v_start) & (cand_next < v_end)
        local_idx = torch.where(owned, cand_next - v_start, 0)

        use_fp32 = self.logits_processor.head_dtype == torch.float32
        bias = getattr(lm_head, "bias", None)

        w0 = lm_head.weight[local_idx[:, 0]]  # [B, K, D]
        if use_fp32:
            w0 = w0.float()
        c1_compute = corr_step1.float() if use_fp32 else corr_step1
        l1 = torch.bmm(c1_compute, w0.transpose(1, 2)).squeeze(1)
        del w0
        if bias is not None:
            b0 = bias[local_idx[:, 0]]
            if use_fp32:
                b0 = b0.float()
            l1 = l1 + b0
        zero = l1.new_zeros(())
        l1 = torch.where(owned[:, 0], l1, zero)

        if corr_rest is not None:
            w_rest = lm_head.weight[local_idx[:, 1:]]  # [B, N-2, K, D]
            if use_fp32:
                w_rest = w_rest.float()
            cr_compute = corr_rest.float() if use_fp32 else corr_rest
            lr = torch.matmul(cr_compute, w_rest.transpose(-1, -2))
            del w_rest
            if bias is not None:
                b_rest = bias[local_idx[:, 1:]]
                if use_fp32:
                    b_rest = b_rest.float()
                lr = lr + b_rest.unsqueeze(2)
            lr = torch.where(owned[:, 1:].unsqueeze(2), lr, zero)
        else:
            lr = None

        if lm_head.tp_size > 1:
            if lr is None:
                l1 = tensor_model_parallel_all_reduce(l1)
            else:
                batch, n_rest, k, _ = lr.shape
                packed = torch.cat((l1, lr.reshape(batch, n_rest * k * k)), dim=-1)
                packed = tensor_model_parallel_all_reduce(packed)
                l1 = packed[:, :k]
                lr = packed[:, k:].view(batch, n_rest, k, k)

        if self.logits_processor.soft_cap is not None:
            cap = self.logits_processor.soft_cap
            l1 = torch.tanh(l1 / cap) * cap
            if lr is not None:
                lr = torch.tanh(lr / cap) * cap
        if self.logits_processor.scale != 1.0:
            scale = self.logits_processor.scale
            l1 = l1 * scale
            if lr is not None:
                lr = lr * scale
        return l1, lr

    def get_draft_kv_cache_layer_names(self) -> list[str]:
        return [layer.self_attn.attn.layer_name for layer in self.model.layers]

    def _required_weights(self) -> dict[str, torch.dtype]:
        required: dict[str, torch.dtype] = {}
        named_params = list(self.model.named_parameters())
        if self.has_own_lm_head and self.lm_head is not None:
            named_params.extend(self.lm_head.named_parameters(prefix="lm_head"))
        for name, param in named_params:
            if ".attn." in name and name.rsplit(".", 1)[-1] in (
                "q_scale",
                "k_scale",
                "v_scale",
                "q_zero_point",
                "k_zero_point",
                "v_zero_point",
            ):
                continue
            dtype = (
                param.dtype
                if param.dtype in (torch.float8_e4m3fn, torch.int32, torch.int64)
                else torch.bfloat16
            )
            if ".gate_up_proj." in name:
                required.update(
                    (name.replace(".gate_up_proj.", part), dtype)
                    for part in (".gate_proj.", ".up_proj.")
                )
            elif ".qkv_proj." in name:
                required.update(
                    (name.replace(".qkv_proj.", part), dtype)
                    for part in (".q_proj.", ".k_proj.", ".v_proj.")
                )
            else:
                required[name] = dtype
        return required

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        required = self._required_weights()
        seen: set[str] = set()

        def checked_weights() -> Iterator[tuple[str, torch.Tensor]]:
            for name, weight in weights:
                if self.is_unused_checkpoint_weight(name):
                    continue
                name = name.removeprefix(self.checkpoint_prefix)
                if name.startswith("final_norm."):
                    name = name.replace("final_norm.", "norm.", 1)
                if name in seen:
                    raise ValueError(f"Duplicate DFly weight {name!r}")
                seen.add(name)
                if name not in required:
                    raise ValueError(
                        f"Unexpected DFly weight {name!r}, shape={tuple(weight.shape)}"
                    )
                if weight.dtype != required[name]:
                    if (
                        weight.dtype == torch.float32
                        and required[name] == torch.bfloat16
                    ):
                        weight = weight.to(torch.bfloat16)
                    else:
                        raise ValueError(
                            f"DFly weight {name} requires {required[name]}, "
                            f"got {weight.dtype}"
                        )
                yield (
                    name if name.startswith("lm_head.") else f"model.{name}",
                    weight,
                )
            missing = required.keys() - seen - {"embed_tokens.weight"}
            if missing:
                raise ValueError(f"Missing required DFly weights: {sorted(missing)}")

        loaded = AutoWeightsLoader(self).load_weights(
            checked_weights(), mapper=self._weight_mapper
        )
        self.has_own_embed_tokens = "embed_tokens.weight" in seen
        if not self.has_own_embed_tokens:
            self.model.embed_tokens = None
        return loaded
