# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DFly2 speculator runner for Mistral 5 (NemoChonk-95B-Nano)."""

import os
from collections.abc import Callable
from copy import copy
from typing import Any, NamedTuple

import torch
from torch import nn

from vllm.config import CUDAGraphMode, VllmConfig
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.logger import init_logger
from vllm.model_executor.model_loader import get_model
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.models.hy_v4.common.dfly_inputs import (
    prepare_dfly_inputs,
    write_dfly_query_slots,
)
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
)
from vllm.v1.worker.gpu.dp_utils import DPSyncState
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.spec_decode.eagle.utils import (
    get_target_lm_head,
    maybe_share_target_embed,
    share_target_lm_head,
)
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.utils import AttentionGroup

from .dfly import (
    Mistral5DFlyForCausalLM,
    Mistral5DFlyTargetReuse,
    _resolve_dfly_lm_head_dtype_override,
)

logger = init_logger(__name__)

_DEFAULT_HC_TOPK = 64
_MAX_KXK_BATCH_SIZE = 64


def _resolve_dfly_hc_topk(config: Any) -> int:
    """Resolve parallel KxK hidden-correction candidate width K (0 = sequential)."""
    raw = os.environ.get("VLLM_DFLY_HC_TOPK")
    if raw is not None and raw.strip() != "":
        val = int(raw.strip())
        if val < 0:
            raise ValueError(f"VLLM_DFLY_HC_TOPK must be >= 0, got {val}")
        return val
    cfg_val = getattr(config, "hidden_correction_topk", None)
    if cfg_val is not None:
        val = int(cfg_val)
        if val < 0:
            raise ValueError(f"hidden_correction_topk must be >= 0, got {val}")
        return val
    return _DEFAULT_HC_TOPK


class Mistral5DFlyProposeInputs(NamedTuple):
    """Target step results and per-request sampling state for DFly2 propose."""

    query_start_loc: torch.Tensor
    positions: torch.Tensor
    idx_mapping: torch.Tensor
    num_sampled: torch.Tensor
    num_rejected: torch.Tensor
    last_sampled: torch.Tensor
    last_hidden_states: torch.Tensor
    temperature: torch.Tensor
    seeds: torch.Tensor


class Mistral5DFlyQueryModel(nn.Module):
    """Fixed-shape DFly2 query computation for Mistral 5."""

    def __init__(
        self,
        model: Mistral5DFlyForCausalLM,
        draft_tokens: torch.Tensor,
        sample_fn: Callable[..., torch.Tensor],
        num_speculative_steps: int,
        *,
        hc_topk: int = _DEFAULT_HC_TOPK,
        allow_parallel_kxk: bool = True,
        use_confidence_head: bool = False,
        confidence_probs: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.query_width = model.model.query_width
        self.sample_from_anchor = model.model.sample_from_anchor
        self.num_speculative_steps = num_speculative_steps
        self.sample_fn = sample_fn
        self.hc_topk = hc_topk
        self.allow_parallel_kxk = allow_parallel_kxk
        self.use_confidence_head = use_confidence_head
        self.register_buffer("draft_tokens", draft_tokens, persistent=False)
        self.register_buffer(
            "_batch_arange",
            torch.arange(
                draft_tokens.shape[0], dtype=torch.int64, device=draft_tokens.device
            ),
            persistent=False,
        )
        self.confidence_probs = confidence_probs

    def _effective_kxk(self, batch: int | None = None) -> int:
        if (
            not self.allow_parallel_kxk
            or self.hc_topk <= 0
            or self.num_speculative_steps < 2
            or self.model.model.hidden_correction is None
            or self.model.lm_head is None
        ):
            return 0
        if batch is not None and batch > _MAX_KXK_BATCH_SIZE:
            return 0
        local_vocab = self.model.lm_head.weight.shape[0]
        k = min(self.hc_topk, local_vocab)
        if k <= 0 or k >= self.model.config.vocab_size:
            return 0
        return k

    def _forward_parallel_kxk(
        self,
        hidden: torch.Tensor,
        anchor_embed: torch.Tensor,
        active: torch.Tensor,
        k: int,
    ) -> torch.Tensor:
        batch = active.shape[0]
        num_steps = self.num_speculative_steps
        slot_offset = 0 if self.sample_from_anchor else 1
        d = hidden.shape[-1]

        # Step 0: exact hidden correction reusing pre-fusion anchor embedding.
        c0 = self.model.apply_hidden_correction_with_embeds(
            hidden[:, slot_offset], anchor_embed
        )

        # ONE batched vocab-parallel top-K over [c0, h[1..N-1]]:
        # single local LM-head GEMM + FlashInfer radix top-K + tiny TP all-gather.
        packed_h = torch.cat(
            (c0.unsqueeze(1), hidden[:, slot_offset + 1 : slot_offset + num_steps]),
            dim=1,
        ).reshape(batch * num_steps, d)
        cand_all, _ = self.model.get_top_k_tokens(packed_h, k)
        cand_all = cand_all.view(batch, num_steps, k)
        tok0 = cand_all[:, 0, 0]
        cand_next = cand_all[:, 1:]  # [B, N-1, K]

        # ONE batched embed + ONE batched hidden_correction across all steps 1..N-1:
        # step 1 conditions on tok0 (1 row/req), steps 2..N-1 condition on the
        # K predecessor candidates from steps 1..N-2 ((N-2)*K rows/req).
        if num_steps == 2:
            prev_ids = tok0.unsqueeze(1)
            h_for_hc = hidden[:, slot_offset + 1 : slot_offset + 2]
        else:
            prev_ids = torch.cat(
                (
                    tok0.unsqueeze(1),
                    cand_next[:, :-1].reshape(batch, (num_steps - 2) * k),
                ),
                dim=1,
            )
            h_rest = (
                hidden[:, slot_offset + 2 : slot_offset + num_steps]
                .unsqueeze(2)
                .expand(batch, num_steps - 2, k, d)
                .reshape(batch, (num_steps - 2) * k, d)
            )
            h_for_hc = torch.cat(
                (hidden[:, slot_offset + 1 : slot_offset + 2], h_rest),
                dim=1,
            )

        prev_embs = self.model.embed_input_ids(prev_ids.reshape(-1))
        corr_all = self.model.apply_hidden_correction_with_embeds(
            h_for_hc.reshape(-1, d), prev_embs
        ).view(batch, -1, d)
        corr_step1 = corr_all[:, 0:1]  # [B, 1, D]
        corr_rest = (
            corr_all[:, 1:].view(batch, num_steps - 2, k, d) if num_steps > 2 else None
        )

        # ONE KxK vocab-only dot product + single tiny logits TP all-reduce.
        logits_step1, logits_rest = self.model.compute_kxk_hc_logits(
            corr_step1, corr_rest, cand_next
        )

        # Tiny K-element chain walk (pure indexing, zero GEMMs, zero TP comms).
        idx = logits_step1.argmax(dim=-1)
        tok1 = cand_next[:, 0].gather(1, idx.unsqueeze(1)).squeeze(1)
        out_toks = [tok0, tok1]
        chosen_hiddens: list[torch.Tensor] | None = (
            [c0, corr_step1.squeeze(1)]
            if self.use_confidence_head and self.confidence_probs is not None
            else None
        )

        if corr_rest is not None:
            assert logits_rest is not None
            batch_idx = self._batch_arange[:batch]
            for s in range(num_steps - 2):
                if chosen_hiddens is not None:
                    chosen_hiddens.append(corr_rest[batch_idx, s, idx])
                idx = logits_rest[batch_idx, s, idx].argmax(dim=-1)
                tok_s = cand_next[:, s + 1].gather(1, idx.unsqueeze(1)).squeeze(1)
                out_toks.append(tok_s)

        if chosen_hiddens is not None and self.confidence_probs is not None:
            stacked_h = torch.stack(chosen_hiddens, dim=1)
            self.confidence_probs[:batch, :num_steps] = self.model.compute_confidence(
                stacked_h.reshape(batch * num_steps, d)
            ).view(batch, num_steps)

        drafted = torch.stack(out_toks, dim=1)
        self.draft_tokens[:batch, :num_steps] = torch.where(
            active.unsqueeze(1), drafted, -1
        )
        return self.draft_tokens[:batch]

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        target_hidden: torch.Tensor,
        active: torch.Tensor,
    ) -> torch.Tensor:
        batch = active.shape[0]
        embeddings = self.model.embed_input_ids(input_ids)
        blocks = embeddings.view(batch, self.query_width, -1)
        # Preserve raw anchor embedding before mtp_fusion mutates blocks[:, 0].
        anchor_embed = blocks[:, 0].clone()
        blocks = self.model.model.mtp_fusion(blocks, target_hidden)
        hidden = self.model(
            input_ids=input_ids,
            positions=positions,
            inputs_embeds=blocks.reshape(embeddings.shape),
        ).view(batch, self.query_width, -1)

        k = self._effective_kxk(batch)
        if k > 0:
            return self._forward_parallel_kxk(hidden, anchor_embed, active, k)

        slot_offset = 0 if self.sample_from_anchor else 1
        previous: torch.Tensor | None = None
        for step in range(self.num_speculative_steps):
            if step == 0:
                corrected = self.model.apply_hidden_correction_with_embeds(
                    hidden[:, slot_offset], anchor_embed
                )
            else:
                assert previous is not None
                corrected = self.model.apply_hidden_correction(
                    hidden[:, step + slot_offset], previous
                )
            previous = self.sample_fn(
                step,
                corrected,
                slot_hidden=corrected,
                logits_as_input=False,
            )
            self.draft_tokens[:batch, step] = torch.where(active, previous, -1)
        return self.draft_tokens[:batch]


class Mistral5DFlySpeculator(DraftModelSpeculator):
    """DFly2 speculator for Mistral 5 SparseMQA targets."""

    can_reuse_target_attn_metadata = False

    def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
        cache_dtype = vllm_config.cache_config.cache_dtype
        if cache_dtype not in ("auto", "bfloat16", "fp8_ds_mla"):
            raise ValueError("Mistral5 DFly requires BF16 or fp8_ds_mla KV cache")
        spec = vllm_config.speculative_config
        assert spec is not None
        draft_cache_dtype = spec.kv_cache_dtype or cache_dtype
        target_dtype = "bfloat16" if cache_dtype == "auto" else cache_dtype
        draft_dtype = "bfloat16" if draft_cache_dtype == "auto" else draft_cache_dtype
        if draft_dtype != target_dtype:
            raise ValueError(
                "Mistral5 DFly draft and target must use the same KV cache dtype; "
                "omit speculative_config.kv_cache_dtype to inherit the target"
            )
        kv_transfer = vllm_config.kv_transfer_config
        if kv_transfer is not None and kv_transfer.kv_connector not in (
            "DecodeBenchConnector",
            "NixlConnector",
            "MooncakeConnector",
        ):
            raise ValueError(
                "DFly supports PD disaggregation only with NixlConnector or "
                "MooncakeConnector"
            )
        if (
            vllm_config.lora_config is not None
            or vllm_config.parallel_config.use_ubatching
        ):
            raise ValueError("DFly does not support LoRA or microbatching")
        super().__init__(vllm_config, device)

        config = super().attn_vllm_config
        config.model_config = copy(self.draft_model_config)
        config.model_config.max_model_len = vllm_config.model_config.max_model_len
        config.parallel_config = copy(vllm_config.parallel_config)
        config.parallel_config.enable_expert_parallel = False
        config.parallel_config.is_moe_model = False
        config.attention_config = copy(config.attention_config)
        if config.attention_config.sparse_mla_prefill_workspace_factor is None:
            config.attention_config.sparse_mla_prefill_workspace_factor = (
                vllm_config.attention_config.sparse_mla_prefill_workspace_factor
            )
        config.compilation_config = copy(config.compilation_config)
        config.cache_config = vllm_config.cache_config
        config.quant_config = None
        self._draft_vllm_config = config

        self.sample_from_anchor = bool(
            getattr(self.draft_model_config.hf_config, "sample_from_anchor", False)
        )
        self.num_query_per_req = (
            self.num_speculative_steps
            if self.sample_from_anchor
            else self.num_speculative_steps + 1
        )
        self.use_confidence_head = False
        self.target_hidden_states = torch.zeros(
            self.max_num_reqs, self.hidden_size, dtype=self.dtype, device=device
        )
        self.active_requests = torch.zeros(
            self.max_num_reqs, dtype=torch.bool, device=device
        )
        self.source_rows = torch.zeros(
            self.max_num_reqs, dtype=torch.int64, device=device
        )
        self.anchors = torch.zeros(self.max_num_reqs, dtype=torch.int64, device=device)
        self._step_cols = torch.arange(
            self.num_speculative_steps, dtype=torch.int32, device=device
        )
        self.query_model: Mistral5DFlyQueryModel | None = None
        self.cudagraph_manager: CudaGraphManager | None = None
        self.reuse: Mistral5DFlyTargetReuse | None = None
        self._storage_validated = False
        self._slot_mappings: torch.Tensor | None = None

    def load_draft_model(
        self, target_model: nn.Module, target_attn_layer_names: set[str]
    ) -> nn.Module:
        del target_attn_layer_names
        config = self._draft_vllm_config
        config.quant_config = None
        draft = get_model(
            vllm_config=config,
            model_config=self.draft_model_config,
            load_config=get_draft_load_config(config),
            prefix="dfly",
        )
        if not isinstance(draft, Mistral5DFlyForCausalLM):
            raise TypeError("Mistral5 DFly speculator requires Mistral5DFlyForCausalLM")
        language_model = (
            target_model.get_language_model()
            if hasattr(target_model, "get_language_model")
            else target_model
        )
        maybe_share_target_embed(draft, draft.model, language_model.model)
        if not draft.has_own_lm_head:
            share_target_lm_head(
                draft,
                get_target_lm_head(target_model, language_model),
                quantization=None,
            )
        head = draft.lm_head
        if head is None or draft.model.embed_tokens is None:
            raise ValueError("DFly requires compatible target embedding and LM head")
        if draft.model.embed_tokens.weight.dtype != self.dtype or (
            not draft.has_own_lm_head and head.weight.dtype != self.dtype
        ):
            raise ValueError("DFly requires BF16 shared embedding and LM head weights")
        head_dtype_override = _resolve_dfly_lm_head_dtype_override()
        if head_dtype_override is not None:
            draft.logits_processor.head_dtype = head_dtype_override
        elif getattr(draft.config, "dfly_enable_lm_head_fp32", False):
            draft.logits_processor.head_dtype = torch.float32
        else:
            draft.logits_processor.head_dtype = self.dtype
        self.use_confidence_head = (
            self.enable_adaptive_verification
            and draft.model.confidence_head is not None
        )
        if self.use_confidence_head:
            self.use_acceptance_estimator = False
        hc_topk = _resolve_dfly_hc_topk(draft.config)
        allow_parallel_kxk = (
            not self.use_draft_logits and not self.use_acceptance_estimator
        )
        self.reuse = Mistral5DFlyTargetReuse(target_model, draft, self.vllm_config)
        self.query_model = Mistral5DFlyQueryModel(
            draft,
            self.draft_tokens,
            self._sample_step,
            self.num_speculative_steps,
            hc_topk=hc_topk,
            allow_parallel_kxk=allow_parallel_kxk,
            use_confidence_head=self.use_confidence_head,
            confidence_probs=self.draft_token_confidence_probs,
        )
        config.model_config.hf_config = draft.config
        config.model_config.hf_text_config = draft.config
        effective_k = self.query_model._effective_kxk()
        logger.info(
            "Mistral5 DFly2: %d layers, N=%d, Q=%d, TP=%d, fusion=%s, "
            "target index/KV=%s/%s, %s writable KV aliases, max length=%d, "
            "draft sampling=%s, lm_head_dtype=%s, hc_kxk=%s",
            len(draft.model.layers),
            self.num_speculative_steps,
            self.num_query_per_req,
            config.parallel_config.tensor_parallel_size,
            getattr(draft.config, "mtp_fusion", "slot0"),
            draft.config.target_index_layer,
            draft.config.target_kv_layers,
            config.cache_config.cache_dtype,
            self.max_model_len,
            self.speculative_config.draft_sample_method,
            draft.logits_processor.head_dtype,
            f"K={effective_k}" if effective_k > 0 else "sequential",
        )
        return draft

    def draft_logits_spec(self, vllm_config: VllmConfig) -> tuple[torch.dtype, float]:
        model = getattr(self, "model", None)
        if model is not None:
            return model.logits_processor.head_dtype or self.dtype, 0.0
        return super().draft_logits_spec(vllm_config)

    @property
    def attn_vllm_config(self) -> VllmConfig:
        return self._draft_vllm_config

    def update_max_model_len(self, max_model_len: int) -> None:
        super().update_max_model_len(max_model_len)
        self._draft_vllm_config.model_config.max_model_len = max_model_len

    def shutdown(self) -> None:
        if self.reuse is not None:
            for attn in self.reuse.index_layers.values():
                attn.topk_snapshot = None
        super().shutdown()

    def set_attn(
        self,
        model_state: ModelState,
        kv_cache_config: KVCacheConfig,
        block_tables: BlockTables,
        target_input_buffers: InputBuffers,
        target_attn_groups: list[list[AttentionGroup]],
        kernel_block_sizes: list[int],
    ) -> None:
        super().set_attn(
            model_state,
            kv_cache_config,
            block_tables,
            target_input_buffers,
            target_attn_groups,
            kernel_block_sizes,
        )
        assert self.reuse is not None
        self.reuse.validate_groups(kv_cache_config)
        self._storage_validated = False
        self._slot_mappings = torch.full(
            (len(kv_cache_config.kv_cache_groups), self.max_num_tokens),
            PAD_SLOT_ID,
            dtype=torch.int64,
            device=self.device,
        )

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        query_width = self.num_query_per_req
        max_reqs = min(self.max_num_reqs, self.max_num_tokens // query_width)
        if cudagraph_mode.decode_mode() == CUDAGraphMode.FULL:
            cg_support = self.attn_cg_support
            if (
                cg_support.min_cg_support.value
                >= AttentionCGSupport.UNIFORM_BATCH.value
            ):
                self.cudagraph_manager = CudaGraphManager(
                    self._draft_vllm_config,
                    self.device,
                    CUDAGraphMode.FULL_DECODE_ONLY,
                    decode_query_lens={query_width: max_reqs},
                )
                logger.info(
                    "Mistral5 DFly CUDA graphs: FULL, %d tokens per request, "
                    "up to %d requests",
                    query_width,
                    max_reqs,
                )
                return
            logger.warning(
                "Mistral5 DFly draft attention (%s) does not support FULL CUDA "
                "graphs; using breakable PIECEWISE graphs.",
                cg_support.min_cg_attn_backend,
            )

        config = copy(self._draft_vllm_config)
        config.compilation_config = copy(config.compilation_config)
        compilation = config.compilation_config
        request_sizes = set(compilation.decode_cudagraph_capture_request_sizes or ())
        request_sizes.update(
            min(cdiv(size, query_width), max_reqs)
            for size in compilation.prefill_cudagraph_capture_token_sizes or ()
        )
        compilation.prefill_cudagraph_capture_token_sizes = sorted(
            n * query_width for n in request_sizes if 0 < n <= max_reqs
        )
        compilation.use_breakable_cudagraph = True
        mode = (
            CUDAGraphMode.NONE
            if cudagraph_mode == CUDAGraphMode.NONE
            else CUDAGraphMode.PIECEWISE
        )
        self.cudagraph_manager = CudaGraphManager(
            config, self.device, mode, decode_query_lens={query_width: max_reqs}
        )
        if mode != CUDAGraphMode.NONE:
            assert self.query_model is not None
            self.cudagraph_manager.init_breakable_cg_runner(self.query_model)

    @torch.inference_mode()
    def capture(self) -> None:
        manager = self.cudagraph_manager
        if manager is None or not manager.needs_capture():
            return
        assert self.reuse is not None
        self.reuse.validate_storage()

        def create_forward_fn(
            desc: BatchExecutionDescriptor,
        ) -> Callable[[CUDAGraphMode], None]:
            count = desc.num_tokens
            batch = count // self.num_query_per_req
            self.block_tables.get_dummy_block_tables(batch)
            self._prepare_query(
                self._dummy_propose_inputs(), 0, batch, write_slots=True
            )
            self.draft_max_seq_len = (
                self.max_model_len
                if desc.cg_mode == CUDAGraphMode.FULL
                else self.num_query_per_req
            )
            metadata, slots = self._query_attention_state(
                desc, torch.zeros(batch, dtype=torch.int32, device="cpu")
            )

            def forward(cg_mode: CUDAGraphMode) -> None:
                self._run_query_model(count, metadata, slots, cg_mode)

            return forward

        manager.capture(
            create_forward_fn, progress_bar_desc="Capturing Mistral5 DFly CUDA graphs"
        )

    def _dummy_propose_inputs(self) -> Mistral5DFlyProposeInputs:
        return Mistral5DFlyProposeInputs(
            query_start_loc=self.input_buffers.query_start_loc,
            positions=self.input_buffers.positions,
            idx_mapping=self.idx_mapping,
            num_sampled=self.source_rows,
            num_rejected=self.source_rows,
            last_sampled=self.draft_tokens,
            last_hidden_states=self.target_hidden_states,
            temperature=self.temperature,
            seeds=self.seeds,
        )

    def _prepare_query(
        self,
        inputs: Mistral5DFlyProposeInputs,
        num_reqs: int,
        padded_batch: int,
        write_slots: bool,
    ) -> None:
        assert self.reuse is not None
        prepare_dfly_inputs(
            input_ids=self.input_buffers.input_ids,
            positions=self.input_buffers.positions,
            is_padding=self.input_buffers.is_padding,
            query_start_loc=self.input_buffers.query_start_loc,
            seq_lens=self.input_buffers.seq_lens,
            active=self.active_requests,
            source_rows=self.source_rows,
            anchors=self.anchors,
            target_hidden_out=self.target_hidden_states,
            mrope_positions=None,
            draft_idx_mapping=self.idx_mapping,
            out_temperature=self.temperature,
            out_seeds=self.seeds,
            target_query_start_loc=inputs.query_start_loc,
            target_positions=inputs.positions,
            idx_mapping=inputs.idx_mapping,
            num_sampled=inputs.num_sampled,
            num_rejected=inputs.num_rejected,
            last_sampled=inputs.last_sampled,
            target_hidden=inputs.last_hidden_states,
            mrope_delta=None,
            temperature=inputs.temperature,
            seeds=inputs.seeds,
            max_model_len=self.max_model_len_gpu,
            mask_token_id=self.model.config.mask_token_id,
            query_width=self.num_query_per_req,
            num_reqs=num_reqs,
            padded_batch=padded_batch,
        )
        if write_slots:
            assert self._slot_mappings is not None
            for gid, groups in enumerate(self.attn_groups):
                if groups:
                    write_dfly_query_slots(
                        self._slot_mappings[gid],
                        self.input_buffers.positions,
                        self.active_requests,
                        self.block_tables.input_block_tables[gid],
                        self.block_tables.block_sizes[gid],
                        self.max_model_len_gpu,
                        self.num_query_per_req,
                        padded_batch,
                    )
        self.reuse.update_indices(
            self.active_requests, self.source_rows, self.anchors, padded_batch
        )

    def _sample_step(
        self,
        step: int,
        sample_in: torch.Tensor,
        *,
        slot_hidden: torch.Tensor | None = None,
        logits_as_input: bool = False,
    ) -> torch.Tensor:
        batch = sample_in.shape[0]
        if self.use_confidence_head and slot_hidden is not None:
            self.draft_token_confidence_probs[:batch, step] = (
                self.model.compute_confidence(slot_hidden)
            )
        pos = self.anchors[:batch] + step
        return self.sample_draft(
            sample_in,
            pos,
            self.idx_mapping[:batch],
            self.temperature,
            self.seeds,
            self._step_cols[step],
            self.draft_logits,
            logits_as_input=logits_as_input,
        )

    def _query_attention_state(
        self, desc: BatchExecutionDescriptor, seq_lens_cpu_upper_bound: torch.Tensor
    ) -> tuple[dict[str, Any] | None, dict[str, torch.Tensor]]:
        assert self._slot_mappings is not None
        count = desc.num_tokens
        batch = count // self.num_query_per_req
        metadata = self._build_attn_metadata(
            num_reqs=batch,
            batch_desc=desc,
            query_start_loc_np=self.arange_np[: batch + 1] * self.num_query_per_req,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            step=self.num_query_per_req,
            causal=True,
            slot_mappings=self._slot_mappings[:, :count],
        )
        slots = build_slot_mappings_by_layer(
            self._slot_mappings[:, :count], self.kv_cache_config
        )
        return metadata, slots

    def _run_query_model(
        self,
        count: int,
        metadata: dict[str, Any] | None,
        slots: dict[str, torch.Tensor] | None,
        cg_mode: CUDAGraphMode,
    ) -> None:
        assert self.query_model is not None
        batch = count // self.num_query_per_req
        model_inputs = dict(
            input_ids=self.input_buffers.input_ids[:count],
            positions=self.input_buffers.positions[:count],
            target_hidden=self.target_hidden_states[:batch],
            active=self.active_requests[:batch],
        )
        with set_forward_context(
            metadata,
            self._draft_vllm_config,
            num_tokens=count,
            cudagraph_runtime_mode=cg_mode,
            batch_descriptor=BatchDescriptor(num_tokens=count),
            slot_mapping=slots,
            is_padding=self.input_buffers.is_padding[:count],
        ):
            if cg_mode == CUDAGraphMode.PIECEWISE:
                assert self.cudagraph_manager is not None
                self.cudagraph_manager.run_pw_graph(self.query_model, model_inputs)
            else:
                self.query_model(**model_inputs)

    @torch.inference_mode()
    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state: DPSyncState | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        del attn_metadata, slot_mappings, aux_hidden_states, next_prefill_tokens
        del dp_sync_state, mm_inputs
        batch = input_batch.num_reqs
        query_width = self.num_query_per_req
        count = batch * query_width
        if count > self.max_num_tokens:
            raise ValueError("DFly query block exceeds max_num_batched_tokens")
        result = self.draft_tokens[:batch]
        if batch == 0 or num_speculative_tokens == 0:
            return result.fill_(-1)
        assert self.reuse is not None
        descriptor = BatchExecutionDescriptor(CUDAGraphMode.NONE, count, batch)
        if not dummy_run and self.cudagraph_manager is not None:
            descriptor = self.cudagraph_manager.dispatch(
                batch, count, uniform_token_count=query_width, num_active_loras=0
            )
        padded_count = descriptor.num_tokens
        assert padded_count % query_width == 0
        padded_batch = padded_count // query_width
        if not dummy_run and not self._storage_validated:
            self.reuse.validate_storage()
            self._storage_validated = True

        with_attn = not (dummy_run and skip_attn_for_dummy_run)
        if dummy_run:
            inputs, num_reqs = self._dummy_propose_inputs(), 0
        else:
            # Mistral5Model.forward returns post-norm last_hidden_states, which
            # feeds directly into mtp_fusion without re-applying norm.
            inputs = Mistral5DFlyProposeInputs(
                query_start_loc=input_batch.query_start_loc,
                positions=input_batch.positions,
                idx_mapping=input_batch.idx_mapping,
                num_sampled=num_sampled,
                num_rejected=num_rejected,
                last_sampled=last_sampled,
                last_hidden_states=last_hidden_states,
                temperature=temperature,
                seeds=seeds,
            )
            num_reqs = batch
        self._prepare_query(inputs, num_reqs, padded_batch, write_slots=with_attn)

        metadata = None
        draft_slots = None
        if with_attn:
            upper_bound = torch.zeros(padded_batch, dtype=torch.int32, device="cpu")
            upper_bound[:batch].copy_(input_batch.seq_lens_cpu_upper_bound[:batch])
            self.draft_max_seq_len = min(
                int(upper_bound.max()) + query_width, self.max_model_len
            )
            metadata, draft_slots = self._query_attention_state(descriptor, upper_bound)

        if descriptor.cg_mode == CUDAGraphMode.FULL:
            assert self.cudagraph_manager is not None
            self.cudagraph_manager.run_fullgraph(descriptor)
        else:
            self._run_query_model(
                padded_count, metadata, draft_slots, descriptor.cg_mode
            )

        if (
            is_profile
            and self.query_model is not None
            and self.query_model._effective_kxk() > 0
            and padded_batch > _MAX_KXK_BATCH_SIZE
        ):
            kxk_batch = min(padded_batch, _MAX_KXK_BATCH_SIZE)
            kxk_count = kxk_batch * query_width
            self._prepare_query(
                self._dummy_propose_inputs(), 0, kxk_batch, write_slots=with_attn
            )
            kxk_metadata = None
            kxk_slots = None
            if with_attn:
                kxk_desc = BatchExecutionDescriptor(
                    CUDAGraphMode.NONE, kxk_count, kxk_batch
                )
                kxk_upper = torch.zeros(kxk_batch, dtype=torch.int32, device="cpu")
                kxk_metadata, kxk_slots = self._query_attention_state(
                    kxk_desc, kxk_upper
                )
            self._run_query_model(
                kxk_count, kxk_metadata, kxk_slots, CUDAGraphMode.NONE
            )

        return result
