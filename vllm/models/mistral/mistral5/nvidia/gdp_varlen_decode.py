# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused varlen Gated DeltaProduct (GDP) decode/verify Triton kernel.

Replaces the slow Householder-expanded FLA fallback for ragged speculative
verification batches (e.g. adaptive verification varlen CUDA graphs) with a
single fused Triton kernel that:
  - reads each sequence's initial state once into registers,
  - skips empty CUDA-graph padding sequences immediately (`t_start >= t_end`),
  - fuses log-decay (`-exp(A_log) * softplus(decay + dt_bias)`), sigmoid beta,
    Q/K L2 normalization, multi-Householder delta-rule updates, and per-token
    state snapshot writes in one pass without expanding Householder steps.
"""

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID


@triton.jit(do_not_specialize=("num_seqs", "num_tokens", "state_width"))
def _varlen_gdp_decode_kernel(
    q_ptr: tl.tensor,
    k_ptr: tl.tensor,
    v_ptr: tl.tensor,
    decay_ptr: tl.tensor,
    beta_ptr: tl.tensor,
    a_log_ptr: tl.tensor,
    dt_bias_ptr: tl.tensor,
    ssm_state_ptr: tl.tensor,
    state_indices_ptr: tl.tensor,
    query_start_loc_ptr: tl.tensor,
    num_accepted_ptr: tl.tensor,
    output_ptr: tl.tensor,
    # Strides
    stride_q0: tl.tensor,
    stride_q1: tl.tensor,
    stride_k0: tl.tensor,
    stride_k1: tl.tensor,
    stride_k2: tl.tensor,
    stride_v0: tl.tensor,
    stride_v1: tl.tensor,
    stride_v2: tl.tensor,
    stride_d0: tl.tensor,
    stride_d1: tl.tensor,
    stride_b0: tl.tensor,
    stride_b1: tl.tensor,
    stride_b2: tl.tensor,
    stride_s0: tl.tensor,
    stride_s1: tl.tensor,
    stride_s2: tl.tensor,
    stride_si0: tl.tensor,
    stride_si1: tl.tensor,
    stride_o0: tl.tensor,
    stride_o1: tl.tensor,
    # Runtime scalars
    decay_lower_bound: tl.tensor,
    scale: tl.tensor,
    state_width: tl.tensor,
    num_seqs: tl.tensor,
    num_tokens: tl.tensor,
    # Constexprs
    HEADS_PER_K: tl.constexpr,
    NUM_HOUSEHOLDER: tl.constexpr,
    HEAD_K_DIM: tl.constexpr,
    HEAD_V_DIM: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    HAS_NUM_ACCEPTED: tl.constexpr,
    HAS_LOWER_BOUND: tl.constexpr,
    NULL_SLOT: tl.constexpr,
) -> None:
    seq_idx = tl.program_id(0).to(tl.int64)
    v_head = tl.program_id(1).to(tl.int64)
    v_tile = tl.program_id(2).to(tl.int64)

    v_offs = v_tile * BV + tl.arange(0, BV)
    v_mask = v_offs < HEAD_V_DIM

    t_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    t_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)

    if t_start < t_end:
        if HAS_NUM_ACCEPTED:
            acc = tl.load(num_accepted_ptr + seq_idx).to(tl.int64)
            read_col = tl.minimum(
                tl.maximum(acc - 1, 0), state_width.to(tl.int64) - 1
            )
            read_slot = tl.load(
                state_indices_ptr + seq_idx * stride_si0 + read_col * stride_si1
            ).to(tl.int64)
        else:
            read_slot = tl.load(state_indices_ptr + seq_idx * stride_si0).to(tl.int64)

        if read_slot < 0 or read_slot == NULL_SLOT:
            zeros = tl.zeros((BV,), dtype=output_ptr.dtype.element_ty)
            for t in range(t_start, t_end):
                tl.store(
                    output_ptr + t * stride_o0 + v_head * stride_o1 + v_offs,
                    zeros,
                    mask=v_mask,
                )
        else:
            qk_head = v_head // HEADS_PER_K
            k_offs = tl.arange(0, BK)
            k_mask = k_offs < HEAD_K_DIM
            hv_mask = v_mask[:, None] & k_mask[None, :]

            state_base_head = v_head * stride_s1
            state_offs = (
                v_offs[:, None].to(tl.int64) * stride_s2
                + k_offs[None, :].to(tl.int64)
            )
            h = tl.load(
                ssm_state_ptr + read_slot * stride_s0 + state_base_head + state_offs,
                mask=hv_mask,
                other=0.0,
            ).to(tl.float32)

            a_log = tl.load(a_log_ptr + v_head).to(tl.float32)
            neg_exp_a = -tl.exp(a_log)
            dt_b = tl.load(dt_bias_ptr + v_head).to(tl.float32)
            lower_bound_f32 = decay_lower_bound.to(tl.float32)
            scale_f32 = scale.to(tl.float32)

            for t in range(t_start, t_end):
                # Log decay: -exp(A_log) * softplus(decay + dt_bias), optionally clamped
                dec_raw = tl.load(
                    decay_ptr + t * stride_d0 + v_head * stride_d1
                ).to(tl.float32)
                x = dec_raw + dt_b
                sp = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
                g = neg_exp_a * sp
                if HAS_LOWER_BOUND:
                    g = tl.maximum(g, lower_bound_f32)
                h = h * tl.exp(g)

                # Apply NUM_HOUSEHOLDER sequential delta-rule updates without expanding.
                k_tok_base = t * stride_k0 + qk_head * stride_k1
                v_tok_base = t * stride_v0 + v_head * stride_v1
                b_tok_base = t * stride_b0 + v_head * stride_b1
                for u in tl.static_range(NUM_HOUSEHOLDER):
                    k_u = tl.load(
                        k_ptr + k_tok_base + u * stride_k2 + k_offs,
                        mask=k_mask,
                        other=0.0,
                    ).to(tl.float32)
                    k_norm = tl.rsqrt(tl.sum(k_u * k_u, axis=0) + 1e-6)
                    k_u = k_u * k_norm

                    v_u = tl.load(
                        v_ptr + v_tok_base + u * stride_v2 + v_offs,
                        mask=v_mask,
                        other=0.0,
                    ).to(tl.float32)
                    b_raw = tl.load(
                        beta_ptr + b_tok_base + u * stride_b2
                    ).to(tl.float32)
                    beta_u = tl.sigmoid(b_raw)

                    pred = tl.sum(h * k_u[None, :], axis=1)
                    delta = (v_u - pred) * beta_u
                    h = h + delta[:, None] * k_u[None, :]

                # Query readout after final Householder update.
                q_t = tl.load(
                    q_ptr + t * stride_q0 + qk_head * stride_q1 + k_offs,
                    mask=k_mask,
                    other=0.0,
                ).to(tl.float32)
                q_t = q_t * (tl.rsqrt(tl.sum(q_t * q_t, axis=0) + 1e-6) * scale_f32)
                out_v = tl.sum(h * q_t[None, :], axis=1)
                tl.store(
                    output_ptr + t * stride_o0 + v_head * stride_o1 + v_offs,
                    out_v.to(output_ptr.dtype.element_ty),
                    mask=v_mask,
                )

                # Write per-token state snapshot into this token's slot.
                col = t - t_start
                if col < state_width:
                    snap_slot = tl.load(
                        state_indices_ptr + seq_idx * stride_si0 + col * stride_si1
                    ).to(tl.int64)
                    if snap_slot >= 0 and snap_slot != NULL_SLOT:
                        tl.store(
                            ssm_state_ptr
                            + snap_slot * stride_s0
                            + state_base_head
                            + state_offs,
                            h.to(ssm_state_ptr.dtype.element_ty),
                            mask=hv_mask,
                        )

    if seq_idx == num_seqs.to(tl.int64) - 1:
        zeros = tl.zeros((BV,), dtype=output_ptr.dtype.element_ty)
        for t in range(t_end, num_tokens.to(tl.int64)):
            tl.store(
                output_ptr + t * stride_o0 + v_head * stride_o1 + v_offs,
                zeros,
                mask=v_mask,
            )


def varlen_gated_delta_net_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta_logits: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    decay_lower_bound: float | None,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_accepted_tokens: torch.Tensor | None,
    output: torch.Tensor,
    *,
    bv: int = 16,
) -> None:
    """Fused varlen Gated DeltaProduct decode/verify over ragged `query_start_loc`."""
    num_tokens, num_k_heads, head_k_dim = q.shape
    _, num_v_heads, num_householder, head_v_dim = v.shape
    num_seqs, state_width = state_indices.shape
    if num_tokens == 0:
        return
    if num_seqs == 0:
        output.zero_()
        return
    assert num_v_heads % num_k_heads == 0
    assert q.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1
    assert ssm_state.stride(-1) == 1 and output.stride(-1) == 1
    assert a_log.ndim == 1 and a_log.stride(0) == 1
    assert dt_bias.ndim == 1 and dt_bias.stride(0) == 1
    assert query_start_loc.ndim == 1 and query_start_loc.stride(0) == 1
    if num_accepted_tokens is not None:
        assert num_accepted_tokens.ndim == 1 and num_accepted_tokens.stride(0) == 1

    bk = triton.next_power_of_2(head_k_dim)
    bv_eff = min(bv, triton.next_power_of_2(head_v_dim))
    num_v_tiles = cdiv(head_v_dim, bv_eff)
    has_num_accepted = num_accepted_tokens is not None
    acc_ptr = num_accepted_tokens if has_num_accepted else query_start_loc
    scale = float(head_k_dim**-0.5)

    _varlen_gdp_decode_kernel[(num_seqs, num_v_heads, num_v_tiles)](
        q,
        k,
        v,
        decay,
        beta_logits,
        a_log,
        dt_bias,
        ssm_state,
        state_indices,
        query_start_loc,
        acc_ptr,
        output,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        decay.stride(0),
        decay.stride(1),
        beta_logits.stride(0),
        beta_logits.stride(1),
        beta_logits.stride(2),
        ssm_state.stride(0),
        ssm_state.stride(1),
        ssm_state.stride(2),
        state_indices.stride(0),
        state_indices.stride(1),
        output.stride(0),
        output.stride(1),
        float(decay_lower_bound) if decay_lower_bound is not None else 0.0,
        scale,
        state_width,
        num_seqs,
        num_tokens,
        HEADS_PER_K=num_v_heads // num_k_heads,
        NUM_HOUSEHOLDER=num_householder,
        HEAD_K_DIM=head_k_dim,
        HEAD_V_DIM=head_v_dim,
        BK=bk,
        BV=bv_eff,
        HAS_NUM_ACCEPTED=has_num_accepted,
        HAS_LOWER_BOUND=decay_lower_bound is not None,
        NULL_SLOT=NULL_BLOCK_ID,
        num_warps=4,
    )
