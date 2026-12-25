# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""IQuest-Q1 Full Attention MXFP8 accuracy tests.

Covers all three runtime execution paths used by IQuest-Q1's full-attention
layers in vllm-ascend (attention_c8_mxfp.py):
  1. Decode (max_seqlen_q == 1): mask_mode=0 (NO_MASK), attn_mask=None, N2TGD.
  2. MTP Decode / Short Prefill (2 <= max_seqlen_q <= 13): mask_mode=3 (CAUSAL), N2TGD.
  3. Prefill / Chunked Prefill / Mixed Batch (max_seqlen_q >= 14): mask_mode=3 (CAUSAL), TND.

Includes shuffled PA block_table, strided packet PA_NZ views, max_seqlen_kv=-1,
static per-channel V-scale, Hadamard Q/K rotation + npu_dynamic_mx_quant(scale_alg=1),
and LSE / sink-attention sensitivity checks.
"""

import math

import pytest
import torch
import torch_npu
from cann_ops_transformer.ops import quant_flash_attn, quant_flash_attn_metadata

from common import quant_flash_attn_golden as golden
from common import result_compare_method, test_runner
from test_quant_flash_attn_swa_accuracy import (
    _cpu_swa_reference,
    _fp8,
    _pack_strided_pa_nz,
    _select_probe_rows,
    _unit_scale,
)


def _walsh_hadamard(dim):
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < dim:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(dim)


def _e8m0_to_fp32(scale_e8m0):
    exp = scale_e8m0.view(torch.uint8).to(torch.int32) - 127
    return torch.pow(2.0, exp.float())


def _pack_pa_shuffled(
    k_bnsd, v_bnsd, k_scale_bnsd, v_scale_bnsd, kv_lens, block_size, layout_kv, strided=False, seed=42
):
    pages_per_batch = [(length + block_size - 1) // block_size for length in kv_lens]
    total_pages = sum(pages_per_batch)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(total_pages, generator=gen, dtype=torch.int32)
    block_table = torch.zeros((len(kv_lens), max(pages_per_batch)), dtype=torch.int32)
    cur = 0
    for b, n_pages in enumerate(pages_per_batch):
        block_table[b, :n_pages] = perm[cur : cur + n_pages]
        cur += n_pages

    golden_layout = {"PA_BNBD": "BnNBsD", "PA_BBND": "BnBsND", "PA_NZ": "PA_NZ"}[layout_kv]
    k_pa = golden.bnsd_to_pa_kv(k_bnsd, kv_lens, block_size, block_table, kv_layout=golden_layout)
    v_pa = golden.bnsd_to_pa_kv(v_bnsd, kv_lens, block_size, block_table, kv_layout=golden_layout)
    k_scale_pa = golden.fp32_to_e8m0fnu_safe(
        golden.bnsd_to_pa_kv_scale_token_group(
            k_scale_bnsd, kv_lens, block_size, block_table, kv_layout=golden_layout
        ),
        "k_scale_pa",
    )
    v_scale_pa = golden.fp32_to_e8m0fnu_safe(
        golden.bnsd_to_pa_v_scale_channel_group(
            v_scale_bnsd, kv_lens, block_size, block_table, kv_layout=golden_layout
        ),
        "v_scale_pa",
    )
    if strided and layout_kv == "PA_NZ":
        k_npu, ks_npu, v_npu, vs_npu = _pack_strided_pa_nz(k_pa, v_pa, k_scale_pa, v_scale_pa)
    else:
        k_npu = k_pa.view(torch.uint8).to("npu").view(torch.float8_e4m3fn)
        v_npu = v_pa.view(torch.uint8).to("npu").view(torch.float8_e4m3fn)
        ks_npu = k_scale_pa.view(torch.uint8).to("npu").view(torch.float8_e8m0fnu)
        vs_npu = v_scale_pa.view(torch.uint8).to("npu").view(torch.float8_e8m0fnu)
    return k_npu, v_npu, ks_npu, vs_npu, block_table.to("npu")


@pytest.fixture(scope="module")
def causal_mask():
    return torch.triu(torch.ones((2048, 2048), dtype=torch.int8), diagonal=1).to("npu")


# ==============================================================================
# 1. Full Attention membership & zero-leak probe (NO_MASK + CAUSAL, N2TGD + TND)
# ==============================================================================
@pytest.mark.func_rdv
@pytest.mark.ci
@pytest.mark.parametrize(
    "q_lens,kv_lens,mask_mode,layout_q_descale,layout_kv,strided_pa_nz",
    [
        # Decode NO_MASK (mask_mode=0, attn_mask=None, N2TGD)
        ((1,), (1025,), 0, "N2TGD", "PA_NZ", True),
        ((1,), (4609,), 0, "N2TGD", "PA_NZ", True),
        ((1,), (16384,), 0, "N2TGD", "PA_NZ", True),
        ((1, 1, 1, 1, 0, 0), (512, 1025, 4609, 10240, 1, 1), 0, "N2TGD", "PA_NZ", True),
        # MTP Decode & Short Prefill CAUSAL (mask_mode=3, N2TGD)
        ((6,), (1025,), 3, "N2TGD", "PA_NZ", True),
        ((6,), (4609,), 3, "N2TGD", "PA_NZ", True),
        ((6,), (16384,), 3, "N2TGD", "PA_NZ", True),
        ((13,), (4609,), 3, "N2TGD", "PA_NZ", True),
        ((1, 6, 6, 1, 0, 0), (512, 4096, 4609, 10240, 1, 1), 3, "N2TGD", "PA_NZ", True),
        ((6,), (4609,), 3, "N2TGD", "PA_BNBD", False),
        ((6,), (4609,), 3, "N2TGD", "PA_BBND", False),
        ((6,), (4609,), 3, "N2TGD", "TND", False),
        # Prefill / Chunked Prefill / Mixed Batch CAUSAL (mask_mode=3, TND)
        ((14,), (4609,), 3, "TND", "PA_NZ", True),
        ((256,), (4609,), 3, "TND", "PA_NZ", True),
        ((512,), (8192,), 3, "TND", "PA_NZ", True),
        ((4609,), (4609,), 3, "TND", "PA_NZ", True),
        ((2048, 1, 6), (8192, 10000, 4609), 3, "TND", "PA_NZ", True),
        ((256,), (4609,), 3, "TND", "PA_BBND", False),
        ((256,), (4609,), 3, "TND", "TND", False),
    ],
)
def test_iquest_full_attn_membership(
    q_lens, kv_lens, mask_mode, layout_q_descale, layout_kv, strided_pa_nz, causal_mask
):
    kv_heads, group, dim, block_size = 1, 6, 128, 512
    q_heads = kv_heads * group
    total_q, total_kv = sum(q_lens), sum(kv_lens)
    value = torch.zeros((total_kv, kv_heads, dim), dtype=torch.float32)
    cu_q, cu_kv = [0], [0]
    max_probes = dim // 4

    for q_len, kv_len in zip(q_lens, kv_lens):
        if q_len > 0:
            probe_rows = _select_probe_rows(q_len, None, max_probes)
            for p_idx, row in enumerate(probe_rows):
                right = kv_len - q_len + row if mask_mode == 3 else kv_len - 1
                # Impulse at first token (0), mid token, causal right edge, and forbidden right+1
                positions = (0, right // 2, right, right + 1)
                for slot, pos in enumerate(positions):
                    if 0 <= pos < kv_len:
                        value[cu_kv[-1] + pos, :, 4 * p_idx + slot] = 64.0
        cu_q.append(cu_q[-1] + q_len)
        cu_kv.append(cu_kv[-1] + kv_len)

    expected = torch.zeros((total_q, q_heads, dim), dtype=torch.float64)
    expected_lse = torch.empty((q_heads, total_q), dtype=torch.float32)
    for batch, (q_len, kv_len) in enumerate(zip(q_lens, kv_lens)):
        if q_len == 0:
            continue
        v_batch = value[cu_kv[batch] : cu_kv[batch + 1]].double()
        csum = torch.zeros((kv_len + 1, kv_heads, dim), dtype=torch.float64)
        csum[1:] = torch.cumsum(v_batch, dim=0)
        rows = torch.arange(q_len)
        rights = (kv_len - q_len + rows) if mask_mode == 3 else torch.full_like(rows, kv_len - 1)
        counts = (rights + 1).double()
        means = csum[rights + 1] / counts[:, None, None]
        expected[cu_q[batch] : cu_q[batch + 1]] = means.repeat_interleave(group, dim=1)
        expected_lse[:, cu_q[batch] : cu_q[batch + 1]] = torch.log(counts).float()[None, :]

    if layout_kv == "TND":
        key = _fp8(torch.zeros_like(value))
        packed_value = _fp8(value)
        key_scale = _unit_scale((total_kv, kv_heads, dim // 64, 2))
        value_scale = _unit_scale((sum((length + 63) // 64 for length in kv_lens), kv_heads, dim, 2))
        options = {"cu_seqlens_kv": torch.tensor(cu_kv, dtype=torch.int32, device="npu")}
    else:
        max_kv = max(kv_lens)
        v_bnsd = torch.zeros((len(kv_lens), kv_heads, max_kv, dim), dtype=torch.float32)
        for b, kv_len in enumerate(kv_lens):
            v_bnsd[b, :, :kv_len, :] = value[cu_kv[b] : cu_kv[b + 1]].permute(1, 0, 2)
        k_bnsd = torch.zeros_like(v_bnsd).to(torch.float8_e4m3fn)
        v_bnsd_fp8 = v_bnsd.to(torch.float8_e4m3fn)
        ks_bnsd = torch.ones((len(kv_lens), kv_heads, max_kv, dim // 32), dtype=torch.float32)
        vs_bnsd = torch.ones((len(kv_lens), kv_heads, math.ceil(max_kv / 32), dim), dtype=torch.float32)
        key, packed_value, key_scale, value_scale, block_table = _pack_pa_shuffled(
            k_bnsd, v_bnsd_fp8, ks_bnsd, vs_bnsd, kv_lens, block_size, layout_kv, strided=strided_pa_nz
        )
        options = {
            "block_table": block_table,
            "seqused_kv": torch.tensor(kv_lens, dtype=torch.int32, device="npu"),
        }

    q_scale_shape = (
        (kv_heads, total_q, group, dim // 64, 2)
        if layout_q_descale == "N2TGD"
        else (total_q, q_heads, dim // 64, 2)
    )
    shared = {
        "cu_seqlens_q": torch.tensor(cu_q, dtype=torch.int32, device="npu"),
        "max_seqlen_q": max(q_lens),
        "max_seqlen_kv": -1 if layout_kv != "TND" else max(kv_lens),
        "mask_mode": mask_mode,
        "win_left": -1,
        "win_right": -1,
        "layout_q": "TND",
        "layout_q_descale": layout_q_descale,
        "layout_kv": layout_kv,
        "layout_out": "TND",
    }
    lengths = {name: data for name, data in options.items() if name != "block_table"}
    metadata = quant_flash_attn_metadata(q_heads, kv_heads, dim, 1, **shared, **lengths)
    output, lse = quant_flash_attn(
        _fp8(torch.zeros((total_q, q_heads, dim))),
        key,
        packed_value,
        _unit_scale(q_scale_shape),
        key_scale,
        value_scale,
        1,
        attn_mask=None if mask_mode == 0 else causal_mask,
        metadata=metadata,
        softmax_scale=dim**-0.5,
        return_softmax_lse=True,
        **shared,
        **options,
    )
    output = output.cpu()
    excluded = expected == 0
    leaked = torch.count_nonzero(output[excluded]).item()
    assert leaked == 0, f"Causal-excluded V leaked into Full Attention output ({leaked} nonzero elements)"
    test_runner.check_results(
        result_compare_method.check_result(expected.bfloat16(), output),
        result_compare_method.check_result(expected_lse, lse.cpu().reshape(q_heads, total_q)),
    )


# ==============================================================================
# 2. Full Attention realistic non-zero MXFP8 numerical accuracy (LSE + Sink + Hadamard/alg1)
# ==============================================================================
@pytest.mark.func_rdv
@pytest.mark.ci
@pytest.mark.parametrize(
    "q_lens,kv_lens,mask_mode,layout_q_descale,layout_kv,strided_pa_nz,static_v_scale,use_hadamard_alg1",
    [
        # --- Decode NO_MASK (mask_mode=0, N2TGD) ---
        ((1,), (1025,), 0, "N2TGD", "PA_NZ", True, True, False),
        ((1,), (4609,), 0, "N2TGD", "PA_NZ", True, True, False),
        ((1,), (16384,), 0, "N2TGD", "PA_NZ", True, True, False),
        ((1, 1, 1, 1), (512, 1025, 4609, 10240), 0, "N2TGD", "PA_NZ", True, True, False),
        ((1,), (4609,), 0, "N2TGD", "PA_NZ", True, True, True),  # Hadamard + npu_dynamic_mx_quant(alg=1)
        # --- MTP Decode / Short Prefill CAUSAL (mask_mode=3, N2TGD) ---
        ((6,), (4609,), 3, "N2TGD", "PA_NZ", True, True, False),
        ((6,), (16384,), 3, "N2TGD", "PA_NZ", True, True, False),
        ((13,), (4609,), 3, "N2TGD", "PA_NZ", True, False, False),
        ((1, 6, 6, 1), (512, 4096, 4609, 8192), 3, "N2TGD", "PA_NZ", True, True, False),
        ((6,), (4609,), 3, "N2TGD", "PA_NZ", True, True, True),  # Hadamard + npu_dynamic_mx_quant(alg=1)
        ((6,), (4609,), 3, "N2TGD", "PA_BNBD", False, False, False),
        ((6,), (4609,), 3, "N2TGD", "PA_BBND", False, False, False),
        ((6,), (4609,), 3, "N2TGD", "TND", False, False, False),
        # --- Prefill / Chunked Prefill / Mixed Batch CAUSAL (mask_mode=3, TND) ---
        ((14,), (4609,), 3, "TND", "PA_NZ", True, True, False),
        ((256,), (4609,), 3, "TND", "PA_NZ", True, True, False),
        ((512,), (8192,), 3, "TND", "PA_NZ", True, True, False),
        ((4609,), (4609,), 3, "TND", "PA_NZ", True, True, False),
        ((256, 1, 6), (4609, 8192, 5000), 3, "TND", "PA_NZ", True, True, False),
        ((256,), (4609,), 3, "TND", "PA_NZ", True, True, True),  # Hadamard + npu_dynamic_mx_quant(alg=1)
        ((256,), (4609,), 3, "TND", "TND", False, False, False),
    ],
)
def test_iquest_full_attn_mxfp8_numerical_accuracy(
    q_lens,
    kv_lens,
    mask_mode,
    layout_q_descale,
    layout_kv,
    strided_pa_nz,
    static_v_scale,
    use_hadamard_alg1,
    causal_mask,
):
    kv_heads, group, dim, block_size = 1, 6, 128, 512
    q_heads = kv_heads * group
    batch = len(q_lens)
    max_q, max_kv = max(q_lens), max(kv_lens)
    softmax_scale = dim**-0.5

    gen = torch.Generator(device="cpu").manual_seed(20261125 + 99 + sum(q_lens) + sum(kv_lens))
    q_raw = torch.randn((batch, q_heads, max_q, dim), generator=gen, dtype=torch.float32)
    k_raw = torch.randn((batch, kv_heads, max_kv, dim), generator=gen, dtype=torch.float32)
    v_raw = torch.randn((batch, kv_heads, max_kv, dim), generator=gen, dtype=torch.float32)
    group_gain = torch.tensor([0.25, 1.0, 2.0, 0.5], dtype=torch.float32).repeat_interleave(32)
    q_raw = q_raw * group_gain
    k_raw = k_raw * group_gain
    v_raw = v_raw * (0.5 + torch.linspace(0.0, 1.5, dim))

    if use_hadamard_alg1:
        # Match IQuest-Q1's online Hadamard Q/K rotation + npu_dynamic_mx_quant(scale_alg=1)
        h_mat = _walsh_hadamard(dim)
        q_rot = (q_raw @ h_mat).to(torch.bfloat16)
        k_rot = (k_raw @ h_mat).to(torch.bfloat16)
        q_fp8_npu, q_scale_e8m0_npu = torch_npu.npu_dynamic_mx_quant(
            q_rot.to("npu"), dst_type=torch.float8_e4m3fn, scale_alg=1
        )
        k_fp8_npu, k_scale_e8m0_npu = torch_npu.npu_dynamic_mx_quant(
            k_rot.to("npu"), dst_type=torch.float8_e4m3fn, scale_alg=1
        )
        q_fp8_bnsd = q_fp8_npu.view(torch.uint8).cpu().view(torch.float8_e4m3fn)
        k_fp8_bnsd = k_fp8_npu.view(torch.uint8).cpu().view(torch.float8_e4m3fn)
        # npu_dynamic_mx_quant returns packed (..., D//64, 2) e8m0; flatten last two dims to D//32 fp32
        q_scale_bnsd = _e8m0_to_fp32(q_scale_e8m0_npu.view(torch.uint8).cpu()).reshape(
            batch, q_heads, max_q, dim // 32
        )
        k_scale_bnsd = _e8m0_to_fp32(k_scale_e8m0_npu.view(torch.uint8).cpu()).reshape(
            batch, kv_heads, max_kv, dim // 32
        )
    else:
        q_scale_bnsd = golden.get_mxfp8_per_token_group_quant_scale(q_raw, torch.float8_e4m3fn)
        k_scale_bnsd = golden.get_mxfp8_per_token_group_quant_scale(k_raw, torch.float8_e4m3fn)
        q_fp8_bnsd = (
            golden.mxfp8_per_token_group_quant(q_raw, q_scale_bnsd)
            .clamp(-448.0, 448.0)
            .to(torch.float8_e4m3fn)
        )
        k_fp8_bnsd = (
            golden.mxfp8_per_token_group_quant(k_raw, k_scale_bnsd)
            .clamp(-448.0, 448.0)
            .to(torch.float8_e4m3fn)
        )

    if static_v_scale:
        ch_max = v_raw.abs().amax(dim=(0, 2), keepdim=True).clamp(min=1e-6)
        ch_exp = torch.floor(torch.log2(ch_max)) - 8.0
        v_scale_bnsd = (2.0**ch_exp).expand(batch, kv_heads, math.ceil(max_kv / 32), dim).contiguous()
    else:
        v_scale_bnsd = golden.get_mxfp8_per_channel_group_quant_scale(v_raw, torch.float8_e4m3fn)
    v_fp8_bnsd = (
        golden.mxfp8_per_channel_group_quant(v_raw, v_scale_bnsd)
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
    )

    q_deq_bnsd = q_fp8_bnsd.float() * q_scale_bnsd.repeat_interleave(32, dim=-1)[..., :dim]
    k_deq_bnsd = k_fp8_bnsd.float() * k_scale_bnsd.repeat_interleave(32, dim=-1)[..., :dim]
    v_deq_bnsd = v_fp8_bnsd.float() * v_scale_bnsd.repeat_interleave(32, dim=2)[:, :, :max_kv, :]

    # Full causal attention: window=None (at q_len==1, causal == NO_MASK).
    out_fp32, lse_fp32, out_mxfp8, _ = _cpu_swa_reference(
        q_deq_bnsd, k_deq_bnsd, v_deq_bnsd, q_lens, kv_lens, None, softmax_scale, dim
    )

    cu_q = [0]
    for ql in q_lens:
        cu_q.append(cu_q[-1] + ql)
    cu_kv = [0]
    for kvl in kv_lens:
        cu_kv.append(cu_kv[-1] + kvl)

    q_tnd = golden.convert_q_bnsd_to_layout(q_fp8_bnsd, q_lens, "TND", cu_seqlens=cu_q)
    q_scale_tnd = golden._convert_q_scale_bnsd_to_tnd(q_scale_bnsd, q_lens, cu_seqlens=cu_q)
    q_scale_layout = (
        golden.convert_q_scale_tnd_to_n2tgd_layout(q_scale_tnd, kv_heads)
        if layout_q_descale == "N2TGD"
        else q_scale_tnd
    )
    q_npu = q_tnd.view(torch.uint8).to("npu").view(torch.float8_e4m3fn)
    q_scale_npu = (
        golden.fp32_to_e8m0fnu_safe(q_scale_layout, "q_scale")
        .view(torch.uint8)
        .to("npu")
        .view(torch.float8_e8m0fnu)
    )

    if layout_kv == "TND":
        k_tnd = golden.convert_kv_bnsd_to_layout(k_fp8_bnsd, kv_lens, "TND", cu_seqlens=cu_kv)
        v_tnd = golden.convert_kv_bnsd_to_layout(v_fp8_bnsd, kv_lens, "TND", cu_seqlens=cu_kv)
        ks_tnd = golden._convert_q_scale_bnsd_to_tnd(k_scale_bnsd, kv_lens, cu_seqlens=cu_kv)
        vs_tnd = golden.convert_v_scale_bnsd_to_layout(v_scale_bnsd, kv_lens, "TND")
        k_npu = k_tnd.view(torch.uint8).to("npu").view(torch.float8_e4m3fn)
        v_npu = v_tnd.view(torch.uint8).to("npu").view(torch.float8_e4m3fn)
        ks_npu = golden.fp32_to_e8m0fnu_safe(ks_tnd, "k_scale").view(torch.uint8).to("npu").view(torch.float8_e8m0fnu)
        vs_npu = golden.fp32_to_e8m0fnu_safe(vs_tnd, "v_scale").view(torch.uint8).to("npu").view(torch.float8_e8m0fnu)
        options = {"cu_seqlens_kv": torch.tensor(cu_kv, dtype=torch.int32, device="npu")}
    else:
        k_npu, v_npu, ks_npu, vs_npu, block_table = _pack_pa_shuffled(
            k_fp8_bnsd,
            v_fp8_bnsd,
            k_scale_bnsd,
            v_scale_bnsd,
            kv_lens,
            block_size,
            layout_kv,
            strided=strided_pa_nz,
            seed=100 + sum(kv_lens),
        )
        options = {
            "block_table": block_table,
            "seqused_kv": torch.tensor(kv_lens, dtype=torch.int32, device="npu"),
        }

    shared = {
        "cu_seqlens_q": torch.tensor(cu_q, dtype=torch.int32, device="npu"),
        "max_seqlen_q": max_q,
        "max_seqlen_kv": -1 if layout_kv != "TND" else max_kv,
        "mask_mode": mask_mode,
        "win_left": -1,
        "win_right": -1,
        "layout_q": "TND",
        "layout_q_descale": layout_q_descale,
        "layout_kv": layout_kv,
        "layout_out": "TND",
    }
    lengths = {name: data for name, data in options.items() if name != "block_table"}
    metadata = quant_flash_attn_metadata(q_heads, kv_heads, dim, 1, **shared, **lengths)
    npu_out, npu_lse = quant_flash_attn(
        q_npu,
        k_npu,
        v_npu,
        q_scale_npu,
        ks_npu,
        vs_npu,
        1,
        attn_mask=None if mask_mode == 0 else causal_mask,
        metadata=metadata,
        softmax_scale=softmax_scale,
        return_softmax_lse=True,
        **shared,
        **options,
    )
    npu_out_cpu = npu_out.cpu()
    npu_lse_cpu = npu_lse.cpu().reshape(q_heads, sum(q_lens))

    assert torch.isfinite(npu_out_cpu).all(), "Non-finite values in NPU Full Attention output"
    assert torch.isfinite(npu_lse_cpu).all(), "Non-finite values in NPU Full Attention LSE"

    # 1) LSE strict comparator vs exact FP32
    lse_res = result_compare_method.check_result(lse_fp32, npu_lse_cpu)
    test_runner.check_results(("Pass", 100.0, 0.0), lse_res)
    lse_max_diff = (npu_lse_cpu - lse_fp32).abs().max().item()
    assert lse_max_diff < 0.01, f"LSE max abs diff vs exact FP32 too high: {lse_max_diff:.6f}"

    # 2) MXFP8 CPU golden comparison (single-core sequential P-quantization only
    # matches elementwise when FlashDecode does not split KV across AICores;
    # for long Full Attention KV > 8192 or long Prefill > 1024, each split shard
    # uses its own local max for FP8 P, which is strictly checked vs exact FP32 below).
    out_res = result_compare_method.check_result(out_mxfp8.bfloat16(), npu_out_cpu)
    if max_q <= 1024 and max_kv <= 8192:
        test_runner.check_results(out_res, None)
    else:
        cos_mx = torch.nn.functional.cosine_similarity(
            out_mxfp8.flatten().unsqueeze(0), npu_out_cpu.float().flatten().unsqueeze(0)
        ).item()
        assert cos_mx >= 0.998, f"Output cosine vs MXFP8 golden too low: {cos_mx:.6f}"

    # 3) Exact FP32 reference check (global + worst per-row cosine + MAE parity)
    npu_f32 = npu_out_cpu.float()
    cos = torch.nn.functional.cosine_similarity(
        out_fp32.flatten().unsqueeze(0), npu_f32.flatten().unsqueeze(0)
    ).item()
    row_cos_min = torch.nn.functional.cosine_similarity(out_fp32, npu_f32, dim=-1).min().item()
    npu_mae = (out_fp32 - npu_f32).abs().mean().item()
    mx_mae = (out_fp32 - out_mxfp8).abs().mean().item()
    assert cos >= 0.999, f"Output cosine vs exact FP32 too low: {cos:.6f}"
    assert row_cos_min >= 0.995, f"Worst per-row cosine vs exact FP32 too low: {row_cos_min:.6f}"
    assert npu_mae <= mx_mae * 1.15 + 1e-4, (
        f"NPU MAE ({npu_mae:.6f}) exceeds MXFP8 quantization floor ({mx_mae:.6f})"
    )

    # 4) Downstream sink-attention rescaling sensitivity
    sink_logit = torch.full_like(lse_fp32, 4.0)
    sink_ref = out_fp32 * (1.0 / (1.0 + torch.exp(sink_logit - lse_fp32))).T.unsqueeze(-1)
    sink_npu = npu_f32 * (1.0 / (1.0 + torch.exp(sink_logit - npu_lse_cpu))).T.unsqueeze(-1)
    sink_cos = torch.nn.functional.cosine_similarity(
        sink_ref.flatten().unsqueeze(0), sink_npu.flatten().unsqueeze(0)
    ).item()
    sink_row_cos_min = torch.nn.functional.cosine_similarity(sink_ref, sink_npu, dim=-1).min().item()
    assert sink_cos >= 0.999, f"Sink-folded output cosine too low: {sink_cos:.6f}"
    assert sink_row_cos_min >= 0.995, f"Worst per-row sink-folded cosine too low: {sink_row_cos_min:.6f}"
