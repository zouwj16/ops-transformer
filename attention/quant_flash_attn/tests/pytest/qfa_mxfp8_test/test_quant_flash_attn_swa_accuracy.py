# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Extended MXFP8 SWA accuracy tests covering Prefill (TND), Decode (N2TGD),
mixed batches, strided PA_NZ caches, and realistic non-zero MXFP8 numerical
accuracy (including LSE / sink-attention sensitivity) for IQuest-Q1."""

import math

import pytest
import torch
import torch_npu  # noqa: F401
from cann_ops_transformer.ops import quant_flash_attn, quant_flash_attn_metadata

from common import quant_flash_attn_golden as golden
from common import result_compare_method, test_runner


def _fp8(data):
    return (
        data.to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .to("npu")
        .view(torch.float8_e4m3fn)
    )


def _unit_scale(shape):
    return torch.full(shape, 127, dtype=torch.uint8, device="npu").view(
        torch.float8_e8m0fnu
    )


def _pack_strided_pa_nz(key_nz, value_nz, k_scale_nz, v_scale_nz):
    """Pack K, K_scale, V, V_scale into one physical buffer per page with
    non-contiguous dim0 strides, matching vllm-ascend's attention_c8_mxfp.py."""
    num_pages = key_nz.shape[0]
    parts = [
        key_nz.contiguous().view(torch.uint8).reshape(num_pages, -1),
        k_scale_nz.contiguous().view(torch.uint8).reshape(num_pages, -1),
        value_nz.contiguous().view(torch.uint8).reshape(num_pages, -1),
        v_scale_nz.contiguous().view(torch.uint8).reshape(num_pages, -1),
    ]
    offsets = []
    cur = 0
    for p in parts:
        offsets.append(cur)
        cur = ((cur + p.shape[1] + 63) // 64) * 64
    buf = torch.zeros((num_pages, cur), dtype=torch.uint8, device="npu")
    views = []
    orig_tensors = (key_nz, k_scale_nz, value_nz, v_scale_nz)
    for orig, part, off in zip(orig_tensors, parts, offsets):
        buf[:, off : off + part.shape[1]].copy_(part.to("npu"))
        inner_strides = orig.contiguous().stride()[1:]
        strides = (cur, *inner_strides)
        v = buf[:, off:].as_strided(orig.shape, strides).view(orig.dtype)
        views.append(v)
    return tuple(views)


def _select_probe_rows(q_len, window, max_probes):
    """Pick representative query rows (at most max_probes) for boundary impulses."""
    if q_len <= max_probes:
        return list(range(q_len))
    candidates = {0, 1, q_len - 2, q_len - 1}
    for mark in (13, 14, 63, 64, 127, 128, 255, 256, 511, 512, 1024, 2048):
        if mark < q_len:
            candidates.add(mark)
    if window is not None:
        for mark in (window - 2, window - 1, window, window + 1):
            if 0 <= mark < q_len:
                candidates.add(mark)
    selected = sorted(candidates)[:max_probes]
    if len(selected) < max_probes:
        step = max(1, q_len // (max_probes - len(selected) + 1))
        for r in range(0, q_len, step):
            if r not in selected:
                selected.append(r)
            if len(selected) >= max_probes:
                break
    return sorted(selected)


def _pack_pa_from_bnsd(
    k_bnsd, v_bnsd, k_scale_bnsd, v_scale_bnsd, kv_lens, block_size, layout_kv, strided=False
):
    pages_per_batch = [(length + block_size - 1) // block_size for length in kv_lens]
    total_pages = sum(pages_per_batch)
    block_table = torch.zeros((len(kv_lens), max(pages_per_batch)), dtype=torch.int32)
    cur = 0
    for b, n_pages in enumerate(pages_per_batch):
        block_table[b, :n_pages] = torch.arange(cur, cur + n_pages, dtype=torch.int32)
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
    assert k_pa.shape[0] == total_pages
    if strided and layout_kv == "PA_NZ":
        k_npu, ks_npu, v_npu, vs_npu = _pack_strided_pa_nz(k_pa, v_pa, k_scale_pa, v_scale_pa)
    else:
        k_npu = k_pa.view(torch.uint8).to("npu").view(torch.float8_e4m3fn)
        v_npu = v_pa.view(torch.uint8).to("npu").view(torch.float8_e4m3fn)
        ks_npu = k_scale_pa.view(torch.uint8).to("npu").view(torch.float8_e8m0fnu)
        vs_npu = v_scale_pa.view(torch.uint8).to("npu").view(torch.float8_e8m0fnu)
    return k_npu, v_npu, ks_npu, vs_npu, block_table.to("npu")


def _run_boundary_probe(
    q_lens,
    kv_lens,
    window,
    layout_q_descale,
    layout_kv,
    causal_mask,
    *,
    kv_heads=1,
    group=6,
    dim=128,
    block_size=512,
    strided_pa_nz=False,
    pass_neg_max_kv=False,
):
    q_heads = kv_heads * group
    total_q, total_kv = sum(q_lens), sum(kv_lens)
    value = torch.zeros((total_kv, kv_heads, dim), dtype=torch.float32)
    cu_q, cu_kv = [0], [0]
    probe_slots_per_batch = []
    max_probes = max(1, dim // 4)

    for q_len, kv_len in zip(q_lens, kv_lens):
        probe_rows = _select_probe_rows(q_len, window, max_probes)
        probe_slots_per_batch.append(probe_rows)
        for p_idx, row in enumerate(probe_rows):
            right = kv_len - q_len + row
            left = max(0, right - window + 1) if window is not None else 0
            for slot, pos in enumerate((left - 1, left, right, right + 1)):
                if 0 <= pos < kv_len:
                    value[cu_kv[-1] + pos, :, 4 * p_idx + slot] = 64.0 * torch.arange(
                        1, kv_heads + 1, dtype=torch.float32
                    )
        cu_q.append(cu_q[-1] + q_len)
        cu_kv.append(cu_kv[-1] + kv_len)

    # Vectorized exact analytical expectation for Q=0, K=0 uniform attention.
    expected = torch.zeros((total_q, q_heads, dim), dtype=torch.float64)
    expected_lse = torch.empty((q_heads, total_q), dtype=torch.float32)
    for batch, (q_len, kv_len) in enumerate(zip(q_lens, kv_lens)):
        if q_len == 0:
            continue
        v_batch = value[cu_kv[batch] : cu_kv[batch + 1]].double()
        csum = torch.zeros((kv_len + 1, kv_heads, dim), dtype=torch.float64)
        csum[1:] = torch.cumsum(v_batch, dim=0)
        rows = torch.arange(q_len)
        rights = kv_len - q_len + rows
        lefts = (
            torch.clamp(rights - window + 1, min=0)
            if window is not None
            else torch.zeros_like(rights)
        )
        counts = (rights - lefts + 1).double()
        means = (csum[rights + 1] - csum[lefts]) / counts[:, None, None]
        expected[cu_q[batch] : cu_q[batch + 1]] = means.repeat_interleave(group, dim=1)
        expected_lse[:, cu_q[batch] : cu_q[batch + 1]] = torch.log(counts).float()[None, :]

    if layout_kv == "TND":
        key = _fp8(torch.zeros_like(value))
        packed_value = _fp8(value)
        key_scale = _unit_scale((total_kv, kv_heads, dim // 64, 2))
        value_scale = _unit_scale(
            (sum((length + 63) // 64 for length in kv_lens), kv_heads, dim, 2)
        )
        options = {"cu_seqlens_kv": torch.tensor(cu_kv, dtype=torch.int32, device="npu")}
    else:
        max_kv = max(kv_lens)
        v_bnsd = torch.zeros((len(kv_lens), kv_heads, max_kv, dim), dtype=torch.float32)
        for b, kv_len in enumerate(kv_lens):
            v_bnsd[b, :, :kv_len, :] = value[cu_kv[b] : cu_kv[b + 1]].permute(1, 0, 2)
        k_bnsd = torch.zeros_like(v_bnsd).to(torch.float8_e4m3fn)
        v_bnsd_fp8 = v_bnsd.to(torch.float8_e4m3fn)
        ks_bnsd = torch.ones((len(kv_lens), kv_heads, max_kv, dim // 32), dtype=torch.float32)
        vs_bnsd = torch.ones(
            (len(kv_lens), kv_heads, math.ceil(max_kv / 32), dim), dtype=torch.float32
        )
        key, packed_value, key_scale, value_scale, block_table = _pack_pa_from_bnsd(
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
        "max_seqlen_kv": -1 if (pass_neg_max_kv and layout_kv != "TND") else max(kv_lens),
        "mask_mode": 4 if window is not None else 3,
        "win_left": window - 1 if window is not None else -1,
        "win_right": 0 if window is not None else -1,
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
        attn_mask=causal_mask,
        metadata=metadata,
        softmax_scale=dim**-0.5,
        return_softmax_lse=True,
        **shared,
        **options,
    )
    output = output.cpu()
    excluded = expected == 0
    leaked = torch.count_nonzero(output[excluded]).item()
    assert leaked == 0, f"Window-excluded V leaked into attention output ({leaked} nonzero elements)"
    test_runner.check_results(
        result_compare_method.check_result(expected.bfloat16(), output),
        result_compare_method.check_result(expected_lse, lse.cpu().reshape(q_heads, total_q)),
    )


def _cpu_swa_reference(
    q_deq_bnsd, k_deq_bnsd, v_deq_bnsd, q_lens, kv_lens, window, softmax_scale, dim
):
    """Compute both exact FP32 SWA reference and MXFP8-faithful tiled reference
    (simulating NPU's ln2-aligned max and FP8-quantized P).

    Uses window-sliced KV per Q block so long sequences (e.g. 4609x4609, 16384)
    execute quickly on CPU without allocating huge dense masks.
    """
    b, q_heads, _, _ = q_deq_bnsd.shape
    kv_heads = k_deq_bnsd.shape[1]
    group = q_heads // kv_heads
    total_q = sum(q_lens)

    out_fp32 = torch.zeros((total_q, q_heads, dim), dtype=torch.float32)
    lse_fp32 = torch.empty((q_heads, total_q), dtype=torch.float32)
    out_mxfp8 = torch.zeros((total_q, q_heads, dim), dtype=torch.float32)
    lse_mxfp8 = torch.empty((q_heads, total_q), dtype=torch.float32)

    ln2 = math.log(2.0)
    k_block = 128 if dim == 256 else 256
    q_block = 128

    q_offset = 0
    for bi, (ql, kvl) in enumerate(zip(q_lens, kv_lens)):
        if ql == 0:
            continue
        qb = q_deq_bnsd[bi, :, :ql, :].float()  # [Hq, ql, D]
        kb = k_deq_bnsd[bi, :, :kvl, :].float().repeat_interleave(group, dim=0)  # [Hq, kvl, D]
        vb = v_deq_bnsd[bi, :, :kvl, :].float().repeat_interleave(group, dim=0)  # [Hq, kvl, D]

        for qs in range(0, ql, q_block):
            qe = min(qs + q_block, ql)
            qi = qb[:, qs:qe, :]  # [Hq, qb_len, D]
            rows = torch.arange(qs, qe)
            rights = kvl - ql + rows
            lefts = (
                torch.clamp(rights - window + 1, min=0)
                if window is not None
                else torch.zeros_like(rights)
            )
            kv_min = int(lefts.min().item())
            kv_max = int(rights.max().item()) + 1

            # --- 1) Exact FP32 reference over [kv_min, kv_max) ---
            s_exact = torch.matmul(qi, kb[:, kv_min:kv_max, :].transpose(-1, -2)) * softmax_scale
            k_pos = torch.arange(kv_min, kv_max)[None, :]
            mask_exact = (k_pos < lefts[:, None]) | (k_pos > rights[:, None])
            s_exact = s_exact.masked_fill(mask_exact[None, :, :], float("-inf"))
            lse_b = torch.logsumexp(s_exact, dim=-1)  # [Hq, qb_len]
            p_exact = torch.exp(s_exact - lse_b[..., None])
            o_b = torch.matmul(p_exact, vb[:, kv_min:kv_max, :])  # [Hq, qb_len, D]
            out_fp32[q_offset + qs : q_offset + qe] = o_b.permute(1, 0, 2)
            lse_fp32[:, q_offset + qs : q_offset + qe] = lse_b

            # --- 2) MXFP8-faithful tiled reference (matches NPU P->FP8 & ceil(m/ln2)*ln2) ---
            mi = torch.full((q_heads, qe - qs, 1), -3.402823466e38, dtype=torch.float32)
            si = torch.zeros((q_heads, qe - qs, 1), dtype=torch.float32)
            oi = torch.zeros((q_heads, qe - qs, dim), dtype=torch.float32)
            tile_start = (kv_min // (2 * k_block)) * (2 * k_block)
            for ks in range(tile_start, kv_max, k_block):
                ke = min(ks + k_block, kvl)
                s_blk = torch.matmul(qi, kb[:, ks:ke, :].transpose(-1, -2)) * softmax_scale
                kp = torch.arange(ks, ke)[None, :]
                m_blk = (kp < lefts[:, None]) | (kp > rights[:, None])
                s_blk = s_blk.masked_fill(m_blk[None, :, :], float("-inf"))
                m_cur = s_blk.max(dim=-1, keepdim=True).values
                has_valid = torch.isfinite(m_cur)
                m_aligned = torch.where(has_valid, torch.ceil(m_cur / ln2) * ln2, mi)
                m_new = torch.maximum(mi, m_aligned)
                p_raw = torch.where(has_valid, torch.exp(s_blk - m_new), torch.zeros_like(s_blk))
                p_fp8 = p_raw.to(torch.float8_e4m3fn).to(torch.float32)
                rescale = torch.exp(mi - m_new)
                oi = oi * rescale + torch.matmul(p_fp8, vb[:, ks:ke, :])
                si = si * rescale + p_raw.sum(dim=-1, keepdim=True)
                mi = m_new
            out_mxfp8[q_offset + qs : q_offset + qe] = (oi / (si + 1e-20)).permute(1, 0, 2)
            lse_mxfp8[:, q_offset + qs : q_offset + qe] = (mi + torch.log(si + 1e-20)).squeeze(-1)

        q_offset += ql

    return out_fp32, lse_fp32, out_mxfp8, lse_mxfp8


@pytest.fixture(scope="module")
def causal_mask():
    return torch.triu(torch.ones((2048, 2048), dtype=torch.int8), diagonal=1).to("npu")


# ==============================================================================
# 1. Prefill (TND / USE_DN=true) exact SWA boundary & zero-leak tests
# ==============================================================================
@pytest.mark.func_rdv
@pytest.mark.ci
@pytest.mark.parametrize("layout_kv", ["PA_NZ", "PA_BNBD", "PA_BBND", "TND"])
@pytest.mark.parametrize(
    "q_lens,kv_lens,window",
    [
        ((14,), (4609,), 4096),  # IQuest-Q1 Prefill threshold (6*14=84 > 80)
        ((256,), (4609,), 4096),  # Chunked Prefill crossing multi M-tile
        ((512,), (8192,), 4096),  # Prefix-cached Chunked Prefill
        ((4609,), (4609,), 4096),  # Full Prefill crossing 4096 window boundary
        ((2048, 1, 6), (8192, 10000, 4609), 4096),  # Prefill + Decode + MTP mixed batch
        ((14,), (1025,), 128),  # Small window in TND
        ((14,), (1025,), None),  # Full causal regression in TND
    ],
)
def test_swa_prefill_tnd_boundary(q_lens, kv_lens, window, layout_kv, causal_mask):
    _run_boundary_probe(
        q_lens,
        kv_lens,
        window,
        layout_q_descale="TND",
        layout_kv=layout_kv,
        causal_mask=causal_mask,
        strided_pa_nz=(layout_kv == "PA_NZ"),
        pass_neg_max_kv=(layout_kv != "TND"),
    )


# ==============================================================================
# 2. Decode (N2TGD / USE_DN=false) extended boundary tests
# ==============================================================================
@pytest.mark.func_rdv
@pytest.mark.ci
@pytest.mark.parametrize(
    "q_lens,kv_lens,window,layout_kv,dim,block_size,strided_pa_nz,pass_neg_max_kv",
    [
        # IQuest-Q1 N2TGD upper threshold: 13 * 6 = 78 > 64 (dual AIV)
        ((13,), (4609,), 4096, "PA_NZ", 128, 512, True, True),
        # Multi M-tile in N2TGD: 32 * 6 = 192 > 128
        ((32,), (1025,), 128, "PA_NZ", 128, 512, True, True),
        # Long KV FlashDecode Split-KV
        ((6,), (16384,), 4096, "PA_NZ", 128, 512, True, True),
        # Multi-batch mixed lengths (<win, ==win, >win, >>win) + CUDAGraph 0-len tail slots
        ((1, 6, 6, 1, 0, 0), (512, 4096, 4609, 10240, 1, 1), 4096, "PA_NZ", 128, 512, True, True),
        # Missing KV layout PA_BBND
        ((6,), (4609,), 4096, "PA_BBND", 128, 512, False, True),
        # Smaller page size block_size=128
        ((6,), (1025,), 300, "PA_NZ", 128, 128, False, True),
        # Different head_dim templates: D=64 and D=256 (s2BaseSize=256, s2SplitSize=128)
        ((6,), (1025,), 300, "PA_NZ", 64, 512, False, False),
        ((6,), (1025,), 300, "PA_NZ", 256, 512, False, False),
    ],
)
def test_swa_decode_n2tgd_extended_boundary(
    q_lens,
    kv_lens,
    window,
    layout_kv,
    dim,
    block_size,
    strided_pa_nz,
    pass_neg_max_kv,
    causal_mask,
):
    _run_boundary_probe(
        q_lens,
        kv_lens,
        window,
        layout_q_descale="N2TGD",
        layout_kv=layout_kv,
        causal_mask=causal_mask,
        dim=dim,
        block_size=block_size,
        strided_pa_nz=strided_pa_nz,
        pass_neg_max_kv=pass_neg_max_kv,
    )


# ==============================================================================
# 3. Realistic non-zero MXFP8 numerical accuracy (Prefill + Decode + LSE/Sink)
# ==============================================================================
@pytest.mark.func_rdv
@pytest.mark.ci
@pytest.mark.parametrize(
    "q_lens,kv_lens,window,layout_q_descale,layout_kv,dim,strided_pa_nz,static_v_scale",
    [
        # --- Decode (N2TGD) IQuest-Q1 scenarios ---
        ((1,), (4609,), 4096, "N2TGD", "PA_NZ", 128, True, True),
        ((6,), (4609,), 4096, "N2TGD", "PA_NZ", 128, True, True),
        ((6,), (16384,), 4096, "N2TGD", "PA_NZ", 128, True, True),
        ((13,), (4609,), 4096, "N2TGD", "PA_NZ", 128, True, False),
        ((6,), (1025,), 128, "N2TGD", "PA_NZ", 128, False, False),
        ((1, 6, 6, 1), (512, 4096, 4609, 8192), 4096, "N2TGD", "PA_NZ", 128, True, True),
        ((6,), (4609,), 4096, "N2TGD", "PA_BNBD", 128, False, False),
        ((6,), (4609,), 4096, "N2TGD", "PA_BBND", 128, False, False),
        ((6,), (4609,), 4096, "N2TGD", "TND", 128, False, False),
        ((6,), (1025,), 300, "N2TGD", "PA_NZ", 256, False, False),
        # --- Prefill (TND / USE_DN=true) IQuest-Q1 scenarios ---
        ((14,), (4609,), 4096, "TND", "PA_NZ", 128, True, True),
        ((256,), (4609,), 4096, "TND", "PA_NZ", 128, True, True),
        ((512,), (8192,), 4096, "TND", "PA_NZ", 128, True, True),
        ((4609,), (4609,), 4096, "TND", "PA_NZ", 128, True, True),
        ((256, 1, 6), (4609, 8192, 5000), 4096, "TND", "PA_NZ", 128, True, True),
        ((256,), (4609,), 4096, "TND", "TND", 128, False, False),
    ],
)
def test_swa_mxfp8_numerical_accuracy(
    q_lens,
    kv_lens,
    window,
    layout_q_descale,
    layout_kv,
    dim,
    strided_pa_nz,
    static_v_scale,
    causal_mask,
):
    kv_heads, group, block_size = 1, 6, 512
    q_heads = kv_heads * group
    batch = len(q_lens)
    max_q, max_kv = max(q_lens), max(kv_lens)
    softmax_scale = dim**-0.5

    gen = torch.Generator(device="cpu").manual_seed(20261125 + sum(q_lens) + sum(kv_lens))
    # Vary per-group magnitudes so E8M0 block scales span multiple exponents.
    q_raw = torch.randn((batch, q_heads, max_q, dim), generator=gen, dtype=torch.float32)
    k_raw = torch.randn((batch, kv_heads, max_kv, dim), generator=gen, dtype=torch.float32)
    v_raw = torch.randn((batch, kv_heads, max_kv, dim), generator=gen, dtype=torch.float32)
    group_gain = torch.tensor([0.25, 1.0, 2.0, 0.5] * (dim // 128), dtype=torch.float32).repeat_interleave(32)
    q_raw = q_raw * group_gain
    k_raw = k_raw * group_gain
    v_raw = v_raw * (0.5 + torch.linspace(0.0, 1.5, dim))

    q_scale_bnsd = golden.get_mxfp8_per_token_group_quant_scale(q_raw, torch.float8_e4m3fn)
    k_scale_bnsd = golden.get_mxfp8_per_token_group_quant_scale(k_raw, torch.float8_e4m3fn)
    if static_v_scale:
        # Match IQuest-Q1's static per-channel V quantization (power-of-two per-channel scale).
        ch_max = v_raw.abs().amax(dim=(0, 2), keepdim=True).clamp(min=1e-6)
        ch_exp = torch.floor(torch.log2(ch_max)) - 8.0
        v_scale_bnsd = (2.0**ch_exp).expand(batch, kv_heads, math.ceil(max_kv / 32), dim).contiguous()
    else:
        v_scale_bnsd = golden.get_mxfp8_per_channel_group_quant_scale(v_raw, torch.float8_e4m3fn)

    fp8_max = 448.0
    q_fp8_bnsd = (
        golden.mxfp8_per_token_group_quant(q_raw, q_scale_bnsd)
        .clamp(-fp8_max, fp8_max)
        .to(torch.float8_e4m3fn)
    )
    k_fp8_bnsd = (
        golden.mxfp8_per_token_group_quant(k_raw, k_scale_bnsd)
        .clamp(-fp8_max, fp8_max)
        .to(torch.float8_e4m3fn)
    )
    v_fp8_bnsd = (
        golden.mxfp8_per_channel_group_quant(v_raw, v_scale_bnsd)
        .clamp(-fp8_max, fp8_max)
        .to(torch.float8_e4m3fn)
    )

    q_deq_bnsd = q_fp8_bnsd.float() * q_scale_bnsd.repeat_interleave(32, dim=-1)[..., :dim]
    k_deq_bnsd = k_fp8_bnsd.float() * k_scale_bnsd.repeat_interleave(32, dim=-1)[..., :dim]
    v_deq_bnsd = v_fp8_bnsd.float() * v_scale_bnsd.repeat_interleave(32, dim=2)[:, :, :max_kv, :]

    out_fp32, lse_fp32, out_mxfp8, lse_mxfp8 = _cpu_swa_reference(
        q_deq_bnsd, k_deq_bnsd, v_deq_bnsd, q_lens, kv_lens, window, softmax_scale, dim
    )

    cu_q = [0]
    for ql in q_lens:
        cu_q.append(cu_q[-1] + ql)
    cu_kv = [0]
    for kvl in kv_lens:
        cu_kv.append(cu_kv[-1] + kvl)

    q_tnd = golden.convert_q_bnsd_to_layout(q_fp8_bnsd, q_lens, "TND", cu_seqlens=cu_q)
    q_scale_tnd = golden._convert_q_scale_bnsd_to_tnd(q_scale_bnsd, q_lens, cu_seqlens=cu_q)
    if layout_q_descale == "N2TGD":
        q_scale_layout = golden.convert_q_scale_tnd_to_n2tgd_layout(q_scale_tnd, kv_heads)
    else:
        q_scale_layout = q_scale_tnd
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
        k_npu, v_npu, ks_npu, vs_npu, block_table = _pack_pa_from_bnsd(
            k_fp8_bnsd,
            v_fp8_bnsd,
            k_scale_bnsd,
            v_scale_bnsd,
            kv_lens,
            block_size,
            layout_kv,
            strided=strided_pa_nz,
        )
        options = {
            "block_table": block_table,
            "seqused_kv": torch.tensor(kv_lens, dtype=torch.int32, device="npu"),
        }

    shared = {
        "cu_seqlens_q": torch.tensor(cu_q, dtype=torch.int32, device="npu"),
        "max_seqlen_q": max_q,
        "max_seqlen_kv": -1 if layout_kv != "TND" else max_kv,
        "mask_mode": 4,
        "win_left": window - 1,
        "win_right": 0,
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
        attn_mask=causal_mask,
        metadata=metadata,
        softmax_scale=softmax_scale,
        return_softmax_lse=True,
        **shared,
        **options,
    )
    npu_out_cpu = npu_out.cpu()
    npu_lse_cpu = npu_lse.cpu().reshape(q_heads, sum(q_lens))

    assert torch.isfinite(npu_out_cpu).all(), "Non-finite values in NPU attention output"
    assert torch.isfinite(npu_lse_cpu).all(), "Non-finite values in NPU LSE"

    # 1) LSE is Split-KV invariant: enforce repo's strict comparator vs exact FP32.
    lse_res = result_compare_method.check_result(lse_fp32, npu_lse_cpu)
    test_runner.check_results(("Pass", 100.0, 0.0), lse_res)
    lse_max_diff = (npu_lse_cpu - lse_fp32).abs().max().item()
    assert lse_max_diff < 0.01, f"LSE max abs diff vs exact FP32 too high: {lse_max_diff:.6f}"

    # 2) Compare against single-core MXFP8 CPU golden. On long Prefill (>1024)
    # FlashDecode splits KV across AICores with independent local maxes, which
    # changes FP8 P rounding slightly without hurting accuracy vs exact FP32.
    out_res = result_compare_method.check_result(out_mxfp8.bfloat16(), npu_out_cpu)
    if max_q <= 1024:
        test_runner.check_results(out_res, None)
    else:
        cos_mx = torch.nn.functional.cosine_similarity(
            out_mxfp8.flatten().unsqueeze(0), npu_out_cpu.float().flatten().unsqueeze(0)
        ).item()
        assert cos_mx >= 0.9995, f"Output cosine vs MXFP8 golden too low: {cos_mx:.6f}"

    # 3) Independent exact FP32 reference check (global + worst per-row cosine + MAE parity)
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

    # 4) Downstream sink-attention rescaling sensitivity (matches IQuest-Q1 qfa_sink_apply)
    sink_logit = torch.full_like(lse_fp32, 4.0)
    sink_ref = out_fp32 * (1.0 / (1.0 + torch.exp(sink_logit - lse_fp32))).T.unsqueeze(-1)
    sink_npu = npu_f32 * (1.0 / (1.0 + torch.exp(sink_logit - npu_lse_cpu))).T.unsqueeze(-1)
    sink_cos = torch.nn.functional.cosine_similarity(
        sink_ref.flatten().unsqueeze(0), sink_npu.flatten().unsqueeze(0)
    ).item()
    sink_row_cos_min = torch.nn.functional.cosine_similarity(sink_ref, sink_npu, dim=-1).min().item()
    assert sink_cos >= 0.999, f"Sink-folded output cosine too low: {sink_cos:.6f}"
    assert sink_row_cos_min >= 0.995, f"Worst per-row sink-folded cosine too low: {sink_row_cos_min:.6f}"


# ==============================================================================
# 4. Known Prefill (TND) edge defect tracker: win_left=0 (window=1)
# ==============================================================================
@pytest.mark.func_rdv
@pytest.mark.xfail(
    strict=True,
    reason="ComputeMaskLineDN gates BAND on preTokens > 0, dropping left mask when win_left=0 (window=1)",
)
def test_swa_prefill_tnd_window_one_known_bug(causal_mask):
    _run_boundary_probe(
        (14,),
        (1025,),
        1,
        layout_q_descale="TND",
        layout_kv="PA_NZ",
        causal_mask=causal_mask,
        strided_pa_nz=True,
        pass_neg_max_kv=True,
    )
