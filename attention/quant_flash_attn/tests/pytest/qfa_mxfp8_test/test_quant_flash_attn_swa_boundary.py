# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check exact SWA membership with zero logits and boundary impulses in V."""

import math

import pytest
import torch
import torch_npu  # noqa: F401
from cann_ops_transformer.ops import quant_flash_attn, quant_flash_attn_metadata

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


@pytest.fixture(scope="module")
def causal_mask():
    return torch.triu(torch.ones((2048, 2048), dtype=torch.int8), diagonal=1).to("npu")


@pytest.mark.func_rdv
@pytest.mark.ci
@pytest.mark.parametrize("layout_kv", ["TND", "PA_BNBD", "PA_NZ"])
@pytest.mark.parametrize("kv_heads", [1, 2])
@pytest.mark.parametrize(
    "q_lens,kv_lens,window",
    [
        ((1,), (1025,), 128),
        ((6,), (1025,), 300),
        ((6,), (4609,), 4096),
        ((1,), (1026,), 1),
        ((3,), (1537,), 127),
        ((2,), (2048,), 129),
        ((6,), (1025,), 2048),
        ((1, 6), (1025, 4609), 128),
        ((6,), (1025,), None),  # Preserve the Full causal path.
    ],
)
def test_n2tgd_window_membership(
    q_lens, kv_lens, window, kv_heads, layout_kv, causal_mask
):
    dim, group, block_size = 128, 6, 512
    q_heads = kv_heads * group
    total_q, total_kv = sum(q_lens), sum(kv_lens)
    value = torch.zeros((total_kv, kv_heads, dim), dtype=torch.float32)
    cu_q, cu_kv = [0], [0]
    for q_len, kv_len in zip(q_lens, kv_lens):
        for row in range(q_len):
            right = kv_len - q_len + row
            left = max(0, right - window + 1) if window is not None else 0
            for slot, pos in enumerate((left - 1, left, right, right + 1)):
                if 0 <= pos < kv_len:
                    value[cu_kv[-1] + pos, :, 4 * row + slot] = 64 * torch.arange(
                        1, kv_heads + 1
                    )
        cu_q.append(cu_q[-1] + q_len)
        cu_kv.append(cu_kv[-1] + kv_len)

    # Q=0 makes attention uniform over exactly the permitted tokens. The
    # expected result needs neither an FP8 quantizer nor a QFA-style mask.
    expected = torch.zeros((total_q, q_heads, dim), dtype=torch.float64)
    expected_lse = torch.empty((q_heads, total_q), dtype=torch.float32)
    for batch, (q_len, kv_len) in enumerate(zip(q_lens, kv_lens)):
        for row in range(q_len):
            right = kv_len - q_len + row
            left = max(0, right - window + 1) if window is not None else 0
            mean = (
                value[cu_kv[batch] + left : cu_kv[batch] + right + 1].double().mean(0)
            )
            expected[cu_q[batch] + row] = mean.repeat_interleave(group, dim=0)
            expected_lse[:, cu_q[batch] + row] = math.log(right - left + 1)

    options = {"cu_seqlens_kv": torch.tensor(cu_kv, dtype=torch.int32, device="npu")}
    if layout_kv == "TND":
        key = _fp8(torch.zeros_like(value))
        packed_value = _fp8(value)
        key_scale = _unit_scale((total_kv, kv_heads, dim // 64, 2))
        value_scale = _unit_scale(
            (sum((length + 63) // 64 for length in kv_lens), kv_heads, dim, 2)
        )
    else:
        pages = [(length + block_size - 1) // block_size for length in kv_lens]
        page_value = torch.zeros((sum(pages), block_size, kv_heads, dim))
        block_table = torch.zeros((len(pages), max(pages)), dtype=torch.int32)
        page_start = 0
        for batch, (kv_len, num_pages) in enumerate(zip(kv_lens, pages)):
            page_value.flatten(0, 1)[
                page_start * block_size : page_start * block_size + kv_len
            ] = value[cu_kv[batch] : cu_kv[batch + 1]]
            block_table[batch, :num_pages] = torch.arange(
                page_start, page_start + num_pages
            )
            page_start += num_pages
        options = {
            "block_table": block_table.to("npu"),
            "seqused_kv": torch.tensor(kv_lens, dtype=torch.int32, device="npu"),
        }
        if layout_kv == "PA_NZ":
            page_value = (
                page_value.view(-1, block_size, kv_heads, dim // 32, 32)
                .permute(0, 2, 3, 1, 4)
                .contiguous()
            )
            key_scale = _unit_scale(
                (sum(pages), kv_heads, block_size // 16, dim // 64, 16, 2)
            )
            value_scale = _unit_scale(
                (sum(pages), kv_heads, dim // 16, block_size // 64, 16, 2)
            )
        else:
            page_value = page_value.permute(0, 2, 1, 3).contiguous()
            key_scale = _unit_scale((sum(pages), kv_heads, block_size, dim // 64, 2))
            value_scale = _unit_scale((sum(pages), kv_heads, block_size // 64, dim, 2))
        key, packed_value = _fp8(torch.zeros_like(page_value)), _fp8(page_value)

    shared = {
        "cu_seqlens_q": torch.tensor(cu_q, dtype=torch.int32, device="npu"),
        "max_seqlen_q": max(q_lens),
        "max_seqlen_kv": max(kv_lens),
        "mask_mode": 4 if window is not None else 3,
        "win_left": window - 1 if window is not None else -1,
        "win_right": 0 if window is not None else -1,
        "layout_q": "TND",
        "layout_q_descale": "N2TGD",
        "layout_kv": layout_kv,
        "layout_out": "TND",
    }
    lengths = {name: data for name, data in options.items() if name != "block_table"}
    metadata = quant_flash_attn_metadata(q_heads, kv_heads, dim, 1, **shared, **lengths)
    output, lse = quant_flash_attn(
        _fp8(torch.zeros((total_q, q_heads, dim))),
        key,
        packed_value,
        _unit_scale((kv_heads, total_q, group, dim // 64, 2)),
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
    # Any nonzero output at an analytically excluded position is a mask leak;
    # do not hide sparse leakage in the aggregate comparison tolerance.
    excluded = expected == 0
    assert torch.count_nonzero(output[excluded]).item() == 0, (
        "Window-excluded V leaked into attention output"
    )
    test_runner.check_results(
        result_compare_method.check_result(expected.bfloat16(), output),
        result_compare_method.check_result(
            expected_lse, lse.cpu().reshape(q_heads, total_q)
        ),
    )
