# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""SWA accuracy for speculative decoding with five draft tokens per request.

Every request has q_len=6, KV heads=1, GQA group=6, and head_dim=128.
KV lengths include the six query tokens and differ between requests.
The causal window contains at most 4096 tokens, including the current token.

Reuse the nonzero random MXFP8 input generation and independent CPU attention
references in test_quant_flash_attn_swa_accuracy.py. They compute QK^T, the SWA
mask, softmax, and PV, and check output/LSE against exact FP32 attention and
the MXFP8 reference. PA_NZ also exercises the strided cache layout.

Run: python3 -m pytest -vv test_quant_flash_attn_swa_mtp5_accuracy.py
"""

import pytest
import torch

from test_quant_flash_attn_swa_accuracy import (
    test_swa_mxfp8_numerical_accuracy as _run_accuracy,
)


@pytest.fixture(scope="module")
def causal_mask():
    return torch.triu(torch.ones((2048, 2048), dtype=torch.int8), diagonal=1).to("npu")


@pytest.mark.func_rdv
@pytest.mark.ci
@pytest.mark.parametrize("layout_kv", ["PA_NZ", "PA_BNBD", "TND"])
@pytest.mark.parametrize(
    "kv_lens",
    [
        pytest.param(
            (4095, 4096, 4097, 4607, 4608, 4609),
            id="batch6-window-page-edges",
        ),
        pytest.param(
            (1025, 4609, 8192, 16384, 32768, 65536),
            id="batch6-mixed-kv-to-64k",
        ),
        pytest.param(
            (
                512, 1025, 4095, 4096, 4097, 4609, 8191, 8192,
                8193, 12289, 16383, 16384, 16385, 24577, 32768, 65536,
            ),
            id="batch16-mixed-kv-to-64k",
        ),
    ],
)
def test_swa_mtp5_variable_kv_accuracy(kv_lens, layout_kv, causal_mask):
    _run_accuracy(
        q_lens=(6,) * len(kv_lens),
        kv_lens=kv_lens,
        window=4096,
        layout_q_descale="N2TGD",
        layout_kv=layout_kv,
        dim=128,
        strided_pa_nz=(layout_kv == "PA_NZ"),
        static_v_scale=True,
        causal_mask=causal_mask,
    )
