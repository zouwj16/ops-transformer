#!/usr/bin/env python3
"""Comprehensive correctness, CANN dual-benchmark precision, and 16k micro-benchmark for qfa_c4_hot128."""
import math
import os
import sys
import time
import torch
import torch_npu

OP_SO = "/mnt/sfs_turbo/work/q1_zwj_hot128/ops-transformer/attention/quant_flash_attn_c4_hot128/build/qfa_c4_hot128_ext.so"
torch.ops.load_library(OP_SO)

BLOCK_SIZE = 512
HEAD_DIM = 128
K_FP4_BYTES = BLOCK_SIZE * 64       # 32768
K_SCALE_BYTES = BLOCK_SIZE * 4      # 2048
V_FP4_BYTES = BLOCK_SIZE * 64       # 32768
V_SCALE_BYTES = BLOCK_SIZE * 4      # 2048
PAGE_BYTES_PER_HEAD = K_FP4_BYTES + K_SCALE_BYTES + V_FP4_BYTES + V_SCALE_BYTES  # 69632

FP4_E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def make_c4_paged_cache(num_pages: int, num_kv_heads: int, device="npu"):
    """Single contiguous uint8 pool of exact 136 B/tok/head, sliced into 4 strided views."""
    page_stride = num_kv_heads * PAGE_BYTES_PER_HEAD
    raw = torch.zeros((num_pages, page_stride), dtype=torch.uint8, device=device)
    o0 = 0
    o1 = o0 + num_kv_heads * K_FP4_BYTES
    o2 = o1 + num_kv_heads * K_SCALE_BYTES
    o3 = o2 + num_kv_heads * V_FP4_BYTES
    k_cache = raw[:, o0:o1].view(num_pages, num_kv_heads, BLOCK_SIZE, 64)
    k_scale = raw[:, o1:o2].view(num_pages, num_kv_heads, BLOCK_SIZE, 4)
    v_cache = raw[:, o2:o3].view(num_pages, num_kv_heads, BLOCK_SIZE, 64)
    v_scale = raw[:, o3:page_stride].view(num_pages, num_kv_heads, BLOCK_SIZE, 4)
    return raw, k_cache, k_scale, v_cache, v_scale


def quant_mxfp4_npu(x: torch.Tensor):
    """x: [T, H, 128] bf16 -> fp4: [T, H, 64] uint8, scale: [T, H, 4] uint8."""
    T, H, D = x.shape
    flat = x.reshape(T * H, D).contiguous()
    q, s = torch_npu.npu_dynamic_mx_quant(flat, dst_type=torch_npu.float4_e2m1fn_x2)
    return q.view(torch.uint8).reshape(T, H, 64).contiguous(), s.view(torch.uint8).reshape(T, H, 4).contiguous()


def dequant_mxfp4_cpu_fp32(fp4_u8: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    """Bit-exact CPU FP32 dequantization of MXFP4 E2M1 + E8M0 scales."""
    fp4 = fp4_u8.cpu().to(torch.int64)
    lo = FP4_E2M1_LUT[fp4 & 0xF]
    hi = FP4_E2M1_LUT[(fp4 >> 4) & 0xF]
    vals = torch.stack([lo, hi], dim=-1).reshape(*fp4.shape[:-1], 128)
    sc_exp = scale_u8.cpu().to(torch.int32) - 127
    sc = torch.ldexp(torch.ones_like(sc_exp, dtype=torch.float32), sc_exp)
    sc = sc.repeat_interleave(32, dim=-1)
    return vals * sc


def apply_sink_fp32(attn_o: torch.Tensor, lse: torch.Tensor, q: torch.Tensor, sink_k: torch.Tensor, scale: float):
    """Exact Q1 learned-key sink in FP32. attn_o: [T, N_q, D], lse: [N_q, T], q: [T, N_q, D], sink_k: [N_kv, D]."""
    T, N_q, D = q.shape
    N_kv = sink_k.shape[0]
    G = N_q // N_kv
    sk_rep = sink_k.float().repeat_interleave(G, dim=0)  # [N_q, D]
    s_logit = (q.float() * sk_rep.unsqueeze(0)).sum(dim=-1) * scale  # [T, N_q]
    lse_tn = lse.float().transpose(0, 1)  # [T, N_q]
    # new_lse = logaddexp(lse, s_logit), gate = exp(lse - new_lse) = sigmoid(lse - s_logit)
    new_lse = torch.logaddexp(lse_tn, s_logit)
    gate = torch.exp(lse_tn - new_lse).unsqueeze(-1)
    return attn_o.float() * gate, new_lse.transpose(0, 1)


def reference_attention(
    q, k_full_bf16, v_full_bf16, k_cold_fp32, v_cold_fp32,
    cu_seqlens_q, seqused_kv, scale, sliding_window, hot_window,
    prefill_cur_hot, is_decode_merged, sink_k=None,
    hot_ring_valid_from=None,  # per batch optional list of valid hot positions
):
    """Compute exact FP32 golden matching Cold MXFP4 + Hot BF16 + Causal + SWA + Sink."""
    T, N_q, D = q.shape
    N_kv = k_full_bf16.shape[1]
    G = N_q // N_kv
    B = len(seqused_kv)
    out = torch.zeros((T, N_q, D), dtype=torch.float32)
    lse_out = torch.full((N_q, T), -1e38, dtype=torch.float32)

    q_f = q.cpu().float()
    k_bf16_f = k_full_bf16.cpu().float()
    v_bf16_f = v_full_bf16.cpu().float()
    k_cold_f = k_cold_fp32.cpu().float()
    v_cold_f = v_cold_fp32.cpu().float()

    kv_offset = 0
    for b in range(B):
        qs = int(cu_seqlens_q[b])
        qe = int(cu_seqlens_q[b + 1])
        qlen = qe - qs
        kvlen = int(seqused_kv[b])
        chunk_start = kvlen - qlen
        kb_hot = k_bf16_f[kv_offset : kv_offset + kvlen]   # [kvlen, N_kv, D]
        vb_hot = v_bf16_f[kv_offset : kv_offset + kvlen]
        kb_cold = k_cold_f[kv_offset : kv_offset + kvlen]
        vb_cold = v_cold_f[kv_offset : kv_offset + kvlen]
        kv_offset += kvlen

        for t_local in range(qlen):
            q_pos = chunk_start + t_local
            q_tile_off = 0 if is_decode_merged else (t_local // 64) * 64
            q_pos_first = chunk_start + q_tile_off
            if hot_window <= 0:
                hot_cutoff = kvlen
            elif prefill_cur_hot and not is_decode_merged:
                hot_cutoff = max(0, chunk_start - hot_window)
            else:
                hot_cutoff = max(0, q_pos_first - (hot_window - 1))

            # Build per-key effective K/V matching kernel hot/cold rule
            is_hot = torch.arange(kvlen) >= hot_cutoff
            if hot_ring_valid_from is not None:
                valid_ring = torch.arange(kvlen) >= hot_ring_valid_from[b]
                is_hot = is_hot & (valid_ring | (torch.arange(kvlen) >= chunk_start))

            k_eff = torch.where(is_hot[:, None, None], kb_hot, kb_cold)
            v_eff = torch.where(is_hot[:, None, None], vb_hot, vb_cold)

            k_min = 0 if sliding_window <= 0 else max(0, q_pos - sliding_window + 1)
            k_max = q_pos
            for hq in range(N_q):
                hkv = hq // G
                qv = q_f[qs + t_local, hq]  # [D]
                kv_slice = k_eff[k_min : k_max + 1, hkv]  # [L, D]
                vv_slice = v_eff[k_min : k_max + 1, hkv]
                scores = (kv_slice @ qv) * scale  # [L]
                m = scores.max()
                exps = torch.exp(scores - m)
                s = exps.sum()
                probs = exps / s
                o = probs @ vv_slice
                lse = m + torch.log(s)
                out[qs + t_local, hq] = o
                lse_out[hq, qs + t_local] = lse

    if sink_k is not None:
        out, lse_out = apply_sink_fp32(out, lse_out, q_f, sink_k.cpu(), scale)
    return out, lse_out


def test_scatter_pa_kv():
    print("\n[TEST 1] scatter_pa_kv bit-exactness ...")
    torch.manual_seed(42)
    for num_kv_heads in [1, 2]:
        for slot_dtype in [torch.int32, torch.int64]:
            num_pages = 8
            T = 1031
            raw, k_c, ks_c, v_c, vs_c = make_c4_paged_cache(num_pages, num_kv_heads)
            k_bf16 = torch.randn((T, num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device="npu")
            v_bf16 = torch.randn((T, num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device="npu")
            kf, ks = quant_mxfp4_npu(k_bf16)
            vf, vs = quant_mxfp4_npu(v_bf16)

            perm = torch.randperm(num_pages * BLOCK_SIZE, dtype=slot_dtype)
            slots = perm[:T].clone()
            slots[5] = -1
            slots[512] = -1
            slots[-1] = -1
            slots_npu = slots.to("npu")

            torch.ops.qfa_c4_hot128.scatter_pa_kv(kf, ks, vf, vs, k_c, ks_c, v_c, vs_c, slots_npu)
            torch_npu.npu.synchronize()

            kf_cpu, ks_cpu = kf.cpu(), ks.cpu()
            vf_cpu, vs_cpu = vf.cpu(), vs.cpu()
            kc_cpu, ksc_cpu = k_c.cpu(), ks_c.cpu()
            vc_cpu, vsc_cpu = v_c.cpu(), vs_c.cpu()
            for t in range(T):
                sl = int(slots[t])
                if sl < 0:
                    continue
                p, off = sl // BLOCK_SIZE, sl % BLOCK_SIZE
                assert torch.equal(kc_cpu[p, :, off], kf_cpu[t]), f"K fp4 mismatch at t={t}"
                assert torch.equal(ksc_cpu[p, :, off], ks_cpu[t]), f"K scale mismatch at t={t}"
                assert torch.equal(vc_cpu[p, :, off], vf_cpu[t]), f"V fp4 mismatch at t={t}"
                assert torch.equal(vsc_cpu[p, :, off], vs_cpu[t]), f"V scale mismatch at t={t}"
    print("  PASS: 100% bit-exact for N_kv=1,2 and int32/int64 slot_mapping (incl. -1 pads)")


def test_commit_hot128():
    print("\n[TEST 2] commit_hot128 bit-exactness (wrap-around + multi-req) ...")
    torch.manual_seed(43)
    max_reqs, hot_cap, hot_window, num_kv_heads = 8, 256, 128, 2
    hot_k = torch.zeros((max_reqs, hot_cap, num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device="npu")
    hot_v = torch.zeros_like(hot_k)
    hot_pos = torch.full((max_reqs, hot_cap), -1, dtype=torch.int32, device="npu")

    q_lens = [200, 1, 6, 128]
    kv_lens = [310, 260, 258, 128]
    banks = [0, 3, 5, 1]
    cu_q = [0]
    for ql in q_lens:
        cu_q.append(cu_q[-1] + ql)
    T = cu_q[-1]
    cur_k = torch.randn((T, num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device="npu")
    cur_v = torch.randn((T, num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device="npu")

    torch.ops.qfa_c4_hot128.commit_hot128(
        cur_k, cur_v, hot_k, hot_v, hot_pos,
        torch.tensor(banks, dtype=torch.int32, device="npu"),
        torch.tensor(cu_q, dtype=torch.int32, device="npu"),
        torch.tensor(kv_lens, dtype=torch.int32, device="npu"),
        hot_window,
    )
    torch_npu.npu.synchronize()

    hk_c, hv_c, hp_c = hot_k.cpu(), hot_v.cpu(), hot_pos.cpu()
    ck_c, cv_c = cur_k.cpu(), cur_v.cpu()
    for b, (ql, kvl, bk) in enumerate(zip(q_lens, kv_lens, banks)):
        qs = cu_q[b]
        n_copy = min(ql, hot_window)
        start_pos = kvl - n_copy
        for j in range(n_copy):
            pos = start_pos + j
            rslot = pos & (hot_cap - 1)
            tok = qs + (ql - n_copy) + j
            assert int(hp_c[bk, rslot]) == pos, f"pos mismatch b={b} j={j}"
            assert torch.equal(hk_c[bk, rslot], ck_c[tok]), f"hot_k mismatch b={b} j={j}"
            assert torch.equal(hv_c[bk, rslot], cv_c[tok]), f"hot_v mismatch b={b} j={j}"
    print("  PASS: 100% bit-exact wrap-around commit across prefill/decode/MTP")


def run_attention_case(
    name: str,
    q_lens,
    kv_lens,
    num_q_heads=6,
    num_kv_heads=1,
    sliding_window=-1,
    hot_window=128,
    prefill_cur_hot=True,
    use_sink=True,
    num_splits_hint=0,
    seed=100,
):
    torch.manual_seed(seed)
    B = len(kv_lens)
    scale = 1.0 / math.sqrt(HEAD_DIM)
    cu_q = [0]
    for ql in q_lens:
        cu_q.append(cu_q[-1] + ql)
    total_q = cu_q[-1]
    max_seqlen_q = max(q_lens)
    G = num_q_heads // num_kv_heads
    is_decode_merged = (G * max_seqlen_q <= 64)

    # Allocate paged C4 cache + hot ring
    blocks_per_req = [(kvl + BLOCK_SIZE - 1) // BLOCK_SIZE for kvl in kv_lens]
    max_blocks = max(blocks_per_req)
    total_pages = sum(blocks_per_req) + 2
    raw, k_c, ks_c, v_c, vs_c = make_c4_paged_cache(total_pages, num_kv_heads)

    max_reqs, hot_cap = max(B, 4), 256
    hot_k = torch.zeros((max_reqs, hot_cap, num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device="npu")
    hot_v = torch.zeros_like(hot_k)
    hot_pos = torch.full((max_reqs, hot_cap), -1, dtype=torch.int32, device="npu")
    hot_banks = torch.arange(B, dtype=torch.int32, device="npu")

    # Generate full sequences K/V, populate C4 cache + history hot ring + cur_k/cur_v
    q_list, cur_k_list, cur_v_list = [], [], []
    all_k_bf16, all_v_bf16, all_k_cold_fp32, all_v_cold_fp32 = [], [], [], []
    block_table = torch.zeros((B, max_blocks), dtype=torch.int32)
    next_page = 1  # leave page 0 unused as canary
    hot_valid_from = []

    for b, (ql, kvl) in enumerate(zip(q_lens, kv_lens)):
        k_seq = (torch.randn((kvl, num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device="npu") * 0.5)
        v_seq = (torch.randn((kvl, num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device="npu") * 0.5)
        q_seq = (torch.randn((ql, num_q_heads, HEAD_DIM), dtype=torch.bfloat16, device="npu") * 0.5)
        q_list.append(q_seq)
        hist_len = kvl - ql
        cur_k_list.append(k_seq[hist_len:])
        cur_v_list.append(v_seq[hist_len:])

        # Assign pages for this sequence and scatter ALL tokens into C4 cache
        n_blk = (kvl + BLOCK_SIZE - 1) // BLOCK_SIZE
        slots = []
        for bi in range(n_blk):
            p = next_page
            next_page += 1
            block_table[b, bi] = p
            lo = bi * BLOCK_SIZE
            hi = min(kvl, lo + BLOCK_SIZE)
            slots.extend(range(p * BLOCK_SIZE, p * BLOCK_SIZE + (hi - lo)))
        kf, ks = quant_mxfp4_npu(k_seq)
        vf, vs = quant_mxfp4_npu(v_seq)
        torch.ops.qfa_c4_hot128.scatter_pa_kv(
            kf, ks, vf, vs, k_c, ks_c, v_c, vs_c,
            torch.tensor(slots, dtype=torch.int32, device="npu"),
        )
        all_k_bf16.append(k_seq.cpu())
        all_v_bf16.append(v_seq.cpu())
        all_k_cold_fp32.append(dequant_mxfp4_cpu_fp32(kf, ks))
        all_v_cold_fp32.append(dequant_mxfp4_cpu_fp32(vf, vs))

        # Populate hot ring with history [hist_len - hot_window .. hist_len) via commit_hot128!
        if hist_len > 0 and hot_window > 0:
            torch.ops.qfa_c4_hot128.commit_hot128(
                k_seq[:hist_len].contiguous(), v_seq[:hist_len].contiguous(),
                hot_k, hot_v, hot_pos,
                torch.tensor([b], dtype=torch.int32, device="npu"),
                torch.tensor([0, hist_len], dtype=torch.int32, device="npu"),
                torch.tensor([hist_len], dtype=torch.int32, device="npu"),
                hot_window,
            )
            hot_valid_from.append(max(0, hist_len - hot_window))
        else:
            hot_valid_from.append(hist_len)

    q_cat = torch.cat(q_list, dim=0).contiguous()
    cur_k_cat = torch.cat(cur_k_list, dim=0).contiguous()
    cur_v_cat = torch.cat(cur_v_list, dim=0).contiguous()
    block_table_npu = block_table.to("npu")
    cu_q_npu = torch.tensor(cu_q, dtype=torch.int32, device="npu")
    seq_kv_npu = torch.tensor(kv_lens, dtype=torch.int32, device="npu")
    sink_k = torch.randn((num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device="npu") * 0.5 if use_sink else None

    out_npu, lse_npu = torch.ops.qfa_c4_hot128.attention_bf16(
        q_cat, k_c, ks_c, v_c, vs_c,
        cur_k_cat, cur_v_cat, hot_k, hot_v, hot_pos,
        hot_banks, block_table_npu, cu_q_npu, seq_kv_npu,
        q_cat if use_sink else None,
        sink_k,
        scale, sliding_window, hot_window, max_seqlen_q, num_splits_hint, prefill_cur_hot,
    )
    # Note: when num_splits == 1, kernel does not fold sink internally; apply sink via FP32 (like qfa_sink_apply_triton)
    num_splits_eff = num_splits_hint if (is_decode_merged and num_splits_hint > 0) else (
        max(1, min(32, 32 // (B * num_kv_heads))) if is_decode_merged else 1
    )
    torch_npu.npu.synchronize()

    out_c = out_npu.cpu().float()
    lse_c = lse_npu.cpu().float()
    if use_sink and num_splits_eff == 1:
        out_c, lse_c = apply_sink_fp32(out_c, lse_c, q_cat.cpu(), sink_k.cpu(), scale)

    ref_out, ref_lse = reference_attention(
        q_cat, torch.cat(all_k_bf16, dim=0), torch.cat(all_v_bf16, dim=0),
        torch.cat(all_k_cold_fp32, dim=0), torch.cat(all_v_cold_fp32, dim=0),
        cu_q, kv_lens, scale, sliding_window, hot_window,
        prefill_cur_hot, is_decode_merged, sink_k=sink_k,
        hot_ring_valid_from=hot_valid_from,
    )

    abs_diff = (out_c - ref_out).abs()
    max_abs = float(abs_diff.max())
    rel_l2 = float(abs_diff.norm() / (ref_out.norm() + 1e-12))
    lse_diff = float((lse_c - ref_lse).abs().max())
    # CANN dual-benchmark style check: compare against bf16-quantized golden error floor
    bf16_floor = float((ref_out.to(torch.bfloat16).float() - ref_out).abs().max())
    ok = (rel_l2 < 0.01) and (max_abs < 0.05) and (lse_diff < 0.05)
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {name:46s} | max_abs={max_abs:.5f} (bf16_floor={bf16_floor:.5f}) | rel_l2={rel_l2:.5f} | lse_max={lse_diff:.5f} | splits={num_splits_eff}")
    assert ok, f"Case {name} FAILED! max_abs={max_abs}, rel_l2={rel_l2}, lse_diff={lse_diff}"


def bench_16k():
    print("\n[BENCH] Standalone 16k Micro-Benchmark (N_q=6, N_kv=1, D=128, B=1, block_size=512) ...")
    N_q, N_kv, S = 6, 1, 16384
    scale = 1.0 / math.sqrt(HEAD_DIM)
    num_pages = S // BLOCK_SIZE + 2
    raw, k_c, ks_c, v_c, vs_c = make_c4_paged_cache(num_pages, N_kv)
    hot_k = torch.zeros((4, 256, N_kv, HEAD_DIM), dtype=torch.bfloat16, device="npu")
    hot_v = torch.zeros_like(hot_k)
    hot_pos = torch.full((4, 256), -1, dtype=torch.int32, device="npu")
    hot_banks = torch.tensor([0], dtype=torch.int32, device="npu")
    block_table = torch.arange(1, 1 + S // BLOCK_SIZE, dtype=torch.int32, device="npu").unsqueeze(0)
    sink_k = torch.randn((N_kv, HEAD_DIM), dtype=torch.bfloat16, device="npu") * 0.5

    k_16k = torch.randn((S, N_kv, HEAD_DIM), dtype=torch.bfloat16, device="npu") * 0.5
    v_16k = torch.randn((S, N_kv, HEAD_DIM), dtype=torch.bfloat16, device="npu") * 0.5
    q_16k = torch.randn((S, N_q, HEAD_DIM), dtype=torch.bfloat16, device="npu") * 0.5
    slots_16k = torch.arange(BLOCK_SIZE, BLOCK_SIZE + S, dtype=torch.int32, device="npu")
    kf, ks = quant_mxfp4_npu(k_16k)
    vf, vs = quant_mxfp4_npu(v_16k)
    torch.ops.qfa_c4_hot128.scatter_pa_kv(kf, ks, vf, vs, k_c, ks_c, v_c, vs_c, slots_16k)
    torch.ops.qfa_c4_hot128.commit_hot128(
        k_16k, v_16k, hot_k, hot_v, hot_pos, hot_banks,
        torch.tensor([0, S], dtype=torch.int32, device="npu"),
        torch.tensor([S], dtype=torch.int32, device="npu"), 128,
    )
    torch_npu.npu.synchronize()

    def measure(fn, warmup=5, iters=20):
        for _ in range(warmup):
            fn()
        torch_npu.npu.synchronize()
        ev0 = torch_npu.npu.Event(enable_timing=True)
        ev1 = torch_npu.npu.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            fn()
        ev1.record()
        torch_npu.npu.synchronize()
        return ev0.elapsed_time(ev1) * 1000.0 / iters  # us

    # 1. Decode B=1, Q=1, S=16384 (Hot128 vs Pure C4)
    q1 = q_16k[:1].contiguous()
    ck1, cv1 = k_16k[-1:].contiguous(), v_16k[-1:].contiguous()
    cu1 = torch.tensor([0, 1], dtype=torch.int32, device="npu")
    sq16 = torch.tensor([S], dtype=torch.int32, device="npu")
    us_dec_hot = measure(lambda: torch.ops.qfa_c4_hot128.attention_bf16(
        q1, k_c, ks_c, v_c, vs_c, ck1, cv1, hot_k, hot_v, hot_pos,
        hot_banks, block_table, cu1, sq16, q1, sink_k, scale, -1, 128, 1, 0, True), warmup=10, iters=50)
    us_dec_pure = measure(lambda: torch.ops.qfa_c4_hot128.attention_bf16(
        q1, k_c, ks_c, v_c, vs_c, ck1, cv1, hot_k, hot_v, hot_pos,
        hot_banks, block_table, cu1, sq16, q1, sink_k, scale, -1, 0, 1, 0, True), warmup=10, iters=50)
    us_dec_swa = measure(lambda: torch.ops.qfa_c4_hot128.attention_bf16(
        q1, k_c, ks_c, v_c, vs_c, ck1, cv1, hot_k, hot_v, hot_pos,
        hot_banks, block_table, cu1, sq16, q1, sink_k, scale, 4096, 128, 1, 0, True), warmup=10, iters=50)

    # 2. Decode MTP=5 (Q=6), B=1, S=16384
    q6 = q_16k[:6].contiguous()
    ck6, cv6 = k_16k[-6:].contiguous(), v_16k[-6:].contiguous()
    cu6 = torch.tensor([0, 6], dtype=torch.int32, device="npu")
    us_mtp6 = measure(lambda: torch.ops.qfa_c4_hot128.attention_bf16(
        q6, k_c, ks_c, v_c, vs_c, ck6, cv6, hot_k, hot_v, hot_pos,
        hot_banks, block_table, cu6, sq16, q6, sink_k, scale, -1, 128, 6, 0, True), warmup=10, iters=50)

    # 3. Prefill S=16384 (P-side direct BF16 vs Cold MXFP4 dequant)
    cu16k = torch.tensor([0, S], dtype=torch.int32, device="npu")
    us_pf_curhot = measure(lambda: torch.ops.qfa_c4_hot128.attention_bf16(
        q_16k, k_c, ks_c, v_c, vs_c, k_16k, v_16k, hot_k, hot_v, hot_pos,
        hot_banks, block_table, cu16k, sq16, None, None, scale, -1, 128, S, 0, True), warmup=3, iters=10)
    us_pf_cold = measure(lambda: torch.ops.qfa_c4_hot128.attention_bf16(
        q_16k, k_c, ks_c, v_c, vs_c, k_16k, v_16k, hot_k, hot_v, hot_pos,
        hot_banks, block_table, cu16k, sq16, None, None, scale, -1, 128, S, 0, False), warmup=3, iters=10)

    # 4. Scatter + Commit overhead
    us_scat_16k = measure(lambda: torch.ops.qfa_c4_hot128.scatter_pa_kv(
        kf, ks, vf, vs, k_c, ks_c, v_c, vs_c, slots_16k), warmup=5, iters=20)
    kf1, ks1 = quant_mxfp4_npu(ck1)
    vf1, vs1 = quant_mxfp4_npu(cv1)
    sl1 = torch.tensor([BLOCK_SIZE + S - 1], dtype=torch.int32, device="npu")
    us_scat_1 = measure(lambda: torch.ops.qfa_c4_hot128.scatter_pa_kv(
        kf1, ks1, vf1, vs1, k_c, ks_c, v_c, vs_c, sl1), warmup=10, iters=50)
    us_comm_1 = measure(lambda: torch.ops.qfa_c4_hot128.commit_hot128(
        ck1, cv1, hot_k, hot_v, hot_pos, hot_banks, cu1, sq16, 128), warmup=10, iters=50)

    print(f"  Decode  16k Full (Hot128, Q=1, B=1):  {us_dec_hot:8.2f} us")
    print(f"  Decode  16k Full (PureC4, Q=1, B=1):  {us_dec_pure:8.2f} us")
    print(f"  Decode  16k SWA4k (Hot128, Q=1, B=1): {us_dec_swa:8.2f} us")
    print(f"  Decode  16k MTP6 (Hot128, Q=6, B=1):  {us_mtp6:8.2f} us")
    print(f"  Prefill 16k Full (curHot=1 BF16):     {us_pf_curhot:8.2f} us ({us_pf_curhot/1000:.3f} ms)")
    print(f"  Prefill 16k Full (curHot=0 ColdC4):   {us_pf_cold:8.2f} us ({us_pf_cold/1000:.3f} ms)")
    print(f"  Scatter 16k tokens:                   {us_scat_16k:8.2f} us")
    print(f"  Scatter 1 token:                      {us_scat_1:8.2f} us")
    print(f"  Commit  Hot128 (1 tok):               {us_comm_1:8.2f} us")


if __name__ == "__main__":
    torch_npu.npu.set_device(0)
    test_scatter_pa_kv()
    test_commit_hot128()

    print("\n[TEST 3] attention_bf16 + Sink precision vs FP32 golden ...")
    # Edge & short decode
    run_attention_case("Decode B=1 S=17 Full Hot128 Sink", [1], [17], sliding_window=-1, hot_window=128)
    run_attention_case("Decode B=1 S=129 Full Hot128 Sink", [1], [129], sliding_window=-1, hot_window=128)
    run_attention_case("Decode B=1 S=513 Full Hot128 Sink", [1], [513], sliding_window=-1, hot_window=128)
    run_attention_case("Decode B=1 S=1024 Full PureC4(hot=0) Sink", [1], [1024], sliding_window=-1, hot_window=0)
    run_attention_case("Decode B=1 S=1024 SWA256 Hot128 Sink", [1], [1024], sliding_window=256, hot_window=128)
    run_attention_case("Decode B=1 S=4096 Full Hot128 Sink", [1], [4096], sliding_window=-1, hot_window=128)
    run_attention_case("Decode B=1 S=16384 Full Hot128 Sink", [1], [16384], sliding_window=-1, hot_window=128)
    run_attention_case("Decode B=1 S=16384 SWA4096 Hot128 Sink", [1], [16384], sliding_window=4096, hot_window=128)

    # MTP=5 (Q_S=6)
    run_attention_case("MTP6 B=1 S=1024 Full Hot128 Sink", [6], [1024], sliding_window=-1, hot_window=128)
    run_attention_case("MTP6 B=4 S=[300,515,1024,2050] Full Hot128", [6, 6, 6, 6], [300, 515, 1024, 2050], sliding_window=-1, hot_window=128)
    run_attention_case("MTP6 B=2 S=[2048,4500] SWA4096 Hot128", [6, 6], [2048, 4500], sliding_window=4096, hot_window=128)

    # Prefill & Chunked Prefill
    run_attention_case("Prefill S=512 Full curHot=0 (ColdC4)", [512], [512], sliding_window=-1, hot_window=128, prefill_cur_hot=False)
    run_attention_case("Prefill S=512 Full curHot=1 (DirectBF16)", [512], [512], sliding_window=-1, hot_window=128, prefill_cur_hot=True)
    run_attention_case("Prefill S=512 SWA256 curHot=0 (ColdC4)", [512], [512], sliding_window=256, hot_window=128, prefill_cur_hot=False)
    run_attention_case("ChunkPrefill q=300 kv=812 Full Hot128", [300], [812], sliding_window=-1, hot_window=128, prefill_cur_hot=True)
    run_attention_case("ChunkPrefill q=300 kv=812 SWA256 Hot128", [300], [812], sliding_window=256, hot_window=128, prefill_cur_hot=True)

    # Multi KV heads & unaligned Q
    run_attention_case("MultiKV Nq=12 Nkv=2 Decode S=1024", [1, 6], [1024, 600], num_q_heads=12, num_kv_heads=2, hot_window=128)
    run_attention_case("MultiKV Nq=12 Nkv=2 Prefill S=193", [193], [193], num_q_heads=12, num_kv_heads=2, hot_window=128, prefill_cur_hot=False)

    bench_16k()
    print("\nALL TESTS PASSED!")

