import math
import time
import torch
import torch_npu

V2_EXT = "/mnt/sfs_turbo/work/q1_zwj_hot128/ops-transformer/attention/quant_flash_attn_c4_hot128/build/qfa_c4_hot128_ext.so"
V3_EXT = "/mnt/sfs_turbo/work/q1_zwj_hot128/ops-transformer/attention/quant_flash_attn_c4_hot128_v3_cube/build/qfa_c4_v3_ext.so"
torch.ops.load_library(V2_EXT)
torch.ops.load_library(V3_EXT)

torch.npu.set_device(0)
device = torch.device("npu:0")

BLOCK_SIZE = 512
D = 128
PAGE_STRIDE_BYTES = 139264  # for Hkv=1; general = Hkv * 139264 (actually per block: 69632 per kvH for K+V -> wait!)

def alloc_kv_caches(num_blocks, num_kv_heads):
    # Match exact v2 / vllm-ascend 4-tensor interleaved page layout:
    # Per block, per kvH: K_fp4(32768) + K_sc(2048) + V_fp4(32768) + V_sc(2048) = 69632 bytes
    #Wait: check v2 layout in test_qfa_c4_hot128.py!
    # Page = [num_blocks, page_bytes]: K_fp4 @ 0, K_sc @ Hkv*32768, V_fp4 @ Hkv*34816, V_sc @ Hkv*67584
    page_bytes = num_kv_heads * (32768 + 2048 + 32768 + 2048)
    raw = torch.zeros((num_blocks, page_bytes), dtype=torch.uint8, device=device)
    s0 = 0
    s1 = num_kv_heads * 32768
    s2 = s1 + num_kv_heads * 2048
    s3 = s2 + num_kv_heads * 32768
    k_cache  = raw.as_strided((num_blocks, num_kv_heads, BLOCK_SIZE, 64), (page_bytes, 32768, 64, 1), storage_offset=s0)
    ks_cache = raw.as_strided((num_blocks, num_kv_heads, BLOCK_SIZE, 4),  (page_bytes, 2048, 4, 1),   storage_offset=s1)
    v_cache  = raw.as_strided((num_blocks, num_kv_heads, BLOCK_SIZE, 64), (page_bytes, 32768, 64, 1), storage_offset=s2)
    vs_cache = raw.as_strided((num_blocks, num_kv_heads, BLOCK_SIZE, 4),  (page_bytes, 2048, 4, 1),   storage_offset=s3)
    return raw, k_cache, ks_cache, v_cache, vs_cache

def mxfp4_quant_npu(x_bf16):
    # x_bf16: [..., 128] -> fp4_u8 [..., 64], scale_u8 [..., 4]
    y, s = torch_npu.npu_dynamic_mx_quant(x_bf16, axis=-1, round_mode="rint", dst_type=torch_npu.float4_e2m1fn_x2, block_size=32)
    fp4_u8 = y.view(torch.uint8)
    sc_u8 = s.view(torch.uint8)
    if sc_u8.shape[-1] == 2:
        sc_u8 = sc_u8.reshape(*x_bf16.shape[:-1], 4)
    return fp4_u8, sc_u8

def mxfp4_dequant_cpu(fp4_u8, sc_u8):
    # fp4_u8: [..., 64], sc_u8: [..., 4] -> fp32 [..., 128]
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float32)
    b = fp4_u8.cpu().to(torch.int64)
    lo = lut[b & 0xF]
    hi = lut[(b >> 4) & 0xF]
    vals = torch.stack([lo, hi], dim=-1).reshape(*fp4_u8.shape[:-1], 128)
    e = sc_u8.cpu().to(torch.int32)
    sc = torch.where(e == 0, torch.zeros_like(e, dtype=torch.float32), torch.ldexp(torch.ones_like(e, dtype=torch.float32), e - 127))
    sc = sc.repeat_interleave(32, dim=-1)
    return vals * sc

def build_case(B, q_lens, kv_lens, Hq=6, Hkv=1, swa=-1, hot_window=128, hot_cap=256,
               seed=42, make_vt=False, use_sink=False, aligned_cold_hot=False):
    torch.manual_seed(seed)
    G = Hq // Hkv
    max_kv = max(kv_lens)
    blocks_per_seq = (max_kv + BLOCK_SIZE - 1) // BLOCK_SIZE
    num_blocks = B * blocks_per_seq + 2
    raw, kc, ksc, vc, vsc = alloc_kv_caches(num_blocks, Hkv)

    total_q = sum(q_lens)
    q = (torch.randn(total_q, Hq, D, dtype=torch.bfloat16, device=device) * 0.5)
    cur_k = torch.zeros(total_q, Hkv, D, dtype=torch.bfloat16, device=device)
    cur_v = torch.zeros(total_q, Hkv, D, dtype=torch.bfloat16, device=device)
    hot_k = torch.zeros(B, hot_cap, Hkv, D, dtype=torch.bfloat16, device=device)
    hot_v = torch.zeros(B, hot_cap, Hkv, D, dtype=torch.bfloat16, device=device)
    hot_pos = torch.full((B, hot_cap), -1, dtype=torch.int32, device=device)
    hot_banks = torch.arange(B, dtype=torch.int32, device=device)
    block_table = torch.zeros(B, blocks_per_seq, dtype=torch.int32, device=device)

    cu_q = [0]
    for ql in q_lens:
        cu_q.append(cu_q[-1] + ql)
    cu_seqlens_q = torch.tensor(cu_q, dtype=torch.int32, device=device)
    seqused_kv = torch.tensor(kv_lens, dtype=torch.int32, device=device)

    # Full K, V per seq for exact FP32 reference
    ref_k_list, ref_v_list = [], []
    blk_cursor = 0
    for b in range(B):
        ql = q_lens[b]
        kl = kv_lens[b]
        nblk = (kl + BLOCK_SIZE - 1) // BLOCK_SIZE
        for bi in range(nblk):
            block_table[b, bi] = blk_cursor + bi
        blk_cursor += nblk

        k_full = torch.randn(kl, Hkv, D, dtype=torch.bfloat16, device=device) * 0.5
        v_full = torch.randn(kl, Hkv, D, dtype=torch.bfloat16, device=device) * 0.5
        cur_k[cu_q[b]:cu_q[b+1]] = k_full[kl - ql:kl]
        cur_v[cu_q[b]:cu_q[b+1]] = v_full[kl - ql:kl]

        # Quantize K into k_cache / ks_cache
        kf, ks = mxfp4_quant_npu(k_full)
        # Quantize V (normal row-major OR transposed 128-tok chunk for Phase 3B!)
        if not make_vt:
            vf, vs = mxfp4_quant_npu(v_full)
        else:
            # Pad to multiple of 128 along seq dim, transpose each 128-tok chunk -> [n_chunks, Hkv, D=128, 128] -> quantize last dim!
            pad_kl = ((kl + 127) // 128) * 128
            v_pad = torch.zeros(pad_kl, Hkv, D, dtype=torch.bfloat16, device=device)
            v_pad[:kl] = v_full
            v_chunks = v_pad.view(pad_kl // 128, 128, Hkv, D).permute(0, 2, 3, 1).contiguous()  # [nc, Hkv, D, 128]
            vtf, vts = mxfp4_quant_npu(v_chunks)  # [nc, Hkv, D, 64], [nc, Hkv, D, 4]

        # Scatter into paged blocks
        for bi in range(nblk):
            pb = int(block_table[b, bi].item())
            t0 = bi * BLOCK_SIZE
            t1 = min(t0 + BLOCK_SIZE, kl)
            cnt = t1 - t0
            kc[pb, :, :cnt, :] = kf[t0:t1].permute(1, 0, 2)
            ksc[pb, :, :cnt, :] = ks[t0:t1].permute(1, 0, 2)
            if not make_vt:
                vc[pb, :, :cnt, :] = vf[t0:t1].permute(1, 0, 2)
                vsc[pb, :, :cnt, :] = vs[t0:t1].permute(1, 0, 2)
            else:
                # 4 chunks per 512-tok block, each chunk is [Hkv, D=128, 64] occupying [c*128 : (c+1)*128] in vc[pb]
                c0 = bi * 4
                c1 = min(c0 + 4, vtf.shape[0])
                for ci in range(c0, c1):
                    loc = ci - c0
                    vc[pb, :, loc*128:(loc+1)*128, :] = vtf[ci]
                    vsc[pb, :, loc*128:(loc+1)*128, :] = vts[ci]

        # Populate Hot ring (for last hot_cap tokens before cur chunk)
        hist_len = kl - ql
        h_start = max(0, hist_len - hot_cap)
        for pos in range(h_start, hist_len):
            slot = pos & (hot_cap - 1)
            hot_k[b, slot] = k_full[pos]
            hot_v[b, slot] = v_full[pos]
            hot_pos[b, slot] = pos

        # Reference exact K/V (matching cold MXFP4 dequant + hot BF16)
        # Note: compare against BOTH exact unquantized BF16 AND cold-dequantized golden!
        ref_k_list.append(k_full.float().cpu())
        ref_v_list.append(v_full.float().cpu())

    sink_q = None
    sink_k = None
    if use_sink:
        sink_q = q.clone()
        sink_k = torch.randn(Hkv, D, dtype=torch.bfloat16, device=device) * 0.5

    return dict(
        raw=raw, q=q, kc=kc, ksc=ksc, vc=vc, vsc=vsc,
        cur_k=cur_k, cur_v=cur_v, hot_k=hot_k, hot_v=hot_v, hot_pos=hot_pos,
        hot_banks=hot_banks, block_table=block_table, cu_seqlens_q=cu_seqlens_q,
        seqused_kv=seqused_kv, sink_q=sink_q, sink_k=sink_k,
        ref_k=ref_k_list, ref_v=ref_v_list, Hq=Hq, Hkv=Hkv, swa=swa,
        hot_window=hot_window, max_q=max(q_lens),
    )

def cpu_golden(case):
    q = case["q"].float().cpu()
    Hq, Hkv = case["Hq"], case["Hkv"]
    G = Hq // Hkv
    scale = 1.0 / math.sqrt(D)
    swa = case["swa"]
    cu_q = case["cu_seqlens_q"].cpu().tolist()
    seq_kv = case["seqused_kv"].cpu().tolist()
    B = len(seq_kv)
    outs = []
    for b in range(B):
        qs, qe = cu_q[b], cu_q[b+1]
        ql = qe - qs
        kl = seq_kv[b]
        qb = q[qs:qe]  # [ql, Hq, D]
        kb = case["ref_k"][b]  # [kl, Hkv, D]
        vb = case["ref_v"][b]  # [kl, Hkv, D]
        out_b = torch.zeros(ql, Hq, D)
        for h in range(Hq):
            kvh = h // G
            scores = torch.matmul(qb[:, h, :], kb[:, kvh, :].T) * scale  # [ql, kl]
            for i in range(ql):
                qpos = (kl - ql) + i
                if qpos + 1 < kl:
                    scores[i, qpos + 1:] = -1e30
                if swa > 0 and qpos >= swa:
                    scores[i, :qpos - swa + 1] = -1e30
            if case["sink_k"] is not None:
                sk = case["sink_k"][kvh].float().cpu()
                sink_logit = torch.matmul(qb[:, h, :], sk) * scale  # [ql]
                m = torch.maximum(scores.max(dim=-1).values, sink_logit)
                p = torch.exp(scores - m.unsqueeze(-1))
                denom = p.sum(dim=-1) + torch.exp(sink_logit - m)
                out_b[:, h, :] = torch.matmul(p, vb[:, kvh, :]) / denom.unsqueeze(-1)
            else:
                p = torch.softmax(scores, dim=-1)
                out_b[:, h, :] = torch.matmul(p, vb[:, kvh, :])
        outs.append(out_b)
    return torch.cat(outs, dim=0)

def rel_l2(a, b):
    a, b = a.float().cpu(), b.float().cpu()
    return (a - b).norm().item() / (b.norm().item() + 1e-12)

def run_op(op, case, num_splits=-1):
    scale = 1.0 / math.sqrt(D)
    return op(
        case["q"], case["kc"], case["ksc"], case["vc"], case["vsc"],
        case["cur_k"], case["cur_v"], case["hot_k"], case["hot_v"], case["hot_pos"],
        case["hot_banks"], case["block_table"], case["cu_seqlens_q"], case["seqused_kv"],
        case["sink_q"], case["sink_k"], scale, case["swa"], case["hot_window"],
        case["max_q"], num_splits, True)

print("=== 1. CORRECTNESS SUITE (vs FP32 Unquantized Golden & vs v2 BF16 Cube) ===")
cases_spec = [
    ("Decode_S17_HotOnly",   1, [1],   [17],    6, 1, -1,   128, False, False),
    ("Decode_S256_Full",     1, [1],   [256],   6, 1, -1,   128, False, True),
    ("Decode_S512_Full",     1, [1],   [512],   6, 1, -1,   128, False, True),
    ("Decode_S1024_Full",    1, [1],   [1024],  6, 1, -1,   128, False, True),
    ("Decode_S4096_Full",    1, [1],   [4096],  6, 1, -1,   128, False, True),
    ("Decode_S4096_Sink",    1, [1],   [4096],  6, 1, -1,   128, True,  True),
    ("Decode_S8192_SWA4k",   1, [1],   [8192],  6, 1, 4096, 128, False, True),
    ("Decode_MTP6_S4096",    1, [6],   [4096],  6, 1, -1,   128, False, True),
    ("Decode_B4_VarLen",     4, [1,1,1,1], [256, 768, 1536, 2048], 6, 1, -1, 128, False, True),
    ("Decode_MultiKV_2H",    1, [1],   [2048], 12, 2, -1,   128, False, True),
    ("ChunkPrefill_128_2k",  1, [128], [2048],  6, 1, -1,   128, False, True),
    ("Prefill_512",          1, [512], [512],   6, 1, -1,   128, False, True),
]

all_ok = True
for name, B, ql, kl, Hq, Hkv, swa, hw, use_sink, test_3b in cases_spec:
    c_row = build_case(B, ql, kl, Hq=Hq, Hkv=Hkv, swa=swa, hot_window=hw, use_sink=use_sink, make_vt=False)
    ref = cpu_golden(c_row)
    o_v2, lse_v2 = run_op(torch.ops.qfa_c4_hot128.attention_bf16, c_row)
    o_3a, lse_3a = run_op(torch.ops.qfa_c4_v3.attention_fp4_mm1, c_row)
    torch.npu.synchronize()

    err_v2_ref = rel_l2(o_v2, ref)
    err_3a_ref = rel_l2(o_3a, ref)
    err_3a_v2  = rel_l2(o_3a, o_v2)
    lse_3a_v2  = (lse_3a.cpu() - lse_v2.cpu()).abs().max().item()

    msg = f"{name:22s} | v2_vs_fp32={err_v2_ref:.4f} | 3A_vs_fp32={err_3a_ref:.4f} 3A_vs_v2={err_3a_v2:.4f} dlse={lse_3a_v2:.4f}"
    if err_3a_v2 > 0.05 or torch.isnan(o_3a).any():
        all_ok = False
        msg += " [3A FAIL]"

    if test_3b:
        # For Phase 3B, use aligned hot window (hot_cap=256) so cold boundary is 128-aligned
        hw_3b = hw
        c_vt = build_case(B, ql, kl, Hq=Hq, Hkv=Hkv, swa=swa, hot_window=hw_3b, use_sink=use_sink, make_vt=True)
        o_3b, lse_3b = run_op(torch.ops.qfa_c4_v3.attention_fp4_full, c_vt)
        torch.npu.synchronize()
        err_3b_ref = rel_l2(o_3b, ref)
        err_3b_v2  = rel_l2(o_3b, o_v2)
        msg += f" | 3B_vs_fp32={err_3b_ref:.4f} 3B_vs_v2={err_3b_v2:.4f}"
        if err_3b_v2 > 0.08 or torch.isnan(o_3b).any():
            all_ok = False
            msg += " [3B FAIL]"
    print(msg, flush=True)

print(f"\nCORRECTNESS_SUMMARY: {'ALL_PASS' if all_ok else 'SOME_FAIL'}\n", flush=True)

print("=== 2. HEAD-TO-HEAD PERFORMANCE BENCHMARK (Ascend 950DT NPU 0) ===")
def bench(fn, warmup=10, iters=50):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    s = torch.npu.Event(enable_timing=True)
    e = torch.npu.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.npu.synchronize()
    return s.elapsed_time(e) * 1000.0 / iters  # us

bench_specs = [
    ("Decode_1x16K_Full",     1,  [1],       [16384],       6, 1, -1,   128, 32),
    ("Decode_1x16K_SWA4k",    1,  [1],       [16384],       6, 1, 4096, 128, 32),
    ("Decode_1x16K_MTP6",     1,  [6],       [16384],       6, 1, -1,   128, 32),
    ("Decode_32x16K_Full",   32,  [1]*32,    [16384]*32,    6, 1, -1,   128,  1),
    ("Decode_96x12K_Full",   96,  [1]*96,    [12288]*96,    6, 1, -1,   128,  1),
    ("Decode_96x12K_SWA4k",  96,  [1]*96,    [12288]*96,    6, 1, 4096, 128,  1),
    ("ChunkPrefill_2Kx16K",   1,  [2048],    [16384],       6, 1, -1,   128,  1),
]

print(f"{'Workload':22s} | {'v2 BF16 (us)':>12s} | {'3A FP4-MM1':>12s} | {'3A Spd':>7s} | {'3B FP4-Full':>12s} | {'3B Spd':>7s}", flush=True)
print("-" * 86, flush=True)
for name, B, ql, kl, Hq, Hkv, swa, hw, nsp in bench_specs:
    # Fast direct tensor construction for large B (no CPU reference!)
    G = Hq // Hkv
    max_kv = max(kl)
    bps = (max_kv + BLOCK_SIZE - 1) // BLOCK_SIZE
    num_blocks = B * bps + 2
    # Reuse a small pool of physical blocks for huge B to stay inside NPU0 memory easily
    pool_blocks = min(num_blocks, 4096)
    raw, kc, ksc, vc, vsc = alloc_kv_caches(pool_blocks, Hkv)
    kc.random_(0, 255)
    ksc.fill_(127)
    vc.random_(0, 255)
    vsc.fill_(127)
    total_q = sum(ql)
    q = torch.randn(total_q, Hq, D, dtype=torch.bfloat16, device=device) * 0.2
    ck = torch.randn(total_q, Hkv, D, dtype=torch.bfloat16, device=device) * 0.2
    cv = torch.randn(total_q, Hkv, D, dtype=torch.bfloat16, device=device) * 0.2
    hk = torch.randn(B, 256, Hkv, D, dtype=torch.bfloat16, device=device) * 0.2
    hv = torch.randn(B, 256, Hkv, D, dtype=torch.bfloat16, device=device) * 0.2
    hp = torch.full((B, 256), -1, dtype=torch.int32, device=device)
    hb = torch.arange(B, dtype=torch.int32, device=device)
    bt = torch.arange(B * bps, dtype=torch.int32, device=device).remainder(pool_blocks).view(B, bps)
    cu_q = torch.tensor([0] + [sum(ql[:i+1]) for i in range(B)], dtype=torch.int32, device=device)
    sk = torch.tensor(kl, dtype=torch.int32, device=device)
    scale = 1.0 / math.sqrt(D)
    mq = max(ql)

    t_v2 = bench(lambda: torch.ops.qfa_c4_hot128.attention_bf16(
        q, kc, ksc, vc, vsc, ck, cv, hk, hv, hp, hb, bt, cu_q, sk, None, None, scale, swa, hw, mq, nsp, True))
    t_3a = bench(lambda: torch.ops.qfa_c4_v3.attention_fp4_mm1(
        q, kc, ksc, vc, vsc, ck, cv, hk, hv, hp, hb, bt, cu_q, sk, None, None, scale, swa, hw, mq, nsp, True))
    t_3b = bench(lambda: torch.ops.qfa_c4_v3.attention_fp4_full(
        q, kc, ksc, vc, vsc, ck, cv, hk, hv, hp, hb, bt, cu_q, sk, None, None, scale, swa, hw, mq, nsp, True))
    print(f"{name:22s} | {t_v2:12.2f} | {t_3a:12.2f} | {t_v2/t_3a:6.2f}x | {t_3b:12.2f} | {t_v2/t_3b:6.2f}x", flush=True)
    del raw, kc, ksc, vc, vsc, q, ck, cv, hk, hv, hp, hb, bt, cu_q, sk
    torch.npu.empty_cache()
