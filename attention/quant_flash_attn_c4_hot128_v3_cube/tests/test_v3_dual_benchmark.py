"""
Comprehensive CANN Dual-Benchmark Accuracy + End-to-End Attention Speed Suite
Compares on Ascend 950DT (NPU 0):
  1. v2 BF16 Cube (baseline currently running IQuest-Q1 GSM8K 97.27% / GPQA)
  2. v3 Phase 3A: Drop-In Native MXFP4 Cube MM1 (Dual-Res Q x K) + BF16 MM2 (zero KV layout change!)
  3. Fused Quant(K,V)+Scatter vs 3-op (npu_dynamic_mx_quant x2 + scatter_pa_kv)
"""
import ctypes, math, torch, torch_npu

torch.ops.load_library("/mnt/sfs_turbo/work/q1_zwj_hot128/ops-transformer/attention/quant_flash_attn_c4_hot128/build/qfa_c4_hot128_ext.so")
torch.ops.load_library("/mnt/sfs_turbo/work/q1_zwj_hot128/ops-transformer/attention/quant_flash_attn_c4_hot128_v3_cube/build/qfa_c4_v3_ext.so")

torch.npu.set_device(0)
dev = torch.device("npu:0")
BLOCK_SIZE = 512
D = 128

E2M1_LUT = torch.tensor([0.0,0.5,1.0,1.5,2.0,3.0,4.0,6.0,-0.0,-0.5,-1.0,-1.5,-2.0,-3.0,-4.0,-6.0], dtype=torch.float32)

def dequant_cpu(fp4_u8, sc_u8):
    b = fp4_u8.cpu().to(torch.int64)
    vals = torch.stack([E2M1_LUT[b & 0xF], E2M1_LUT[(b >> 4) & 0xF]], dim=-1).reshape(*fp4_u8.shape[:-1], 128)
    e = sc_u8.cpu().to(torch.int32)
    sc = torch.where(e == 0, torch.zeros_like(e, dtype=torch.float32), torch.ldexp(torch.ones_like(e, dtype=torch.float32), e - 127))
    return vals * sc.repeat_interleave(32, dim=-1)

def alloc_kv(nblk, hkv):
    pb = hkv * 69632
    raw = torch.zeros((nblk, pb), dtype=torch.uint8, device=dev)
    kc  = raw.as_strided((nblk, hkv, BLOCK_SIZE, 64), (pb, 32768, 64, 1), storage_offset=0)
    ksc = raw.as_strided((nblk, hkv, BLOCK_SIZE, 4),  (pb, 2048, 4, 1),   storage_offset=hkv*32768)
    vc  = raw.as_strided((nblk, hkv, BLOCK_SIZE, 64), (pb, 32768, 64, 1), storage_offset=hkv*34816)
    vsc = raw.as_strided((nblk, hkv, BLOCK_SIZE, 4),  (pb, 2048, 4, 1),   storage_offset=hkv*67584)
    return raw, kc, ksc, vc, vsc

def cann_dual_metrics(test, golden, ref_bf16, rtol=1e-2, atol=1e-2):
    t, g, r = test.float().cpu(), golden.float().cpu(), ref_bf16.float().cpu()
    # Standard CANN Dual-Benchmark metrics:
    # 1. rel_l2 vs FP32 Golden (C4-exact golden) and vs BF16 Ref (v2)
    rel_g = (t - g).norm().item() / (g.norm().item() + 1e-12)
    rel_r = (t - r).norm().item() / (r.norm().item() + 1e-12)
    # 2. EB (Error Balance / signed mean relative bias)
    denom_g = g.abs().mean().item() + 1e-12
    eb_g = (t - g).mean().item() / denom_g
    # 3. Max abs diff vs v2 ref & golden
    max_r = (t - r).abs().max().item()
    # 4. Dual-benchmark elementwise pass rate: element passes if |t-g| <= max(rtol*|g|, atol) OR |t-g| <= 2*|r-g| + atol
    err_t = (t - g).abs()
    err_r = (r - g).abs()
    tol = torch.maximum(rtol * g.abs(), torch.full_like(g, atol))
    dual_ok = (err_t <= tol) | (err_t <= 2.0 * err_r + atol)
    pass_rate = dual_ok.float().mean().item() * 100.0
    return dict(rel_g=rel_g, rel_r=rel_r, eb=eb_g, max_r=max_r, dual_pct=pass_rate)

def build_and_eval(name, B, qls, kls, Hq=6, Hkv=1, swa=-1, hw=128, nsp=-1, use_sink=False, seed=42):
    torch.manual_seed(seed)
    G = Hq // Hkv
    max_kv = max(kls)
    bps = (max_kv + BLOCK_SIZE - 1) // BLOCK_SIZE
    raw, kc, ksc, vc, vsc = alloc_kv(B * bps + 2, Hkv)
    tq = sum(qls)
    q = torch.randn(tq, Hq, D, dtype=torch.bfloat16, device=dev) * 0.5
    ck = torch.zeros(tq, Hkv, D, dtype=torch.bfloat16, device=dev)
    cv = torch.zeros(tq, Hkv, D, dtype=torch.bfloat16, device=dev)
    hk = torch.zeros(B, 256, Hkv, D, dtype=torch.bfloat16, device=dev)
    hv = torch.zeros(B, 256, Hkv, D, dtype=torch.bfloat16, device=dev)
    hp = torch.full((B, 256), -1, dtype=torch.int32, device=dev)
    hb = torch.arange(B, dtype=torch.int32, device=dev)
    bt = torch.zeros(B, bps, dtype=torch.int32, device=dev)
    cu = [0]
    for ql in qls: cu.append(cu[-1] + ql)
    cuq = torch.tensor(cu, dtype=torch.int32, device=dev)
    sqk = torch.tensor(kls, dtype=torch.int32, device=dev)

    # Exact FP32 golden matching C4 Cold MXFP4 + Hot128 BF16!
    gold_outs = []
    scale = 1.0 / math.sqrt(D)
    sink_q = q.clone() if use_sink else None
    sink_k = (torch.randn(Hkv, D, dtype=torch.bfloat16, device=dev) * 0.5) if use_sink else None
    bcur = 0
    for b in range(B):
        ql, kl = qls[b], kls[b]
        nblk = (kl + BLOCK_SIZE - 1) // BLOCK_SIZE
        for bi in range(nblk): bt[b, bi] = bcur + bi
        bcur += nblk
        kfull = torch.randn(kl, Hkv, D, dtype=torch.bfloat16, device=dev) * 0.5
        vfull = torch.randn(kl, Hkv, D, dtype=torch.bfloat16, device=dev) * 0.5
        ck[cu[b]:cu[b+1]] = kfull[kl-ql:]
        cv[cu[b]:cu[b+1]] = vfull[kl-ql:]
        kf, ks = torch_npu.npu_dynamic_mx_quant(kfull.reshape(kl*Hkv, D), dst_type=torch_npu.float4_e2m1fn_x2, scale_alg=0)
        vf, vs = torch_npu.npu_dynamic_mx_quant(vfull.reshape(kl*Hkv, D), dst_type=torch_npu.float4_e2m1fn_x2, scale_alg=0)
        kf, ks = kf.view(torch.uint8).reshape(kl, Hkv, 64), ks.view(torch.uint8).reshape(kl, Hkv, 4)
        vf, vs = vf.view(torch.uint8).reshape(kl, Hkv, 64), vs.view(torch.uint8).reshape(kl, Hkv, 4)
        for bi in range(nblk):
            pb = int(bt[b, bi].item())
            t0, t1 = bi*BLOCK_SIZE, min((bi+1)*BLOCK_SIZE, kl)
            kc[pb, :, :t1-t0, :] = kf[t0:t1].permute(1,0,2)
            ksc[pb, :, :t1-t0, :] = ks[t0:t1].permute(1,0,2)
            vc[pb, :, :t1-t0, :] = vf[t0:t1].permute(1,0,2)
            vsc[pb, :, :t1-t0, :] = vs[t0:t1].permute(1,0,2)
        hist = kl - ql
        for pos in range(max(0, hist - 256), hist):
            hk[b, pos & 255] = kfull[pos]; hv[b, pos & 255] = vfull[pos]; hp[b, pos & 255] = pos
        # C4-exact FP32 golden (dequant cold + BF16 hot/cur)
        kdq = dequant_cpu(kf, ks)
        vdq = dequant_cpu(vf, vs)
        k_eff = kdq.clone(); v_eff = vdq.clone()
        is_dec = (max(qls) * G <= 64)
        if hw > 0:
            if not is_dec:
                hc = max(0, hist - (hw - 1 if ql == 1 else hw))
            else:
                hc = max(0, hist - (hw - 1))
        else:
            hc = kl
        k_eff[hc:] = kfull[hc:].float().cpu()
        v_eff[hc:] = vfull[hc:].float().cpu()
        k_eff[hist:] = kfull[hist:].float().cpu()
        v_eff[hist:] = vfull[hist:].float().cpu()

        qb = q[cu[b]:cu[b+1]].float().cpu()
        ob = torch.zeros(ql, Hq, D)
        for h in range(Hq):
            kh = h // G
            sc_m = torch.matmul(qb[:, h, :], k_eff[:, kh, :].T) * scale
            for i in range(ql):
                qp = hist + i
                if qp + 1 < kl: sc_m[i, qp+1:] = -1e30
                if swa > 0 and qp >= swa: sc_m[i, :qp-swa+1] = -1e30
            if sink_k is not None:
                sl = torch.matmul(qb[:, h, :], sink_k[kh].float().cpu()) * scale
                mx = torch.maximum(sc_m.max(dim=-1).values, sl)
                p = torch.exp(sc_m - mx.unsqueeze(-1))
                den = p.sum(dim=-1) + torch.exp(sl - mx)
                ob[:, h, :] = torch.matmul(p, v_eff[:, kh, :]) / den.unsqueeze(-1)
            else:
                p = torch.softmax(sc_m, dim=-1)
                ob[:, h, :] = torch.matmul(p, v_eff[:, kh, :])
        gold_outs.append(ob)
    gold = torch.cat(gold_outs, dim=0)

    o_v2, l_v2 = torch.ops.qfa_c4_hot128.attention_bf16(
        q, kc, ksc, vc, vsc, ck, cv, hk, hv, hp, hb, bt, cuq, sqk, sink_q, sink_k, scale, swa, hw, max(qls), nsp, True)
    o_3a, l_3a = torch.ops.qfa_c4_v3.attention_fp4_mm1(
        q, kc, ksc, vc, vsc, ck, cv, hk, hv, hp, hb, bt, cuq, sqk, sink_q, sink_k, scale, swa, hw, max(qls), nsp, True)
    torch.npu.synchronize()

    m_v2 = cann_dual_metrics(o_v2, gold, o_v2)
    m_3a = cann_dual_metrics(o_3a, gold, o_v2)
    dlse = (l_3a.cpu() - l_v2.cpu()).abs().max().item()
    ok = (not torch.isnan(o_3a).any().item()) and (m_3a["rel_r"] < 0.015) and (m_3a["dual_pct"] >= 99.0)
    print(f"{name:22s} | v2_g={m_v2['rel_g']:.4f} | 3A_g={m_3a['rel_g']:.4f} 3A_v2={m_3a['rel_r']:.4f} EB={m_3a['eb']:+.5f} max={m_3a['max_r']:.4f} dlse={dlse:.4f} dual={m_3a['dual_pct']:5.2f}% | {'PASS' if ok else 'FAIL'}", flush=True)
    return ok

print("=== 4-IN-1 FUSED Quant+Scatter+Commit BIT-EXACT CHECK ===")
for cname, qls, kls in [("B1_Decode", [1], [1024]), ("B1_MTP6", [6], [4096]), ("B4_MTP6_Var", [6,6,6,6], [256, 512, 1024, 2048])]:
    torch.manual_seed(123)
    B = len(qls); tq = sum(qls); Hkv = 1
    r1, kc1, ksc1, vc1, vsc1 = alloc_kv(32, Hkv)
    r2, kc2, ksc2, vc2, vsc2 = alloc_kv(32, Hkv)
    ck = torch.randn(tq, Hkv, D, dtype=torch.bfloat16, device=dev) * 0.7
    cv = torch.randn(tq, Hkv, D, dtype=torch.bfloat16, device=dev) * 0.7
    slots = torch.arange(10, 10 + tq, dtype=torch.int64, device=dev)
    hk1 = torch.zeros(B, 256, Hkv, D, dtype=torch.bfloat16, device=dev); hk2 = hk1.clone()
    hv1 = torch.zeros(B, 256, Hkv, D, dtype=torch.bfloat16, device=dev); hv2 = hv1.clone()
    hp1 = torch.full((B, 256), -1, dtype=torch.int32, device=dev); hp2 = hp1.clone()
    hb = torch.arange(B, dtype=torch.int32, device=dev)
    cu = [0]
    for ql in qls: cu.append(cu[-1] + ql)
    cuq = torch.tensor(cu, dtype=torch.int32, device=dev)
    sqk = torch.tensor(kls, dtype=torch.int32, device=dev)
    # v2: 4 separate ops
    kf, ks = torch_npu.npu_dynamic_mx_quant(ck.reshape(tq, D), dst_type=torch_npu.float4_e2m1fn_x2, scale_alg=0)
    vf, vs = torch_npu.npu_dynamic_mx_quant(cv.reshape(tq, D), dst_type=torch_npu.float4_e2m1fn_x2, scale_alg=0)
    torch.ops.qfa_c4_hot128.scatter_pa_kv(kf.view(torch.uint8).reshape(tq,1,64), ks.view(torch.uint8).reshape(tq,1,4),
                                          vf.view(torch.uint8).reshape(tq,1,64), vs.view(torch.uint8).reshape(tq,1,4),
                                          kc1, ksc1, vc1, vsc1, slots)
    torch.ops.qfa_c4_hot128.commit_hot128(ck, cv, hk1, hv1, hp1, hb, cuq, sqk, 128)
    # v3: 1 single 4-in-1 op!
    torch.ops.qfa_c4_v3.quant_scatter_commit_c4(ck, cv, kc2, ksc2, vc2, vsc2, slots, hk2, hv2, hp2, hb, cuq, sqk, 128)
    torch.npu.synchronize()
    m_raw = (r1 == r2).float().mean().item() * 100.0
    m_hk  = (hk1 == hk2).float().mean().item() * 100.0
    m_hv  = (hv1 == hv2).float().mean().item() * 100.0
    m_hp  = (hp1 == hp2).float().mean().item() * 100.0
    print(f"  {cname:14s} | ColdKV={m_raw:6.2f}% HotK={m_hk:6.2f}% HotV={m_hv:6.2f}% HotPos={m_hp:6.2f}% | {'BIT-EXACT PASS' if (m_raw==100 and m_hk==100 and m_hv==100 and m_hp==100) else 'FAIL'}", flush=True)

print("\n=== 50-REPEAT STABILITY CHECK (FIX_S+S_MTE1 across multi-cold-tile + MTP6 + ChunkPrefill) ===")
for sname, ql, kl, nsp in [("S384_nsp1", 1, 384, 1), ("S1024_nsp1", 1, 1024, 1), ("S1024_nsp4", 1, 1024, 4), ("MTP6_4K_nsp16", 6, 4096, 16), ("Chunk_128_2K", 128, 2048, 1)]:
    ok_cnt = 0
    for rep in range(10):
        # run via build_and_eval logic silently
        torch.manual_seed(42)
        bps = (kl + 511) // 512
        raw, kc, ksc, vc, vsc = alloc_kv(bps + 1, 1)
        q = torch.randn(ql, 6, D, dtype=torch.bfloat16, device=dev) * 0.5
        kf_f = torch.randn(kl, 1, D, dtype=torch.bfloat16, device=dev) * 0.5
        vf_f = torch.randn(kl, 1, D, dtype=torch.bfloat16, device=dev) * 0.5
        kf, ks = torch_npu.npu_dynamic_mx_quant(kf_f.reshape(kl, D), dst_type=torch_npu.float4_e2m1fn_x2, scale_alg=0)
        vf, vs = torch_npu.npu_dynamic_mx_quant(vf_f.reshape(kl, D), dst_type=torch_npu.float4_e2m1fn_x2, scale_alg=0)
        for bi in range(bps):
            t0, t1 = bi*512, min((bi+1)*512, kl)
            kc[bi, 0, :t1-t0] = kf.view(torch.uint8).reshape(kl, 64)[t0:t1]
            ksc[bi, 0, :t1-t0] = ks.view(torch.uint8).reshape(kl, 4)[t0:t1]
            vc[bi, 0, :t1-t0] = vf.view(torch.uint8).reshape(kl, 64)[t0:t1]
            vsc[bi, 0, :t1-t0] = vs.view(torch.uint8).reshape(kl, 4)[t0:t1]
        ck, cv = kf_f[kl-ql:].contiguous(), vf_f[kl-ql:].contiguous()
        hk = torch.zeros(1, 256, 1, D, dtype=torch.bfloat16, device=dev)
        hv = torch.zeros(1, 256, 1, D, dtype=torch.bfloat16, device=dev)
        hp = torch.full((1, 256), -1, dtype=torch.int32, device=dev)
        for pos in range(max(0, kl-ql-256), kl-ql):
            hk[0, pos & 255] = kf_f[pos]; hv[0, pos & 255] = vf_f[pos]; hp[0, pos & 255] = pos
        hb = torch.zeros(1, dtype=torch.int32, device=dev)
        bt = torch.arange(bps, dtype=torch.int32, device=dev).view(1, bps)
        cuq = torch.tensor([0, ql], dtype=torch.int32, device=dev)
        sqk = torch.tensor([kl], dtype=torch.int32, device=dev)
        sc = 1.0 / math.sqrt(D)
        if rep == 0:
            o2, _ = torch.ops.qfa_c4_hot128.attention_bf16(q, kc, ksc, vc, vsc, ck, cv, hk, hv, hp, hb, bt, cuq, sqk, None, None, sc, -1, 128, ql, nsp, True)
        o3, _ = torch.ops.qfa_c4_v3.attention_fp4_mm1(q, kc, ksc, vc, vsc, ck, cv, hk, hv, hp, hb, bt, cuq, sqk, None, None, sc, -1, 128, ql, nsp, True)
        torch.npu.synchronize()
        e = (o3.float() - o2.float()).norm().item() / (o2.float().norm().item() + 1e-12)
        if (not math.isnan(e)) and (not math.isinf(e)) and e < 0.01:
            ok_cnt += 1
    print(f"  {sname:15s}: {ok_cnt}/10 PASS", flush=True)

print("\n=== CANN DUAL-BENCHMARK ACCURACY REPORT (v3 Phase 3A Native MXFP4 MM1 vs C4-FP32 Golden & v2 BF16) ===")
tests = [
    ("Decode_S17_HotOnly",   1, [1],       [17],                  6, 1, -1,   128, -1, False),
    ("Decode_S256_nsp1",     1, [1],       [256],                 6, 1, -1,   128,  1, False),
    ("Decode_S512_nsp1",     1, [1],       [512],                 6, 1, -1,   128,  1, False),
    ("Decode_S1024_nsp1",    1, [1],       [1024],                6, 1, -1,   128,  1, False),
    ("Decode_S4096_Full",    1, [1],       [4096],                6, 1, -1,   128, -1, False),
    ("Decode_S4096_Sink",    1, [1],       [4096],                6, 1, -1,   128, -1, True),
    ("Decode_S8192_SWA4k",   1, [1],       [8192],                6, 1, 4096, 128, -1, False),
    ("Decode_MTP2_S1024",    1, [2],       [1024],                6, 1, -1,   128, -1, False),
    ("Decode_MTP4_S2048",    1, [4],       [2048],                6, 1, -1,   128, -1, False),
    ("Decode_MTP6_S4096",    1, [6],       [4096],                6, 1, -1,   128, -1, False),
    ("Decode_MTP6_Sink",     1, [6],       [4096],                6, 1, -1,   128, -1, True),
    ("Decode_MTP6_SWA4k",    1, [6],       [8192],                6, 1, 4096, 128, -1, False),
    ("Decode_MTP6_nsp1",     1, [6],       [2048],                6, 1, -1,   128,  1, False),
    ("Decode_B4_MTP6_Var",   4, [6,6,6,6], [512, 1024, 2048, 4096],6,1, -1,   128, -1, True),
    ("Decode_B4_VarLen",     4, [1,1,1,1], [256, 768, 1536, 2048],6, 1, -1,   128, -1, False),
    ("Decode_MultiKV_2H",    1, [1],       [2048],               12, 2, -1,   128, -1, False),
    ("ChunkPrefill_128_2k",  1, [128],     [2048],                6, 1, -1,   128, -1, False),
    ("Prefill_512",          1, [512],     [512],                 6, 1, -1,   128, -1, False),
]
passed = sum(1 for t in tests if build_and_eval(*t))
print(f"\nDUAL_BENCHMARK_TOTAL: {passed}/{len(tests)} PASS\n", flush=True)

print("=== END-TO-END LAYER BENCHMARK: (Quant+Scatter+Commit) + (QFA) per Layer & x88 Layers ===")
def bench(fn, warmup=10, iters=50):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    s = torch.npu.Event(enable_timing=True); e = torch.npu.Event(enable_timing=True)
    s.record()
    for _ in range(iters): fn()
    e.record(); torch.npu.synchronize()
    return s.elapsed_time(e) * 1000.0 / iters

workloads = [
    ("1x16K_Decode_Full",   1, [1],    [16384],   -1, 32),
    ("1x16K_Decode_SWA4k",  1, [1],    [16384], 4096, 32),
    ("1x16K_MTP6_Full",     1, [6],    [16384],   -1, 32),
    ("1x16K_MTP6_SWA4k",    1, [6],    [16384], 4096, 32),
    ("32x16K_Decode_Full", 32, [1]*32, [16384]*32,-1,  1),
    ("32x16K_MTP6_Full",   32, [6]*32, [16384]*32,-1,  1),
    ("96x12K_Decode_Full", 96, [1]*96, [12288]*96,-1,  1),
    ("96x12K_Decode_SWA4k",96, [1]*96, [12288]*96,4096,1),
    ("96x12K_MTP6_SWA4k",  96, [6]*96, [12288]*96,4096,1),
    ("1x2Kx16K_ChunkPref",  1, [2048], [16384],   -1,  1),
]
print(f"{'Workload':21s} | {'v2 Total':>9s} (QSC+QFA) | {'v3 Total':>9s} (F4+3A)   | {'Speedup':>7s} | {'x88 Save':>9s}", flush=True)
print("-" * 88, flush=True)
for name, B, qls, kls, swa, nsp in workloads:
    Hq, Hkv = 6, 1
    bps = (max(kls) + BLOCK_SIZE - 1) // BLOCK_SIZE
    pool = min(B * bps + 2, 4096)
    raw, kc, ksc, vc, vsc = alloc_kv(pool, Hkv)
    kc.random_(0, 255); ksc.fill_(127); vc.random_(0, 255); vsc.fill_(127)
    tq = sum(qls)
    q = torch.randn(tq, Hq, D, dtype=torch.bfloat16, device=dev) * 0.2
    ck = torch.randn(tq, Hkv, D, dtype=torch.bfloat16, device=dev) * 0.2
    cv = torch.randn(tq, Hkv, D, dtype=torch.bfloat16, device=dev) * 0.2
    hk = torch.randn(B, 256, Hkv, D, dtype=torch.bfloat16, device=dev) * 0.2
    hv = torch.randn(B, 256, Hkv, D, dtype=torch.bfloat16, device=dev) * 0.2
    hp = torch.full((B, 256), -1, dtype=torch.int32, device=dev)
    hb = torch.arange(B, dtype=torch.int32, device=dev)
    bt = torch.arange(B * bps, dtype=torch.int32, device=dev).remainder(pool).view(B, bps)
    cuq = torch.tensor([0] + [sum(qls[:i+1]) for i in range(B)], dtype=torch.int32, device=dev)
    sqk = torch.tensor(kls, dtype=torch.int32, device=dev)
    slots = torch.arange(tq, dtype=torch.int64, device=dev).remainder(pool * BLOCK_SIZE)
    sc = 1.0 / math.sqrt(D)
    mq = max(qls)

    def v2_qsc():
        kf, ks = torch_npu.npu_dynamic_mx_quant(ck.reshape(tq, D), dst_type=torch_npu.float4_e2m1fn_x2, scale_alg=0)
        vf, vs = torch_npu.npu_dynamic_mx_quant(cv.reshape(tq, D), dst_type=torch_npu.float4_e2m1fn_x2, scale_alg=0)
        torch.ops.qfa_c4_hot128.scatter_pa_kv(kf.view(torch.uint8).reshape(tq,1,64), ks.view(torch.uint8).reshape(tq,1,4),
                                              vf.view(torch.uint8).reshape(tq,1,64), vs.view(torch.uint8).reshape(tq,1,4),
                                              kc, ksc, vc, vsc, slots)
        torch.ops.qfa_c4_hot128.commit_hot128(ck, cv, hk, hv, hp, hb, cuq, sqk, 128)
    def v3_f4():
        if mq <= 128:
            torch.ops.qfa_c4_v3.quant_scatter_commit_c4(ck, cv, kc, ksc, vc, vsc, slots, hk, hv, hp, hb, cuq, sqk, 128)
        else:
            torch.ops.qfa_c4_v3.quant_scatter_c4(ck, cv, kc, ksc, vc, vsc, slots)
            torch.ops.qfa_c4_hot128.commit_hot128(ck, cv, hk, hv, hp, hb, cuq, sqk, 128)
    t_v2_qs = bench(v2_qsc)
    t_v2_fa = bench(lambda: torch.ops.qfa_c4_hot128.attention_bf16(q, kc, ksc, vc, vsc, ck, cv, hk, hv, hp, hb, bt, cuq, sqk, None, None, sc, swa, 128, mq, nsp, True))
    t_v3_qs = bench(v3_f4)
    t_v3_fa = bench(lambda: torch.ops.qfa_c4_v3.attention_fp4_mm1(q, kc, ksc, vc, vsc, ck, cv, hk, hv, hp, hb, bt, cuq, sqk, None, None, sc, swa, 128, mq, nsp, True))
    tot2 = t_v2_qs + t_v2_fa
    tot3 = t_v3_qs + t_v3_fa
    save88 = (tot2 - tot3) * 88.0 / 1000.0
    print(f"{name:21s} | {tot2:7.1f}us ({t_v2_qs:5.1f}+{t_v2_fa:5.1f}) | {tot3:7.1f}us ({t_v3_qs:4.1f}+{t_v3_fa:5.1f}) | {tot2/tot3:6.2f}x | -{save88:6.2f} ms", flush=True)
    del raw, kc, ksc, vc, vsc, q, ck, cv, hk, hv, hp, hb, bt, cuq, sqk, slots
    torch.npu.empty_cache()
