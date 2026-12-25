#include <torch/extension.h>
#include <torch/library.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "qfa_c4_hot128_common.h"
#include <cstdint>

extern "C" {
int LaunchC4FusedQuantScatterCommit(
    void *stream, uint8_t *curK, uint8_t *curV,
    uint8_t *kCache, uint8_t *kScaleCache, uint8_t *vCache, uint8_t *vScaleCache,
    uint8_t *slotMapping,
    uint8_t *hotK, uint8_t *hotV, uint8_t *hotPos,
    uint8_t *hotBanks, uint8_t *cuSeqlensQ, uint8_t *sequsedKv,
    uint32_t numTokens, uint32_t numKvHeads, uint64_t pageStrideBytes, uint32_t slotIsInt64,
    uint32_t batchSize, uint32_t hotCap, uint32_t maxReqs, int32_t hotWindow, uint32_t doCommit);

int LaunchQfaC4SplitReduceSink(
    void *stream, uint8_t *oSplit, uint8_t *lseSplit,
    uint8_t *sinkQ, uint8_t *sinkK, uint8_t *attnOut, uint8_t *lseOut,
    uint32_t totalQTokens, uint32_t numQHeads, uint32_t numKvHeads,
    uint32_t numSplits, uint32_t hasSink, float softmaxScale);

int LaunchQfaC4Hot128Fp4Mm1(
    void *stream, uint32_t aicBlocks,
    uint8_t *query, uint8_t *kCache, uint8_t *kScaleCache, uint8_t *vCache, uint8_t *vScaleCache,
    uint8_t *curK, uint8_t *curV, uint8_t *hotK, uint8_t *hotV, uint8_t *hotPos,
    uint8_t *hotBanks, uint8_t *blockTable, uint8_t *cuSeqlensQ, uint8_t *sequsedKv,
    uint8_t *attnOut, uint8_t *lseOut, uint8_t *oSplit, uint8_t *lseSplit,
    qfa_c4::QfaC4AttentionParams params);

int LaunchQfaC4Hot128Fp4Full(
    void *stream, uint32_t aicBlocks,
    uint8_t *query, uint8_t *kCache, uint8_t *kScaleCache, uint8_t *vCache, uint8_t *vScaleCache,
    uint8_t *curK, uint8_t *curV, uint8_t *hotK, uint8_t *hotV, uint8_t *hotPos,
    uint8_t *hotBanks, uint8_t *blockTable, uint8_t *cuSeqlensQ, uint8_t *sequsedKv,
    uint8_t *attnOut, uint8_t *lseOut, uint8_t *oSplit, uint8_t *lseSplit,
    qfa_c4::QfaC4AttentionParams params);
}

static inline uint8_t *ptr_u8(const torch::Tensor &t) {
    return t.defined() && t.numel() > 0 ? reinterpret_cast<uint8_t *>(t.data_ptr()) : nullptr;
}

template <bool FULL_FP4>
static std::tuple<torch::Tensor, torch::Tensor> attention_fp4_impl(
    const torch::Tensor &query,
    const torch::Tensor &k_cache, const torch::Tensor &k_scale_cache,
    const torch::Tensor &v_cache, const torch::Tensor &v_scale_cache,
    const torch::Tensor &cur_k, const torch::Tensor &cur_v,
    const torch::Tensor &hot_k, const torch::Tensor &hot_v, const torch::Tensor &hot_pos,
    const torch::Tensor &hot_banks, const torch::Tensor &block_table,
    const torch::Tensor &cu_seqlens_q, const torch::Tensor &seqused_kv,
    const c10::optional<torch::Tensor> &sink_q_opt,
    const c10::optional<torch::Tensor> &sink_k_opt,
    double softmax_scale, int64_t sliding_window, int64_t hot_window,
    int64_t max_seqlen_q, int64_t num_splits_hint, bool prefill_cur_hot) {

    const int64_t total_q = query.size(0);
    const int64_t num_q_heads = query.size(1);
    const int64_t num_kv_heads = k_cache.size(1);
    const int64_t batch_size = seqused_kv.size(0);
    const int64_t G = num_q_heads / num_kv_heads;

    auto attn_out = torch::empty({total_q, num_q_heads, 128}, query.options());
    auto lse_out = torch::empty({num_q_heads, total_q}, query.options().dtype(torch::kFloat32));
    if (total_q == 0 || batch_size == 0) {
        return {attn_out, lse_out};
    }

    const bool is_decode_merged = (max_seqlen_q > 0 && (G * max_seqlen_q <= 64));
    uint32_t num_splits = 1;
    if (is_decode_merged) {
        if (num_splits_hint > 0) {
            num_splits = static_cast<uint32_t>(num_splits_hint);
        } else {
            const uint32_t base_units = static_cast<uint32_t>(batch_size * num_kv_heads);
            num_splits = (base_units < 32u) ? (32u / base_units) : 1u;
            if (num_splits > 32u) num_splits = 32u;
            if (num_splits < 1u) num_splits = 1u;
        }
    }

    torch::Tensor o_split, lse_split;
    if (num_splits > 1u) {
        o_split = torch::empty({total_q, num_q_heads, static_cast<int64_t>(num_splits), 128},
                               query.options().dtype(torch::kFloat32));
        lse_split = torch::empty({total_q, num_q_heads, static_cast<int64_t>(num_splits)},
                                 query.options().dtype(torch::kFloat32));
    } else {
        o_split = torch::empty({0}, query.options().dtype(torch::kFloat32));
        lse_split = torch::empty({0}, query.options().dtype(torch::kFloat32));
    }

    auto q_c = query.contiguous();
    auto ck_c = cur_k.contiguous();
    auto cv_c = cur_v.contiguous();
    auto hb_c = hot_banks.contiguous();
    auto bt_c = block_table.contiguous();
    auto cq_c = cu_seqlens_q.contiguous();
    auto sk_c = seqused_kv.contiguous();
    auto kc = k_cache; auto ksc = k_scale_cache; auto vc = v_cache; auto vsc = v_scale_cache;
    auto hk = hot_k; auto hv = hot_v; auto hp = hot_pos;

    qfa_c4::QfaC4AttentionParams p{};
    p.batchSize = static_cast<uint32_t>(batch_size);
    p.totalQTokens = static_cast<uint32_t>(total_q);
    p.numQHeads = static_cast<uint32_t>(num_q_heads);
    p.numKvHeads = static_cast<uint32_t>(num_kv_heads);
    p.maxBlocksPerSeq = static_cast<uint32_t>(bt_c.size(1));
    p.pageStrideBytes = static_cast<uint64_t>(k_cache.stride(0)) * static_cast<uint64_t>(k_cache.element_size());
    p.numSplits = num_splits;
    p.slidingWindow = static_cast<int32_t>(sliding_window);
    p.hotWindow = static_cast<int32_t>(hot_window);
    p.hotCap = hot_k.defined() && hot_k.numel() > 0 ? static_cast<uint32_t>(hot_k.size(1)) : 0u;
    p.maxReqs = hot_k.defined() && hot_k.numel() > 0 ? static_cast<uint32_t>(hot_k.size(0)) : 0u;
    p.isDecodeMerged = is_decode_merged ? 1u : 0u;
    p.numWorkUnits = 0u;
    p.softmaxScale = static_cast<float>(softmax_scale);
    p.prefillCurHot = prefill_cur_hot ? 1u : 0u;

    void *stream = c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand::RunOpApiV2(FULL_FP4 ? "qfa_c4_fp4_full" : "qfa_c4_fp4_mm1", [=]() -> int {
        if constexpr (FULL_FP4) {
            return LaunchQfaC4Hot128Fp4Full(
                stream, 32u,
                ptr_u8(q_c), ptr_u8(kc), ptr_u8(ksc), ptr_u8(vc), ptr_u8(vsc),
                ptr_u8(ck_c), ptr_u8(cv_c), ptr_u8(hk), ptr_u8(hv), ptr_u8(hp),
                ptr_u8(hb_c), ptr_u8(bt_c), ptr_u8(cq_c), ptr_u8(sk_c),
                ptr_u8(attn_out), ptr_u8(lse_out), ptr_u8(o_split), ptr_u8(lse_split), p);
        } else {
            return LaunchQfaC4Hot128Fp4Mm1(
                stream, 32u,
                ptr_u8(q_c), ptr_u8(kc), ptr_u8(ksc), ptr_u8(vc), ptr_u8(vsc),
                ptr_u8(ck_c), ptr_u8(cv_c), ptr_u8(hk), ptr_u8(hv), ptr_u8(hp),
                ptr_u8(hb_c), ptr_u8(bt_c), ptr_u8(cq_c), ptr_u8(sk_c),
                ptr_u8(attn_out), ptr_u8(lse_out), ptr_u8(o_split), ptr_u8(lse_split), p);
        }
    });

    if (num_splits > 1u) {
        const bool has_sink = sink_q_opt.has_value() && sink_q_opt->defined() &&
                              sink_k_opt.has_value() && sink_k_opt->defined();
        torch::Tensor sq = has_sink ? sink_q_opt->contiguous() : torch::Tensor();
        torch::Tensor sk = has_sink ? sink_k_opt->to(torch::kFloat32).contiguous() : torch::Tensor();
        const uint32_t has_sink_u = has_sink ? 1u : 0u;
        const float scale_f = static_cast<float>(softmax_scale);
        at_npu::native::OpCommand::RunOpApiV2("qfa_c4_split_reduce_sink", [=]() -> int {
            return LaunchQfaC4SplitReduceSink(
                stream, ptr_u8(o_split), ptr_u8(lse_split),
                ptr_u8(sq), ptr_u8(sk), ptr_u8(attn_out), ptr_u8(lse_out),
                static_cast<uint32_t>(total_q), static_cast<uint32_t>(num_q_heads),
                static_cast<uint32_t>(num_kv_heads), num_splits,
                has_sink_u, scale_f);
        });
    }
    return {attn_out, lse_out};
}

static void quant_scatter_c4_impl(
    const torch::Tensor &cur_k, const torch::Tensor &cur_v,
    const torch::Tensor &k_cache, const torch::Tensor &k_scale_cache,
    const torch::Tensor &v_cache, const torch::Tensor &v_scale_cache,
    const torch::Tensor &slot_mapping) {
    const int64_t num_tokens = cur_k.size(0);
    if (num_tokens == 0) return;
    const int64_t num_kv_heads = cur_k.size(1);
    const uint64_t page_stride = static_cast<uint64_t>(k_cache.stride(0)) * static_cast<uint64_t>(k_cache.element_size());
    const uint32_t slot_i64 = (slot_mapping.scalar_type() == torch::kInt64) ? 1u : 0u;
    auto ck = cur_k.contiguous();
    auto cv = cur_v.contiguous();
    auto sm = slot_mapping.contiguous();
    auto kc = k_cache; auto ksc = k_scale_cache; auto vc = v_cache; auto vsc = v_scale_cache;
    void *stream = c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand::RunOpApiV2("qfa_c4_quant_scatter", [=]() -> int {
        return LaunchC4FusedQuantScatterCommit(
            stream, ptr_u8(ck), ptr_u8(cv),
            ptr_u8(kc), ptr_u8(ksc), ptr_u8(vc), ptr_u8(vsc), ptr_u8(sm),
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            static_cast<uint32_t>(num_tokens), static_cast<uint32_t>(num_kv_heads),
            page_stride, slot_i64, 0u, 0u, 0u, 0, 0u);
    });
}

static void quant_scatter_commit_c4_impl(
    const torch::Tensor &cur_k, const torch::Tensor &cur_v,
    const torch::Tensor &k_cache, const torch::Tensor &k_scale_cache,
    const torch::Tensor &v_cache, const torch::Tensor &v_scale_cache,
    const torch::Tensor &slot_mapping,
    const torch::Tensor &hot_k, const torch::Tensor &hot_v, const torch::Tensor &hot_pos,
    const torch::Tensor &hot_banks, const torch::Tensor &cu_seqlens_q,
    const torch::Tensor &seqused_kv, int64_t hot_window) {
    const int64_t num_tokens = cur_k.size(0);
    if (num_tokens == 0) return;
    const int64_t num_kv_heads = cur_k.size(1);
    const uint64_t page_stride = static_cast<uint64_t>(k_cache.stride(0)) * static_cast<uint64_t>(k_cache.element_size());
    const uint32_t slot_i64 = (slot_mapping.scalar_type() == torch::kInt64) ? 1u : 0u;
    const uint32_t batch_size = static_cast<uint32_t>(seqused_kv.size(0));
    const uint32_t max_reqs = hot_k.defined() && hot_k.numel() > 0 ? static_cast<uint32_t>(hot_k.size(0)) : 0u;
    const uint32_t hot_cap = hot_k.defined() && hot_k.numel() > 0 ? static_cast<uint32_t>(hot_k.size(1)) : 0u;
    const uint32_t do_commit = (hot_window > 0 && hot_cap > 0u && max_reqs > 0u && batch_size > 0u) ? 1u : 0u;
    auto ck = cur_k.contiguous();
    auto cv = cur_v.contiguous();
    auto sm = slot_mapping.contiguous();
    auto hb = hot_banks.contiguous();
    auto cq = cu_seqlens_q.contiguous();
    auto sk = seqused_kv.contiguous();
    auto kc = k_cache; auto ksc = k_scale_cache; auto vc = v_cache; auto vsc = v_scale_cache;
    auto hk = hot_k; auto hv = hot_v; auto hp = hot_pos;
    void *stream = c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand::RunOpApiV2("qfa_c4_quant_scatter_commit", [=]() -> int {
        return LaunchC4FusedQuantScatterCommit(
            stream, ptr_u8(ck), ptr_u8(cv),
            ptr_u8(kc), ptr_u8(ksc), ptr_u8(vc), ptr_u8(vsc), ptr_u8(sm),
            ptr_u8(hk), ptr_u8(hv), ptr_u8(hp), ptr_u8(hb), ptr_u8(cq), ptr_u8(sk),
            static_cast<uint32_t>(num_tokens), static_cast<uint32_t>(num_kv_heads),
            page_stride, slot_i64, batch_size, hot_cap, max_reqs,
            static_cast<int32_t>(hot_window), do_commit);
    });
}

TORCH_LIBRARY(qfa_c4_v3, m) {
    m.def("quant_scatter_c4(Tensor cur_k, Tensor cur_v, Tensor(a!) k_cache, Tensor(b!) k_scale_cache, "
          "Tensor(c!) v_cache, Tensor(d!) v_scale_cache, Tensor slot_mapping) -> ()");
    m.def("quant_scatter_commit_c4(Tensor cur_k, Tensor cur_v, Tensor(a!) k_cache, Tensor(b!) k_scale_cache, "
          "Tensor(c!) v_cache, Tensor(d!) v_scale_cache, Tensor slot_mapping, "
          "Tensor(e!) hot_k, Tensor(f!) hot_v, Tensor(g!) hot_pos, Tensor hot_banks, "
          "Tensor cu_seqlens_q, Tensor seqused_kv, int hot_window) -> ()");
    m.def("attention_fp4_mm1(Tensor query, Tensor k_cache, Tensor k_scale_cache, Tensor v_cache, Tensor v_scale_cache, "
          "Tensor cur_k, Tensor cur_v, Tensor hot_k, Tensor hot_v, Tensor hot_pos, "
          "Tensor hot_banks, Tensor block_table, Tensor cu_seqlens_q, Tensor seqused_kv, "
          "Tensor? sink_q, Tensor? sink_k, float softmax_scale, int sliding_window, "
          "int hot_window, int max_seqlen_q, int num_splits_hint, bool prefill_cur_hot=True) -> (Tensor, Tensor)");
    m.def("attention_fp4_full(Tensor query, Tensor k_cache, Tensor k_scale_cache, Tensor v_cache, Tensor v_scale_cache, "
          "Tensor cur_k, Tensor cur_v, Tensor hot_k, Tensor hot_v, Tensor hot_pos, "
          "Tensor hot_banks, Tensor block_table, Tensor cu_seqlens_q, Tensor seqused_kv, "
          "Tensor? sink_q, Tensor? sink_k, float softmax_scale, int sliding_window, "
          "int hot_window, int max_seqlen_q, int num_splits_hint, bool prefill_cur_hot=True) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(qfa_c4_v3, PrivateUse1, m) {
    m.impl("quant_scatter_c4", &quant_scatter_c4_impl);
    m.impl("quant_scatter_commit_c4", &quant_scatter_commit_c4_impl);
    m.impl("attention_fp4_mm1", &attention_fp4_impl<false>);
    m.impl("attention_fp4_full", &attention_fp4_impl<true>);
}
