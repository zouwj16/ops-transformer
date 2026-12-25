#pragma once
#include <cstdint>

// Packet-packed C4 (MXFP4) KV cache physical page layout per (block, kv_head):
//   [K_fp4 (512*64 = 32768B) | K_scale (512*4 = 2048B) |
//    V_fp4 (512*64 = 32768B) | V_scale (512*4 = 2048B)] = 69632B = 68 KiB
namespace qfa_c4 {

constexpr uint32_t HEAD_DIM = 128;
constexpr uint32_t FP4_BYTES_PER_ROW = 64;   // 128 elements packed as fp4x2
constexpr uint32_t SCALE_BYTES_PER_ROW = 4;  // 128 / 32 = 4 e8m0 bytes
constexpr uint32_t BLOCK_SIZE = 512;

constexpr uint64_t K_FP4_BYTES   = BLOCK_SIZE * FP4_BYTES_PER_ROW;   // 32768
constexpr uint64_t K_SCALE_BYTES = BLOCK_SIZE * SCALE_BYTES_PER_ROW; //  2048
constexpr uint64_t V_FP4_BYTES   = BLOCK_SIZE * FP4_BYTES_PER_ROW;   // 32768
constexpr uint64_t V_SCALE_BYTES = BLOCK_SIZE * SCALE_BYTES_PER_ROW; //  2048
constexpr uint64_t HEAD_PACKET_BYTES = K_FP4_BYTES + K_SCALE_BYTES + V_FP4_BYTES + V_SCALE_BYTES; // 69632

constexpr uint32_t S2_TILE = 128;
constexpr uint32_t M_TILE  = 64;

struct QfaC4AttentionParams {
    uint32_t batchSize;
    uint32_t totalQTokens;
    uint32_t numQHeads;
    uint32_t numKvHeads;
    uint32_t maxBlocksPerSeq;
    uint64_t pageStrideBytes;   // dim0 stride of paged cache in bytes
    uint32_t numSplits;         // >1 for Decode Split-KV, 1 for Prefill/unsplit
    int32_t  slidingWindow;     // <=0 for Global Full, >0 (e.g. 4096) for SWA
    int32_t  hotWindow;         // 128 for Hot128, 0 for Pure C4 ablation
    uint32_t hotCap;            // ring capacity per req (power of 2: 128 or 256)
    uint32_t maxReqs;           // ring pool size
    uint32_t isDecodeMerged;    // 1: GQA-merged (G*q_len <= 64), 0: Prefill per-qhead M_TILE=64
    uint32_t numWorkUnits;
    uint32_t prefillCurHot;      // total work units distributed across AIC cores
    float    softmaxScale;
};

} // namespace qfa_c4
