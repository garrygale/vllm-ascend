// SPDX-License-Identifier: Apache-2.0
// Host bridge for the separately supplied CANN-licensed Catlass kernel.
#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif
#include "acl/acl.h"

#include "fai_kernel.cpp"
#include "fai_tiling.cpp"
#include "helper.hpp"

extern "C" __attribute__((visibility("default"))) uint32_t tree_a2_abi() { return 1; }
extern "C" __attribute__((visibility("default"))) uint32_t tree_a2_cores() {
    return platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
}
extern "C" __attribute__((visibility("default"))) size_t tree_a2_tiling_size() { return sizeof(FATilingData); }
extern "C" __attribute__((visibility("default"))) size_t tree_a2_workspace_size(uint32_t cores) {
    FATilingData tiling{};
    FAInferTiling::FillWorkSpaceTilingData(cores, tiling);
    return tiling.workSpaceSize;
}
static int tree_a2_single_tiling(void* dst, uint32_t cores, int64_t qlen,
                                int64_t kvlen, uint32_t blocks, int64_t max_queries) {
    if (!dst || !cores || qlen < 1 || qlen > max_queries || kvlen <= qlen) return -1;
    FAInferTiling::FAInfo info{};
    info.numTokens = qlen; info.numHeads = 32; info.kvHeads = 8;
    info.embeddingSize = 128; info.numBlocks = blocks; info.blockSize = 128;
    info.batch = 1; info.qSeqlenList = &qlen; info.kvSeqlenList = &kvlen;
    info.maskType = FAInferTiling::MaskType::MASK_SPEC;
    static_cast<FATilingData*>(dst)->maskBatchStride = 0;
    return FAInferTiling::GetFATilingParam(info, cores, *static_cast<FATilingData*>(dst));
}
extern "C" __attribute__((visibility("default"))) int tree_a2_tiling(
    void* dst, uint32_t cores, int64_t qlen, int64_t kvlen, uint32_t blocks) {
    return tree_a2_single_tiling(dst, cores, qlen, kvlen, blocks, 32);
}
extern "C" __attribute__((visibility("default"))) int tree_a2_tiling_wide(
    void* dst, uint32_t cores, int64_t qlen, int64_t kvlen, uint32_t blocks) {
    return tree_a2_single_tiling(dst, cores, qlen, kvlen, blocks, 64);
}

static int tree_a2_launch_impl(
    void* stream, void* q, void* k, void* v, void* mask, void* table, void* out,
    void* qlen, void* kvlen, void* workspace, void* tiling, void* statistics,
    uint32_t cores, uint32_t statistic_rows) {
    if (!stream || !q || !k || !v || !mask || !table || !out || !qlen ||
        !kvlen || !workspace || !tiling || !statistics || !cores || !statistic_rows) return -1;
    uint64_t sync = 0;
    auto status = aclrtGetHardwareSyncAddr(reinterpret_cast<void**>(&sync));
    if (status != ACL_SUCCESS) return status;
    FATilingData host{};
    FAInferTiling::FillWorkSpaceTilingData(cores, host);
    auto* s = static_cast<uint8_t*>(workspace);
    auto* p = s + host.mm1OutSize;
    auto* ot = p + host.smOnlineOutSize;
    auto* ou = ot + host.mm2OutSize;
    auto* l = static_cast<uint8_t*>(statistics);
    auto* m = l + static_cast<size_t>(statistic_rows) * 32 * sizeof(float);
    FAInferBf16<<<cores, nullptr, static_cast<aclrtStream>(stream)>>>(
        sync, static_cast<uint8_t*>(q), static_cast<uint8_t*>(k),
        static_cast<uint8_t*>(v), static_cast<uint8_t*>(mask),
        static_cast<uint8_t*>(table), static_cast<uint8_t*>(out),
        static_cast<uint8_t*>(qlen), static_cast<uint8_t*>(kvlen),
        s, p, ot, ou, static_cast<uint8_t*>(tiling), l, m);
    return 0; // Asynchronous device errors surface at the next stream synchronization.
}

// Separate capability symbol preserves the existing single-request API.
extern "C" __attribute__((visibility("default"))) uint32_t tree_a2_batch_abi() { return 1; }
extern "C" __attribute__((visibility("default"))) int tree_a2_batch_tiling(
    void* dst, uint32_t cores, uint32_t batch, int64_t* qlens, int64_t* kvlens, uint32_t blocks) {
    if (!dst || !cores || !batch || !qlens || !kvlens || !blocks || batch > 0x7fffffffu / 32) return -1;
    int64_t tokens = 0;
    for (uint32_t row = 0; row < batch; ++row) {
        if (qlens[row] < 1 || qlens[row] > 32 || kvlens[row] <= qlens[row]
            || kvlens[row] > static_cast<int64_t>(blocks) * 128) return -1;
        tokens += qlens[row];
    }
    FAInferTiling::FAInfo info{};
    info.numTokens = static_cast<int32_t>(tokens); info.numHeads = 32; info.kvHeads = 8;
    info.embeddingSize = 128; info.numBlocks = blocks; info.blockSize = 128;
    info.batch = batch; info.qSeqlenList = qlens; info.kvSeqlenList = kvlens;
    info.maskType = FAInferTiling::MaskType::MASK_SPEC;
    auto& tiling = *static_cast<FATilingData*>(dst);
    int rc = FAInferTiling::GetFATilingParam(info, cores, tiling);
    tiling.maskBatchStride = 1024ULL * 1024ULL;
    return rc;
}
extern "C" __attribute__((visibility("default"))) int tree_a2_launch(
    void* stream, void* q, void* k, void* v, void* mask, void* table, void* out,
    void* qlen, void* kvlen, void* workspace, void* tiling, void* statistics, uint32_t cores) {
    return tree_a2_launch_impl(stream,q,k,v,mask,table,out,qlen,kvlen,workspace,tiling,statistics,cores,32);
}
extern "C" __attribute__((visibility("default"))) int tree_a2_launch_wide(
    void* stream, void* q, void* k, void* v, void* mask, void* table, void* out,
    void* qlen, void* kvlen, void* workspace, void* tiling, void* statistics, uint32_t cores) {
    return tree_a2_launch_impl(stream,q,k,v,mask,table,out,qlen,kvlen,workspace,tiling,statistics,cores,64);
}
extern "C" __attribute__((visibility("default"))) int tree_a2_launch_batch(
    void* stream, void* q, void* k, void* v, void* mask, void* table, void* out,
    void* qlen, void* kvlen, void* workspace, void* tiling, void* statistics,
    uint32_t cores, uint32_t statistic_rows) {
    return tree_a2_launch_impl(stream,q,k,v,mask,table,out,qlen,kvlen,workspace,tiling,statistics,cores,statistic_rows);
}

extern "C" __attribute__((visibility("default"))) int tree_a2_slice_tiling(
    void* dst, uint32_t cores, uint32_t batch, int64_t* qlens, int64_t* kvlens,
    uint32_t blocks, uint32_t masked) {
    int rc = tree_a2_batch_tiling(dst, cores, batch, qlens, kvlens, blocks);
    if (!rc && !masked) static_cast<FATilingData*>(dst)->maskType = 0;
    return rc;
}

extern "C" __attribute__((visibility("default"))) int tree_a2_combine2(
    void* stream, void* o0, void* o1, void* stats0, void* stats1, void* out,
    uint32_t tokens, uint32_t capacity) {
    if (!stream || !o0 || !o1 || !stats0 || !stats1 || !out || !tokens || tokens > capacity) return -1;
    auto* l0 = static_cast<float*>(stats0);
    auto* l1 = static_cast<float*>(stats1);
    uint32_t rows = tokens * 32;
    FACombine2<<<(rows + 55) / 56, nullptr, static_cast<aclrtStream>(stream)>>>(
        static_cast<uint8_t*>(o0), static_cast<uint8_t*>(o1), l0, l1,
        l0 + capacity * 32, l1 + capacity * 32, static_cast<uint8_t*>(out), rows);
    return 0;
}
