/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// By setting the K_MAX_SHAPE_DIM macro, the dimension of the AscendC Tensor's ShapeInfo is configured to 0,
// optimizing stack space. If you need to use the ShapeInfo of the AscendC Tensor, please undefine this macro.
#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

// Helper methods to check for errors
#include <iostream>
#include <cstdio>
#include "fai_kernel.cpp"
#include "fai_tiling.cpp"
#include "golden.hpp"
#include "helper.hpp"

using namespace std;

// This code section describes the parameters to execute the run function.
struct Options {
    static constexpr auto HELPER =
        "Usage: fai batch qSeqlen kvSeqlen numHeads kvHeads embeddingSize isVariedLen maskType [--dtype DTYPE "
        "--datapath DATA_PATH --device DEVICE_ID]\n";
    static constexpr auto MIN_ARGS = 7;

    // Define default value.
    uint32_t batch{0};
    uint32_t qSeqlen{0};
    uint32_t kvSeqlen{0};
    uint32_t numHeads{0};
    uint32_t kvHeads{0};
    uint32_t embeddingSize{0};
    uint32_t isVariedLen{0};
    uint32_t maskType{0};
    uint32_t deviceId{0};
    uint32_t blockSize{128};
    string dataType = "half";
    string dataPath = "../../examples/23_flash_attention_infer/data";

    Options() = default;

    // Define function to parse the command-line arguments.
    int Parse(int argc, const char** argv)
    {
        // The number of arguments must >= 7.
        if (argc < MIN_ARGS) {
            printf(HELPER);
            return -1;
        }

        // Allocate arguments to parameters.
        uint32_t argIndex = 1;
        batch = atoi(argv[argIndex++]);
        qSeqlen = atoi(argv[argIndex++]);
        kvSeqlen = atoi(argv[argIndex++]);
        numHeads = atoi(argv[argIndex++]);
        kvHeads = atoi(argv[argIndex++]);
        embeddingSize = atoi(argv[argIndex++]);
        isVariedLen = atoi(argv[argIndex++]);
        maskType = atoi(argv[argIndex++]);
        while (argIndex < argc) {
            string flag = string(argv[argIndex++]);
            if (flag == "--datapath") {
                dataPath = string(argv[argIndex++]);
            } else if (flag == "--device") {
                deviceId = atoi(argv[argIndex++]);
            } else if (flag == "--dtype") {
                dataType = string(argv[argIndex++]);
            } else {
                printf(HELPER);
                return -1;
            }
        }
        return 0;
    }
};

static void AllocMem(uint8_t** host, uint8_t** device, size_t size)
{
    ACL_CHECK(aclrtMallocHost(reinterpret_cast<void**>(host), size));
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(device), size, ACL_MEM_MALLOC_HUGE_FIRST));
}

static void FreeMem(uint8_t* host, uint8_t* device)
{
    if (host != nullptr) {
        ACL_CHECK(aclrtFreeHost(host));
    }
    if (device != nullptr) {
        ACL_CHECK(aclrtFree(device));
    }
}

static bool CanImplement(
    int32_t batch, int32_t qSeqlen, int32_t kvSeqlen, int32_t numHeads, int32_t kvHeads, int32_t embeddingSize,
    int32_t isVariedLen, int32_t maskType, const string& dataType)
{
    if (batch < 1 || qSeqlen < 1 || kvSeqlen < 1 || numHeads < 1 || kvHeads < 1) {
        cerr << "[ERROR] batch/qSeqlen/kvSeqlen/numHeads/kvHeads must all be positive, got batch=" << batch
             << ", qSeqlen=" << qSeqlen << ", kvSeqlen=" << kvSeqlen << ", numHeads=" << numHeads
             << ", kvHeads=" << kvHeads << endl;
        return false;
    }
    if (numHeads % kvHeads != 0) {
        cerr << "[ERROR] numHeads (" << numHeads << ") must be a positive multiple of kvHeads (" << kvHeads
             << ") for GQA/MQA." << endl;
        return false;
    }
    if (qSeqlen > kvSeqlen) {
        cerr << "[ERROR] qSeqlen (" << qSeqlen << ") must not exceed kvSeqlen (" << kvSeqlen << ")." << endl;
        return false;
    }
    if ((dataType != "half") && (dataType != "bf16")) {
        cerr << "[ERROR] dtype must be 'half' or 'bf16'." << endl;
        return false;
    }
    if (embeddingSize != 128) {
        cerr << "[ERROR] embeddingSize must be 128 (headDim fixed by the kernel template), got " << embeddingSize
             << endl;
        return false;
    }
    if (isVariedLen != 0) {
        cerr << "[ERROR] isVariedLen must be 0 (variable-length sequences are not supported yet), got " << isVariedLen
             << endl;
        return false;
    }
    if (maskType != 0 && maskType != 1) {
        cerr << "[ERROR] maskType must be 0 (no mask) or 1 (causal mask), got " << maskType << endl;
        return false;
    }
    return true;
}

// Allocate several matrices in NPU device memory and call a
// CATLASS FAI kernel.
static bool Run(const Options& options)
{
    aclrtStream stream{nullptr};
    ACL_CHECK(aclInit(nullptr));
    ACL_CHECK(aclrtSetDevice(options.deviceId));
    ACL_CHECK(aclrtCreateStream(&stream));

    // H2D
    uint8_t* qSeqHost{nullptr};
    uint8_t* qSeqDevice{nullptr};
    uint8_t* kvSeqHost{nullptr};
    uint8_t* kvSeqDevice{nullptr};
    uint8_t* qHost{nullptr};
    uint8_t* qDevice{nullptr};
    uint8_t* kHost{nullptr};
    uint8_t* kDevice{nullptr};
    uint8_t* vHost{nullptr};
    uint8_t* vDevice{nullptr};
    uint8_t* maskHost{nullptr};
    uint8_t* maskDevice{nullptr};
    uint8_t* blockTableHost{nullptr};
    uint8_t* blockTableDevice{nullptr};
    // Device only
    uint8_t* sDevice{nullptr};
    uint8_t* pDevice{nullptr};
    uint8_t* oTempDevice{nullptr};
    uint8_t* oUpdateDevice{nullptr};
    uint8_t* oDevice{nullptr};
    uint8_t* tilingDevice{nullptr};
    void* qNtokens{nullptr};
    void* tilingHost{nullptr};

    const auto aclReleaseEarly = [&]() {
        FreeMem(qSeqHost, qSeqDevice);
        FreeMem(kvSeqHost, kvSeqDevice);
        FreeMem(qHost, qDevice);
        FreeMem(kHost, kDevice);
        FreeMem(vHost, vDevice);
        FreeMem(maskHost, maskDevice);
        FreeMem(blockTableHost, blockTableDevice);
        if (tilingHost != nullptr) {
            ACL_CHECK(aclrtFreeHost(tilingHost));
        }
        if (qNtokens != nullptr) {
            ACL_CHECK(aclrtFreeHost(qNtokens));
        }
        ACL_CHECK(aclrtDestroyStream(stream));
        ACL_CHECK(aclrtResetDevice(options.deviceId));
        ACL_CHECK(aclFinalize());
    };

    const auto aclDeviceReleaseEarly = [&]() {
        if (sDevice != nullptr) {
            ACL_CHECK(aclrtFree(sDevice));
        }
        if (pDevice != nullptr) {
            ACL_CHECK(aclrtFree(pDevice));
        }
        if (oTempDevice != nullptr) {
            ACL_CHECK(aclrtFree(oTempDevice));
        }
        if (oUpdateDevice != nullptr) {
            ACL_CHECK(aclrtFree(oUpdateDevice));
        }
        if (oDevice != nullptr) {
            ACL_CHECK(aclrtFree(oDevice));
        }
        if (tilingDevice != nullptr) {
            ACL_CHECK(aclrtFree(tilingDevice));
        }
    };

    // Get the number of cube cores of the current hardware
    auto aicCoreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();

    // Parameters initialization.
    int32_t batch = options.batch;
    int32_t qSeqlen = options.qSeqlen;
    int32_t kvSeqlen = options.kvSeqlen;
    int32_t numHeads = options.numHeads;
    int32_t kvHeads = options.kvHeads;
    int32_t embeddingSize = options.embeddingSize;
    int32_t blockSize = options.blockSize;
    int32_t maskType = options.maskType;
    string dataType = options.dataType;
    string dataPath = options.dataPath;
    int32_t maxKvSeqlen = kvSeqlen;
    int32_t numBlocks = batch * ((maxKvSeqlen + blockSize - 1) / blockSize);

    if (!CanImplement(
            batch, qSeqlen, kvSeqlen, numHeads, kvHeads, embeddingSize, options.isVariedLen, maskType, dataType)) {
        aclReleaseEarly();
        return false;
    }

    // read qNtokens num
    ACL_CHECK(aclrtMallocHost(&qNtokens, 1 * sizeof(int32_t)));
    if (!ReadFile(dataPath + "/q_ntokens.bin", qNtokens, 1 * sizeof(int32_t))) {
        aclReleaseEarly();
        return false;
    }
    int32_t numTokens = static_cast<int32_t*>(qNtokens)[0];

    uint64_t seqArraySize = batch * sizeof(int64_t);
    uint64_t qoSize = (uint64_t)numTokens * (uint64_t)numHeads * (uint64_t)embeddingSize * sizeof(fp16_t);
    uint64_t kvSize =
        (uint64_t)numBlocks * (uint64_t)blockSize * (uint64_t)kvHeads * (uint64_t)embeddingSize * sizeof(fp16_t);
    uint64_t maskSize = 1024 * 1024 * sizeof(fp16_t);
    uint64_t blockTableSize =
        static_cast<uint64_t>(batch * ((maxKvSeqlen + blockSize - 1) / blockSize) * sizeof(int32_t));
    // ?????
    uint32_t tilingSize = sizeof(FATilingData);

    // Allocate matrices in host and device memory.
    AllocMem(&qSeqHost, &qSeqDevice, seqArraySize);
    if (!ReadFile(dataPath + "/q_seqlen.bin", qSeqHost, seqArraySize)) {
        aclReleaseEarly();
        return false;
    }
    ACL_CHECK(aclrtMemcpy(qSeqDevice, seqArraySize, qSeqHost, seqArraySize, ACL_MEMCPY_HOST_TO_DEVICE));

    // Allocate matrices in host and device memory.
    AllocMem(&kvSeqHost, &kvSeqDevice, seqArraySize);
    if (!ReadFile(dataPath + "/kv_seqlen.bin", kvSeqHost, seqArraySize)) {
        aclReleaseEarly();
        return false;
    }
    ACL_CHECK(aclrtMemcpy(kvSeqDevice, seqArraySize, kvSeqHost, seqArraySize, ACL_MEMCPY_HOST_TO_DEVICE));

    // Allocate matrices in host and device memory and load Matrix q.
    AllocMem(&qHost, &qDevice, qoSize);
    if (!ReadFile(dataPath + "/q.bin", qHost, qoSize)) {
        aclReleaseEarly();
        return false;
    }
    ACL_CHECK(aclrtMemcpy(qDevice, qoSize, qHost, qoSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // Allocate matrices in host and device memory and load Matrix k.
    AllocMem(&kHost, &kDevice, kvSize);
    if (!ReadFile(dataPath + "/k.bin", kHost, kvSize)) {
        aclReleaseEarly();
        return false;
    }
    ACL_CHECK(aclrtMemcpy(kDevice, kvSize, kHost, kvSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // Allocate matrices in host and device memory and load Matrix v.
    AllocMem(&vHost, &vDevice, kvSize);
    if (!ReadFile(dataPath + "/v.bin", vHost, kvSize)) {
        aclReleaseEarly();
        return false;
    }
    ACL_CHECK(aclrtMemcpy(vDevice, kvSize, vHost, kvSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // Allocate matrices in host and device memory and load Matrix v.
    if (maskType == 1) {
        AllocMem(&maskHost, &maskDevice, maskSize);
        if (!ReadFile(dataPath + "/mask.bin", maskHost, maskSize)) {
            aclReleaseEarly();
            return false;
        }
        ACL_CHECK(aclrtMemcpy(maskDevice, maskSize, maskHost, maskSize, ACL_MEMCPY_HOST_TO_DEVICE));
    }

    // Allocate matrices in host and device memory and load Matrix block_table.
    AllocMem(&blockTableHost, &blockTableDevice, blockTableSize);
    if (!ReadFile(dataPath + "/block_table.bin", blockTableHost, blockTableSize)) {
        aclReleaseEarly();
        return false;
    }
    ACL_CHECK(aclrtMemcpy(blockTableDevice, blockTableSize, blockTableHost, blockTableSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // Allocate matrices in device memory for workspace.
    // One base workspace block contains 65536 elements.
    uint64_t mm1OutSize = aicCoreNum * FAInferTiling::WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * FAInferTiling::NUM3;
    uint64_t smOnlineOutSize =
        aicCoreNum * FAInferTiling::WORKSPACE_BLOCK_SIZE_DB * sizeof(fp16_t) * FAInferTiling::NUM3;
    uint64_t mm2OutSize = aicCoreNum * FAInferTiling::WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * FAInferTiling::NUM3;
    uint64_t UpdateSize = aicCoreNum * FAInferTiling::WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * FAInferTiling::NUM3;
    uint64_t workSpaceSize = mm1OutSize + smOnlineOutSize + mm2OutSize + UpdateSize;

    ACL_CHECK(aclrtMalloc((void**)(&sDevice), mm1OutSize, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc((void**)(&pDevice), smOnlineOutSize, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc((void**)(&oTempDevice), mm2OutSize, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc((void**)(&oUpdateDevice), UpdateSize, ACL_MEM_MALLOC_HUGE_FIRST));

    ACL_CHECK(aclrtMalloc((void**)(&oDevice), qoSize * 2, ACL_MEM_MALLOC_HUGE_FIRST));
    void* partialLDevice{nullptr};
    uint64_t partialLSize = (qoSize / 2 / embeddingSize) * 2 * sizeof(float);   // [l | m]
    ACL_CHECK(aclrtMalloc(&partialLDevice, partialLSize, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemset(partialLDevice, partialLSize, 0, partialLSize));
    void* partialMDevice{nullptr};
    uint64_t partialMSize = (qoSize / 2 / embeddingSize) * sizeof(float);
    ACL_CHECK(aclrtMalloc(&partialMDevice, partialMSize, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemset(partialMDevice, partialMSize, 0, partialMSize));

    ACL_CHECK(aclrtMalloc((void**)(&tilingDevice), tilingSize, ACL_MEM_MALLOC_HUGE_FIRST));

    // get tiling
    ACL_CHECK(aclrtMallocHost(&tilingHost, tilingSize));
    uint32_t blockDim = aicCoreNum;

    FAInferTiling::FAInfo faInfo;
    faInfo.numTokens = numTokens;
    faInfo.numHeads = numHeads;
    faInfo.embeddingSize = embeddingSize;
    faInfo.numBlocks = numBlocks;
    faInfo.blockSize = blockSize;
    faInfo.kvHeads = kvHeads;
    faInfo.batch = batch;
    faInfo.maskType = static_cast<FAInferTiling::MaskType>(maskType);
    faInfo.qSeqlenList = reinterpret_cast<int64_t*>(qSeqHost);
    faInfo.kvSeqlenList = reinterpret_cast<int64_t*>(kvSeqHost);

    FATilingData faTilingData;

    FAInferTiling::GetFATilingParam(faInfo, blockDim, faTilingData);

    uint32_t tilingKey = 0;

    ACL_CHECK(aclrtMemcpy(tilingDevice, tilingSize, &faTilingData, tilingSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // Prepare hardware sync address
    uint64_t hardwareSyncAddr{0};
    ACL_CHECK(aclrtGetHardwareSyncAddr(reinterpret_cast<void**>(&hardwareSyncAddr)));

    // ---------------- split-KV experiment (FAI_SPLITS=K): K slices over K streams ----------------
    {
        int splits = 1;
        if (const char* e = getenv("FAI_SPLITS")) splits = atoi(e);
        if (splits > 1) {
            const int perBlk = blockSize;
            int sliceKeys = (int)(kvSeqlen / splits);
            sliceKeys -= sliceKeys % perBlk;
            void* zeroMask = nullptr;
            std::vector<aclrtStream> stm(splits);
            std::vector<void*> sS(splits), sP(splits), sOT(splits), sOU(splits), sO(splits), sL(splits), sM(splits),
                                sTL(splits), sKVD(splits);
            std::vector<int> sLen(splits), sStart(splits);
            std::vector<void*> sBT(splits, nullptr);
            std::vector<FATilingData> tl(splits);
            for (int s = 0; s < splits; ++s) {
                sStart[s] = s * sliceKeys;
                sLen[s] = (s == splits - 1) ? (int)(kvSeqlen - sStart[s]) : sliceKeys;
                ACL_CHECK(aclrtCreateStream(&stm[s]));
                ACL_CHECK(aclrtMalloc(&sS[s], mm1OutSize, ACL_MEM_MALLOC_HUGE_FIRST));
                ACL_CHECK(aclrtMalloc(&sP[s], smOnlineOutSize, ACL_MEM_MALLOC_HUGE_FIRST));
                ACL_CHECK(aclrtMalloc(&sOT[s], mm2OutSize, ACL_MEM_MALLOC_HUGE_FIRST));
                ACL_CHECK(aclrtMalloc(&sOU[s], UpdateSize, ACL_MEM_MALLOC_HUGE_FIRST));
                ACL_CHECK(aclrtMalloc(&sO[s], qoSize * 2, ACL_MEM_MALLOC_HUGE_FIRST));
                ACL_CHECK(aclrtMalloc(&sL[s], partialLSize, ACL_MEM_MALLOC_HUGE_FIRST));
                ACL_CHECK(aclrtMalloc(&sM[s], partialMSize, ACL_MEM_MALLOC_HUGE_FIRST));
                ACL_CHECK(aclrtMalloc(&sTL[s], tilingSize, ACL_MEM_MALLOC_HUGE_FIRST));
                // per-batch kv lengths for this slice: the kernel indexes kvSeqlenList[b] for every
                // batch, so a single int64 made batch >= 1 read past the end and emit zeros.
                // Lengths must be the TRUE per-sample value: non-tail slices live inside the
                // shared context so they are the uniform sliceKeys for every sample, but the
                // TAIL slice ends at each sample's own (L + T_b). A uniform scalar tells the
                // kernel a too-long tail for short samples: their real tree keys fall outside
                // the masked window (attended unmasked) while padded-region keys get masked.
                const int64_t* kvLenB = reinterpret_cast<const int64_t*>(kvSeqHost);
                std::vector<int64_t> hl(batch);
                for (int b = 0; b < (int)batch; ++b) {
                    int64_t rest = kvLenB[b] - sStart[s];
                    hl[b] = (s == splits - 1) ? rest : std::min<int64_t>((int64_t)sliceKeys, rest);
                }
                int64_t maxLen = 0;
                for (int b = 0; b < (int)batch; ++b) { maxLen = std::max<int64_t>(maxLen, hl[b]); }
                int64_t* hlPtr = hl.data();
                ACL_CHECK(aclrtMalloc(&sKVD[s], sizeof(int64_t) * batch, ACL_MEM_MALLOC_HUGE_FIRST));
                ACL_CHECK(aclrtMemcpy(sKVD[s], sizeof(int64_t) * batch, hlPtr, sizeof(int64_t) * batch,
                                      ACL_MEMCPY_HOST_TO_DEVICE));
                // The block table is per batch ([batch][per]); offsetting the device pointer by
                // sStart/perBlk shifted only inside row 0, so every batch > 0 read the wrong blocks.
                // Build one table per slice instead, each row keeping its own batch's blocks.
                {
                    // The kernel indexes the table with the *sliced* maxNumBlocksPerBatch, so the table's
                    // row stride must be the slice's block count, not the full-range one.
                    const int per = (int)((kvSeqlen + perBlk - 1) / perBlk);
                    const int sBlk = (int)((maxLen + perBlk - 1) / perBlk);
                    std::vector<int32_t> tbl((size_t)batch * sBlk, 0);
                    const int32_t* hbt = (const int32_t*)blockTableHost;
                    for (int b = 0; b < (int)batch; ++b)
                        for (int j = 0; j < sBlk; ++j)
                            tbl[(size_t)b * sBlk + j] = hbt[(size_t)b * per + sStart[s] / perBlk + j];
                    ACL_CHECK(aclrtMalloc(&sBT[s], tbl.size() * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST));
                    ACL_CHECK(aclrtMemcpy(sBT[s], tbl.size() * sizeof(int32_t), tbl.data(),
                                          tbl.size() * sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE));
                }
                FAInferTiling::FAInfo info = faInfo;
                info.numBlocks = (uint32_t)((maxLen + blockSize - 1) / blockSize);
                info.kvSeqlenList = hlPtr;
                info.maskType = (s == splits - 1) ? static_cast<FAInferTiling::MaskType>(maskType)
                                                  : static_cast<FAInferTiling::MaskType>(0);
                FAInferTiling::GetFATilingParam(info, (uint32_t)(aicCoreNum / splits), tl[s]);
                ACL_CHECK(aclrtMemcpy(sTL[s], tilingSize, &tl[s], tilingSize, ACL_MEMCPY_HOST_TO_DEVICE));
            }
            {   // hoist the zero-mask allocation out of the timed launch loop
                ACL_CHECK(aclrtMalloc(&zeroMask, maskSize, ACL_MEM_MALLOC_HUGE_FIRST));
                ACL_CHECK(aclrtMemset(zeroMask, maskSize, 0, maskSize));
            }
            void* oComb = nullptr;
            ACL_CHECK(aclrtMalloc(&oComb, qoSize, ACL_MEM_MALLOC_HUGE_FIRST));
            aclrtEvent evS1{nullptr};
            ACL_CHECK(aclrtCreateEvent(&evS1));
            auto launch = [&]() {
                for (int s = 0; s < splits; ++s) {
                    uint32_t dim = (uint32_t)(aicCoreNum / splits);
                    void* bt = sBT[s];
                    void* msk = (s != splits - 1) ? zeroMask : maskDevice;
                    if (dataType == "half") {
                        FAInferFp16<<<dim, nullptr, stm[s]>>>(
                            hardwareSyncAddr, qDevice, kDevice, vDevice, (uint8_t*)msk, (uint8_t*)bt, (uint8_t*)sO[s],
                            qSeqDevice, (uint8_t*)sKVD[s], (uint8_t*)sS[s], (uint8_t*)sP[s], (uint8_t*)sOT[s],
                            (uint8_t*)sOU[s], (uint8_t*)sTL[s], (uint8_t*)sL[s], (uint8_t*)sM[s]);
                    } else {
                        FAInferBf16<<<dim, nullptr, stm[s]>>>(
                            hardwareSyncAddr, qDevice, kDevice, vDevice, (uint8_t*)msk, (uint8_t*)bt, (uint8_t*)sO[s],
                            qSeqDevice, (uint8_t*)sKVD[s], (uint8_t*)sS[s], (uint8_t*)sP[s], (uint8_t*)sOT[s],
                            (uint8_t*)sOU[s], (uint8_t*)sTL[s], (uint8_t*)sL[s], (uint8_t*)sM[s]);
                    }
                }
                if (dataType == "bf16") {
                    ACL_CHECK(aclrtRecordEvent(evS1, stm[1]));
                    ACL_CHECK(aclrtStreamWaitEvent(stm[0], evS1));
                    FACombine2<<<((uint32_t)(qoSize / 2 / embeddingSize) + 55) / 56, nullptr, stm[0]>>>(
                        (uint8_t*)sO[0], (uint8_t*)sO[1], (float*)sL[0], (float*)sL[1],
                        (float*)sM[0], (float*)sM[1], (uint8_t*)oComb,
                        (uint32_t)(qoSize / 2 / embeddingSize));
                }
            };
            for (int w2 = 0; w2 < 5; ++w2) launch();
            for (int s = 0; s < splits; ++s) ACL_CHECK(aclrtSynchronizeStream(stm[s]));
            const int NIT = 20;
            aclrtEvent e0{nullptr}, e1{nullptr};
            ACL_CHECK(aclrtCreateEvent(&e0));
            ACL_CHECK(aclrtCreateEvent(&e1));
            ACL_CHECK(aclrtRecordEvent(e0, stm[0]));
            for (int it = 0; it < NIT; ++it) launch();
            ACL_CHECK(aclrtRecordEvent(e1, stm[0]));
            for (int s = 0; s < splits; ++s) ACL_CHECK(aclrtSynchronizeStream(stm[s]));
            float msSplit{0};
            ACL_CHECK(aclrtEventElapsedTime(&msSplit, e0, e1));
            cout << "TIME_SPLIT " << (msSplit * 1000.0 / NIT) << " us/op (" << splits << " slices, blockDim "
                 << (aicCoreNum / splits) << " each, " << NIT << " iters)" << endl;
            {   // dump the on-device merged result for verification
                std::vector<uint8_t> oc(qoSize);
                ACL_CHECK(aclrtMemcpy(oc.data(), qoSize, oComb, qoSize, ACL_MEMCPY_DEVICE_TO_HOST));
                FILE* fc = fopen((dataPath + "/o_split_dev.bin").c_str(), "wb");
                if (fc) { fwrite(oc.data(), qoSize, 1, fc); fclose(fc); }
            }
            const uint32_t rows = (uint32_t)(qoSize / 2 / embeddingSize);
            std::vector<float> lh((size_t)splits * rows, 0.0f), mh((size_t)splits * rows, 0.0f);
            std::vector<float> acc((size_t)rows * embeddingSize, 0.0f), wsum(rows, 0.0f);
            std::vector<uint8_t> raw(qoSize);
            std::vector<float> of((size_t)rows * embeddingSize);
            std::vector<float> accPre((size_t)rows * embeddingSize, 0.0f);
            std::vector<float> oH((size_t)rows * embeddingSize, 0.0f);
            std::vector<uint8_t> rawPre(qoSize);
            aclrtEvent ec0{nullptr}, ec1{nullptr};
            ACL_CHECK(aclrtCreateEvent(&ec0));
            ACL_CHECK(aclrtCreateEvent(&ec1));
            ACL_CHECK(aclrtRecordEvent(ec0, stm[0]));
            for (int s = 0; s < splits; ++s) {                              // pass 1: collect (l, m)
                ACL_CHECK(aclrtMemcpy(raw.data(), qoSize, sO[s], qoSize, ACL_MEMCPY_DEVICE_TO_HOST));
                (void)raw;
                std::vector<float> t2((size_t)rows);
                ACL_CHECK(aclrtMemcpy(t2.data(), (uint64_t)rows * sizeof(float), sL[s], (uint64_t)rows * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST));
                std::vector<float> t4((size_t)rows);
                ACL_CHECK(aclrtMemcpy(t4.data(), (uint64_t)rows * sizeof(float), sM[s], (uint64_t)rows * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST));
                // l and m are both exported by the rescale epilogue in (token, head) order
                for (uint32_t r = 0; r < rows; ++r) {
                    lh[(size_t)s * rows + r] = t2[r];
                    mh[(size_t)s * rows + r] = t4[r];
                }
            }
            for (int s = 0; s < splits; ++s) {                              // dump per-slice O and (l,m)
                char nm[512];
                ACL_CHECK(aclrtMemcpy(raw.data(), qoSize, sO[s], qoSize, ACL_MEMCPY_DEVICE_TO_HOST));
                snprintf(nm, sizeof(nm), "%s/o_s%d.bin", dataPath.c_str(), s);
                FILE* fo = fopen(nm, "wb");
                if (fo) { fwrite(raw.data(), qoSize, 1, fo); fclose(fo); }
                std::vector<float> t3((size_t)2 * rows);
                ACL_CHECK(aclrtMemcpy(t3.data(), partialLSize, sL[s], partialLSize, ACL_MEMCPY_DEVICE_TO_HOST));
                snprintf(nm, sizeof(nm), "%s/l_s%d.bin", dataPath.c_str(), s);
                FILE* fl = fopen(nm, "wb");
                if (fl) { fwrite(t3.data(), partialLSize, 1, fl); fclose(fl); }
                std::vector<float> t5((size_t)rows);
                ACL_CHECK(aclrtMemcpy(t5.data(), (uint64_t)rows * sizeof(float), sM[s], (uint64_t)rows * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST));
                snprintf(nm, sizeof(nm), "%s/m_s%d.bin", dataPath.c_str(), s);
                FILE* fm2 = fopen(nm, "wb");
                if (fm2) { fwrite(t5.data(), (uint64_t)rows * sizeof(float), 1, fm2); fclose(fm2); }
            }
            for (uint32_t r = 0; r < rows; ++r) {                           // global max per row
                float M = -3.0e38f;
                for (int s = 0; s < splits; ++s) if (lh[(size_t)s * rows + r] > 0.0f) M = std::max(M, mh[(size_t)s * rows + r]);
                for (int s = 0; s < splits; ++s) {
                    float l = lh[(size_t)s * rows + r];
                    if (!(l > 0.0f)) continue;
                    float w = l * expf(mh[(size_t)s * rows + r] - M);
                    wsum[r] += w;
                    lh[(size_t)s * rows + r] = w;                           // reuse as the weight
                }
            }
            for (int s = 0; s < splits; ++s) {                              // pass 2: weighted sum of O
                ACL_CHECK(aclrtMemcpy(raw.data(), qoSize, sO[s], qoSize, ACL_MEMCPY_DEVICE_TO_HOST));
                if (dataType == "half") {
                    const fp16_t* src = reinterpret_cast<const fp16_t*>(raw.data());
                    for (size_t i2 = 0; i2 < of.size(); ++i2) of[i2] = (float)src[i2];
                } else {
                    const bfloat16* src = reinterpret_cast<const bfloat16*>(raw.data());
                    for (size_t i2 = 0; i2 < of.size(); ++i2) of[i2] = (float)src[i2];
                }
                for (uint32_t r = 0; r < rows; ++r) {
                    const float w = lh[(size_t)s * rows + r];
                    if (!(w > 0.0f)) continue;
                    const float* srcRow = of.data() + (size_t)r * embeddingSize;
                    float* dstRow = acc.data() + (size_t)r * embeddingSize;
                    for (uint32_t c = 0; c < (uint32_t)embeddingSize; ++c) dstRow[c] += w * srcRow[c];
                }
            }
            for (uint32_t r = 0; r < rows; ++r) {
                float den = wsum[r] > 0.0f ? wsum[r] : 1.0f;
                for (uint32_t c = 0; c < (uint32_t)embeddingSize; ++c) oH[(size_t)r * embeddingSize + c] = acc[(size_t)r * embeddingSize + c] / den;
            }
            ACL_CHECK(aclrtRecordEvent(ec1, stm[0]));
            ACL_CHECK(aclrtSynchronizeStream(stm[0]));
            {
                float msC{0};
                ACL_CHECK(aclrtEventElapsedTime(&msC, ec0, ec1));
                cout << "TIME_COMBINE " << (msC * 1000.0) << " us (host fp32 merge of " << splits << " slices)"
                     << endl;
            }
            std::vector<fp16_t> outH((size_t)rows * embeddingSize);
            std::vector<bfloat16> outB((size_t)rows * embeddingSize);
            for (size_t i2 = 0; i2 < oH.size(); ++i2) { outH[i2] = (fp16_t)oH[i2]; outB[i2] = (bfloat16)oH[i2]; }
            FILE* fs2 = fopen((dataPath + "/o_split.bin").c_str(), "wb");
            if (fs2) {
                if (dataType == "half") fwrite(outH.data(), outH.size() * 2, 1, fs2);
                else fwrite(outB.data(), outB.size() * 2, 1, fs2);
                fclose(fs2);
            }
            return true;
        }
    }
    bool passed = false;
    for (int i = 0; i < 1; i++) {
        auto launch = [&]() {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    hardwareSyncAddr, qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice,
                    kvSeqDevice, sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice, (uint8_t*)partialLDevice, (uint8_t*)partialMDevice);
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    hardwareSyncAddr, qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice,
                    kvSeqDevice, sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice, (uint8_t*)partialLDevice, (uint8_t*)partialMDevice);
            }
        };
        launch();
        ACL_CHECK(aclrtSynchronizeStream(stream));

        {   // timing: kernel untouched; 5 warmup + 20 iterations under one event pair
            const int NIT = 20, NWARM = 5;
            for (int wi = 0; wi < NWARM; ++wi) launch();
            ACL_CHECK(aclrtSynchronizeStream(stream));
            aclrtEvent ev0{nullptr}, ev1{nullptr};
            ACL_CHECK(aclrtCreateEvent(&ev0));
            ACL_CHECK(aclrtCreateEvent(&ev1));
            ACL_CHECK(aclrtRecordEvent(ev0, stream));
            for (int ti = 0; ti < NIT; ++ti) launch();
            ACL_CHECK(aclrtRecordEvent(ev1, stream));
            ACL_CHECK(aclrtSynchronizeStream(stream));
            float ms{0};
            ACL_CHECK(aclrtEventElapsedTime(&ms, ev0, ev1));
            cout << "TIME " << (ms * 1000.0 / NIT) << " us/op (" << NIT << " iters, batch=" << options.batch
                 << " qSeqlen=" << options.qSeqlen << " kvSeqlen=" << options.kvSeqlen
                 << " maskType=" << options.maskType << ")" << endl;
            aclrtDestroyEvent(ev0);
            aclrtDestroyEvent(ev1);
            launch();
            ACL_CHECK(aclrtSynchronizeStream(stream));
        }
        // Copy the result from device to host
        vector<fp16_t> oHostHalf(qoSize / sizeof(fp16_t));
        vector<bfloat16> oHostBf16(qoSize / sizeof(bfloat16));
        if (dataType == "half") {
            ACL_CHECK(aclrtMemcpy(oHostHalf.data(), qoSize, oDevice, qoSize, ACL_MEMCPY_DEVICE_TO_HOST));
        } else if (dataType == "bf16") {
            ACL_CHECK(aclrtMemcpy(oHostBf16.data(), qoSize, oDevice, qoSize, ACL_MEMCPY_DEVICE_TO_HOST));
        }

        // Compute the golden result
        vector<float> goldenHost(qoSize / sizeof(fp16_t));
        const size_t goldenSize = qoSize * 2;
        if (!ReadFile(dataPath + "/golden.bin", goldenHost.data(), goldenSize)) {
            aclDeviceReleaseEarly();
            aclReleaseEarly();
            return false;
        }

        // Compare the result
        {   // dump the raw output so the harness can compare rows of interest
            FILE* fp = fopen((dataPath + "/o_dump.bin").c_str(), "wb");
            if (fp) {
                if (dataType == "half") fwrite(oHostHalf.data(), qoSize, 1, fp);
                else fwrite(oHostBf16.data(), qoSize, 1, fp);
                fclose(fp);
            }
        }
        {   // dump the fp32 row sums so a split-KV harness can combine partials
            FILE* fpl = fopen((dataPath + "/partial_l.bin").c_str(), "wb");
            if (fpl) {
                std::vector<float> hl(partialLSize / sizeof(float));
                ACL_CHECK(aclrtMemcpy(hl.data(), partialLSize, partialLDevice, partialLSize, ACL_MEMCPY_DEVICE_TO_HOST));
                fwrite(hl.data(), partialLSize, 1, fpl);
                fclose(fpl);
            }
        }
        {   // dump the cumulative row max
            FILE* fpm = fopen((dataPath + "/partial_m.bin").c_str(), "wb");
            if (fpm) {
                std::vector<float> hm(partialMSize / sizeof(float));
                ACL_CHECK(aclrtMemcpy(hm.data(), partialMSize, partialMDevice, partialMSize, ACL_MEMCPY_DEVICE_TO_HOST));
                fwrite(hm.data(), partialMSize, 1, fpm);
                fclose(fpm);
            }
        }
        vector<uint64_t> errorIndices = (dataType == "half") ? golden::CompareData(oHostHalf, goldenHost, kvSeqlen) :
                                                               golden::CompareData(oHostBf16, goldenHost, kvSeqlen);
        if (errorIndices.empty()) {
            cout << "Compare success." << endl;
        } else {
            cerr << "Compare failed. Error count: " << errorIndices.size() << endl;
        }
        passed = errorIndices.empty();
    }

    aclDeviceReleaseEarly();
    aclReleaseEarly();
    return passed;
}

/// Entry point to mla example.

int main(int argc, const char** argv)
{
    Options options;
    if (options.Parse(argc, argv) != 0) {
        return -1;
    }
    return Run(options) ? 0 : 1;
}
