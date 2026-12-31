#ifndef SIMLLM_RNIC_RNIC_TX_EXTENSIONS_H
#define SIMLLM_RNIC_RNIC_TX_EXTENSIONS_H

#include <cstdint>

#include "simllm/rnic/rnic_tx_pipeline.h"

namespace simllm::rnic {

void setRnicTxPipelineExactWireHeaders(
    RnicTxPipeline& pipeline,
    bool enabled);

bool rnicTxPipelineExactWireHeaders(
    const RnicTxPipeline& pipeline) noexcept;

void registerRnicTxPipelineWqeMetadata(
    RnicTxPipeline& pipeline,
    WqeId wqe_id,
    std::uint8_t roce_opcode,
    std::uint32_t sge_count);

void setRnicTxPipelineInflightLimits(
    RnicTxPipeline& pipeline,
    std::uint64_t max_inflight_wqes,
    std::uint64_t max_inflight_bytes,
    std::uint64_t max_inflight_packets);

}  // namespace simllm::rnic

#endif  // SIMLLM_RNIC_RNIC_TX_EXTENSIONS_H
