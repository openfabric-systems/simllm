#ifndef SIMLLM_RNIC_RNIC_TX_EXTENSIONS_H
#define SIMLLM_RNIC_RNIC_TX_EXTENSIONS_H

#include <cstdint>

#include "simllm/rnic/rnic_cc_extensions.h"
#include "simllm/rnic/rnic_tx_pipeline.h"

namespace simllm::rnic {

inline constexpr std::uint32_t kDefaultLossBurstQuietPackets = 512u;
inline constexpr std::uint32_t kDefaultLossBurstMaxSpanPackets = 2560u;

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

void setRnicTxPipelineLossBurstMode(
    RnicTxPipeline& pipeline,
    bool enabled,
    std::uint32_t quiet_packets = kDefaultLossBurstQuietPackets,
    std::uint32_t max_span_packets = kDefaultLossBurstMaxSpanPackets);

bool rnicTxPipelineLossBurstMode(
    const RnicTxPipeline& pipeline) noexcept;

void setRnicTxPipelineStagedDcqcn(
    RnicTxPipeline& pipeline,
    const RnicCcStagedConfig& staged_config);

RnicCcExtendedState rnicTxPipelineCcExtendedState(
    const RnicTxPipeline& pipeline) noexcept;

}  // namespace simllm::rnic

#endif  // SIMLLM_RNIC_RNIC_TX_EXTENSIONS_H
