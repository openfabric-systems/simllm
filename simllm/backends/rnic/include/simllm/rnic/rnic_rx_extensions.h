#ifndef SIMLLM_RNIC_RNIC_RX_EXTENSIONS_H
#define SIMLLM_RNIC_RNIC_RX_EXTENSIONS_H

#include <cstdint>

#include "simllm/rnic/rnic_rx_pipeline.h"

namespace simllm::rnic {

inline constexpr std::uint8_t kRnicRxRefineWriteOnlyCounter = 1u;
inline constexpr std::uint8_t kRnicRxRefineAckMsn = 2u;
inline constexpr std::uint8_t kRnicRxRefineAckCoalescing = 4u;
inline constexpr std::uint8_t kRnicRxRefineRqRnr = 8u;
inline constexpr std::uint8_t kRnicRxRefineAll = 15u;

inline constexpr std::uint32_t kDefaultAckCoalesceMaxPackets = 4u;
inline constexpr Picoseconds kDefaultAckHoldPs = 2000000ULL;

struct RnicRxRefinementConfig {
    std::uint8_t flags{0};
    std::uint32_t ack_coalesce_max_packets{kDefaultAckCoalesceMaxPackets};
    Picoseconds ack_hold_ps{kDefaultAckHoldPs};
};

struct RnicRxExtendedVerdict {
    RnicRxResult base;
    bool rnr_rejected{false};
    std::uint32_t reply_msn{0};
    Picoseconds reply_departed_at_ps{0};
};

void setRnicRxPipelineRefinements(
    RnicRxPipeline& pipeline,
    const RnicRxRefinementConfig& config);

RnicRxRefinementConfig rnicRxPipelineRefinements(
    const RnicRxPipeline& pipeline) noexcept;

void postRnicRxPipelineRecvCredits(
    RnicRxPipeline& pipeline,
    std::uint32_t qpn,
    std::uint64_t count);

std::uint64_t rnicRxPipelineRecvCreditsAvailable(
    const RnicRxPipeline& pipeline,
    std::uint32_t qpn) noexcept;

RnicRxExtendedVerdict onRnicRxPipelinePacketExtended(
    RnicRxPipeline& pipeline,
    const RnicRxPacket& packet,
    std::uint8_t roce_opcode,
    std::uint32_t packet_index,
    Picoseconds now_ps);

bool popRnicRxPipelineDeferredReply(
    RnicRxPipeline& pipeline,
    RnicRxExtendedVerdict* out_reply);

void clearRnicRxPipelineExtensions(
    const RnicRxPipeline& pipeline) noexcept;

}  // namespace simllm::rnic

#endif  // SIMLLM_RNIC_RNIC_RX_EXTENSIONS_H
