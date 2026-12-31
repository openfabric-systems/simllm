#ifndef SIMLLM_RNIC_RNIC_CC_EXTENSIONS_H
#define SIMLLM_RNIC_RNIC_CC_EXTENSIONS_H

#include <cstdint>

#include "simllm/rnic/rnic_cc.h"

namespace simllm::rnic {

struct RnicCcStagedConfig {
    bool enabled{false};
    Picoseconds rate_reduce_ps{0};
    std::uint64_t byte_reset_bytes{0};
    std::uint64_t hyper_step_bps{0};
    std::uint32_t fast_recovery_rounds{5};
    std::uint32_t additive_rounds{5};
};

struct RnicCcExtendedState {
    std::uint64_t target_rate_bps{0};
    std::uint64_t recovery_stage{0};
    std::uint64_t alpha_updates{0};
    std::uint64_t roce_slow_restart{0};
    std::uint64_t roce_slow_restart_trans{0};
};

void setRnicCcReactionStagedConfig(
    RnicCcReactionPoint& reaction,
    const RnicCcStagedConfig& staged_config);

void noteRnicCcReactionTxBytes(
    RnicCcReactionPoint& reaction,
    std::uint64_t wire_bytes,
    Picoseconds now_ps);

RnicCcExtendedState rnicCcReactionExtendedState(
    const RnicCcReactionPoint& reaction) noexcept;

void clearRnicCcReactionExtensions(
    const RnicCcReactionPoint& reaction) noexcept;

}  // namespace simllm::rnic

#endif  // SIMLLM_RNIC_RNIC_CC_EXTENSIONS_H
