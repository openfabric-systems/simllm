#include "simllm/rnic/rnic_cc.h"
#include "simllm/rnic/rnic_cc_extensions.h"

#include <algorithm>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace simllm::rnic {
namespace {

// A decay catch-up longer than this is treated as a complete decay. With any
// gain the candidate grid carries, alpha after this many intervals is already
// below one part per million, so the cap is a bound on work and not on
// behaviour.
constexpr std::uint64_t kMaxAlphaCatchUp = 65536;

struct CcReactionExtensionState {
    RnicCcStagedConfig staged;
    std::uint64_t target_rate_bps{0};
    std::uint64_t recovery_stage{0};
    std::uint64_t completed_rounds{0};
    std::uint64_t roce_slow_restart{0};
    std::uint64_t roce_slow_restart_trans{0};
    std::uint64_t round_tx_wire_bytes{0};
    Picoseconds round_start_ps{0};
    Picoseconds last_cut_ps{0};
    bool has_last_cut{false};
    bool armed_target_capture{true};
    bool in_slow_restart{true};
};

std::mutex& ccExtMutex() {
    static std::mutex mutex;
    return mutex;
}

std::map<const RnicCcReactionPoint*, CcReactionExtensionState>& ccExtMap() {
    static std::map<const RnicCcReactionPoint*, CcReactionExtensionState> map;
    return map;
}

std::uint64_t midpointRoundUp(std::uint64_t current, std::uint64_t target) noexcept {
    if (current <= target) {
        const std::uint64_t diff = target - current;
        return current + diff / 2 + (diff % 2);
    }
    return target + (current - target) / 2;
}

void applyOneStagedRound(
    CcReactionExtensionState& ext,
    const RnicCcReactionConfig& config,
    std::uint64_t& rate_bps,
    RnicCcReactionCounters& counters,
    Picoseconds round_completed_ps) {
    ++counters.rate_increases;
    ext.round_start_ps = round_completed_ps;
    ext.round_tx_wire_bytes = 0;
    if (!ext.has_last_cut) {
        return;
    }
    ++ext.completed_rounds;
    ext.armed_target_capture = true;

    const std::uint64_t fast_rounds = ext.staged.fast_recovery_rounds;
    const std::uint64_t add_rounds = ext.staged.additive_rounds;
    if (ext.completed_rounds <= fast_rounds) {
        ext.recovery_stage = ext.completed_rounds;
        rate_bps = midpointRoundUp(rate_bps, ext.target_rate_bps);
    } else if (ext.staged.hyper_step_bps == 0
               || ext.completed_rounds <= fast_rounds + add_rounds) {
        ext.recovery_stage = 6;
        const std::uint64_t room = config.ceiling_bps > ext.target_rate_bps
            ? config.ceiling_bps - ext.target_rate_bps
            : 0;
        ext.target_rate_bps += std::min(room, config.increase_step_bps);
        rate_bps = midpointRoundUp(rate_bps, ext.target_rate_bps);
    } else {
        ext.recovery_stage = 7;
        const std::uint64_t hyper_idx =
            ext.completed_rounds - (fast_rounds + add_rounds);
        const std::uint64_t room = config.ceiling_bps > ext.target_rate_bps
            ? config.ceiling_bps - ext.target_rate_bps
            : 0;
        const std::uint64_t step =
            hyper_idx > room / ext.staged.hyper_step_bps
            ? room
            : hyper_idx * ext.staged.hyper_step_bps;
        ext.target_rate_bps += std::min(room, step);
        rate_bps = midpointRoundUp(rate_bps, ext.target_rate_bps);
    }

    if (rate_bps >= config.ceiling_bps) {
        rate_bps = config.ceiling_bps;
        ext.target_rate_bps = config.ceiling_bps;
        ext.in_slow_restart = true;
    }
}

}  // namespace

void setRnicCcReactionStagedConfig(
    RnicCcReactionPoint& reaction,
    const RnicCcStagedConfig& staged_config) {
    if (staged_config.enabled && staged_config.fast_recovery_rounds == 0) {
        throw std::invalid_argument(
            "staged DCQCN requires positive fast_recovery_rounds");
    }
    std::lock_guard<std::mutex> lock(ccExtMutex());
    CcReactionExtensionState& ext = ccExtMap()[&reaction];
    ext.staged = staged_config;
    ext.target_rate_bps = reaction.rateBps();
    ext.recovery_stage = 0;
    ext.completed_rounds = 0;
    ext.round_tx_wire_bytes = 0;
    ext.round_start_ps = 0;
    ext.last_cut_ps = 0;
    ext.has_last_cut = false;
    ext.armed_target_capture = true;
    ext.in_slow_restart = (reaction.rateBps() == reaction.config().ceiling_bps);
}

RnicCcExtendedState rnicCcReactionExtendedState(
    const RnicCcReactionPoint& reaction) noexcept {
    RnicCcExtendedState out;
    out.alpha_updates = reaction.counters().alpha_updates;
    out.target_rate_bps = reaction.rateBps();
    std::lock_guard<std::mutex> lock(ccExtMutex());
    const auto& map = ccExtMap();
    const auto found = map.find(&reaction);
    if (found != map.end()) {
        if (found->second.staged.enabled) {
            out.target_rate_bps = found->second.target_rate_bps;
        }
        out.recovery_stage = found->second.recovery_stage;
        out.roce_slow_restart = found->second.roce_slow_restart;
        out.roce_slow_restart_trans = found->second.roce_slow_restart_trans;
    }
    return out;
}

void clearRnicCcReactionExtensions(
    const RnicCcReactionPoint& reaction) noexcept {
    std::lock_guard<std::mutex> lock(ccExtMutex());
    ccExtMap().erase(&reaction);
}

void validateRnicCcNotificationConfig(
    const RnicCcNotificationConfig& config) {
    if (!config.enabled) {
        throw std::invalid_argument(
            "RNIC congestion notification config is not enabled");
    }
}

void validateRnicCcReactionConfig(const RnicCcReactionConfig& config) {
    if (!config.enabled) {
        throw std::invalid_argument(
            "RNIC congestion reaction config is not enabled");
    }
    if (config.ceiling_bps == 0) {
        throw std::invalid_argument(
            "RNIC congestion reaction point needs a rate ceiling");
    }
    if (config.floor_bps == 0 || config.floor_bps > config.ceiling_bps) {
        throw std::invalid_argument(
            "RNIC congestion reaction floor must be positive and at or below "
            "the ceiling");
    }
    if (config.alpha_init_ppm > kRnicCcAlphaScale
        || config.alpha_gain_ppm == 0
        || config.alpha_gain_ppm > kRnicCcAlphaScale) {
        throw std::invalid_argument(
            "RNIC congestion reaction alpha must be a fraction and its gain a "
            "positive one");
    }
    if (config.alpha_update_ps == 0) {
        throw std::invalid_argument(
            "RNIC congestion reaction point needs an alpha update interval");
    }
    if (config.increase_interval_ps == 0 || config.increase_step_bps == 0) {
        throw std::invalid_argument(
            "RNIC congestion reaction point needs an additive increase");
    }
}

RnicCcNotificationPoint::RnicCcNotificationPoint(
    RnicCcNotificationConfig config)
    : config_(std::move(config)) {
    validateRnicCcNotificationConfig(config_);
}

bool RnicCcNotificationPoint::observe(
    std::uint32_t source,
    std::uint32_t qpn,
    std::uint64_t occupancy_bytes,
    Picoseconds now_ps) {
    if (occupancy_bytes < config_.threshold_bytes) {
        return false;
    }
    ++counters_.observed;
    const auto key = std::make_pair(source, qpn);
    const auto found = reopen_ps_.find(key);
    if (found != reopen_ps_.end() && now_ps < found->second) {
        ++counters_.suppressed;
        return false;
    }
    if (config_.cnp_min_interval_ps
        > std::numeric_limits<Picoseconds>::max() - now_ps) {
        throw std::overflow_error(
            "RNIC congestion notification timestamp overflow");
    }
    reopen_ps_[key] = now_ps + config_.cnp_min_interval_ps;
    ++counters_.sent;
    return true;
}

const RnicCcNotificationConfig&
RnicCcNotificationPoint::config() const noexcept {
    return config_;
}

const RnicCcNotificationCounters&
RnicCcNotificationPoint::counters() const noexcept {
    return counters_;
}

RnicCcReactionPoint::RnicCcReactionPoint(RnicCcReactionConfig config)
    : config_(std::move(config)) {
    validateRnicCcReactionConfig(config_);
    rate_bps_ = config_.ceiling_bps;
    alpha_ppm_ = config_.alpha_init_ppm;
    next_alpha_ps_ = config_.alpha_update_ps;
    next_increase_ps_ = config_.increase_interval_ps;
    counters_.min_rate_bps = rate_bps_;
}

void RnicCcReactionPoint::decayAlpha() {
    ++counters_.alpha_updates;
    const std::uint64_t step =
        alpha_ppm_ * config_.alpha_gain_ppm / kRnicCcAlphaScale;
    if (step == 0) {
        // Integer truncation would park alpha on a small nonzero floor and a
        // queue pair would keep cutting forever at a rate no measurement
        // supports. One part per million per interval is what carries it the
        // rest of the way down.
        alpha_ppm_ = alpha_ppm_ == 0 ? 0 : alpha_ppm_ - 1;
        return;
    }
    alpha_ppm_ -= step;
}

void RnicCcReactionPoint::progress(Picoseconds now_ps) {
    if (now_ps < last_now_ps_) {
        throw std::logic_error("RNIC congestion reaction point time regressed");
    }
    last_now_ps_ = now_ps;

    if (next_alpha_ps_ <= now_ps) {
        const std::uint64_t elapsed = now_ps - next_alpha_ps_;
        const std::uint64_t ticks = elapsed / config_.alpha_update_ps + 1;
        // The interval that is closing now is the one the notification flag
        // belongs to; every later interval is silent by definition.
        std::uint64_t decays = ticks;
        if (notified_in_interval_) {
            notified_in_interval_ = false;
            --decays;
            ++counters_.alpha_updates;
        }
        if (decays > kMaxAlphaCatchUp) {
            counters_.alpha_updates += decays - kMaxAlphaCatchUp;
            alpha_ppm_ = 0;
            decays = kMaxAlphaCatchUp;
        }
        for (std::uint64_t step = 0; step < decays; ++step) {
            decayAlpha();
        }
        next_alpha_ps_ += ticks * config_.alpha_update_ps;
    }

    {
        std::lock_guard<std::mutex> lock(ccExtMutex());
        auto& map = ccExtMap();
        const auto found = map.find(this);
        if (found != map.end() && found->second.staged.enabled) {
            CcReactionExtensionState& ext = found->second;
            const Picoseconds interval = config_.increase_interval_ps;
            if (ext.staged.byte_reset_bytes == 0) {
                while (now_ps >= ext.round_start_ps
                       && now_ps - ext.round_start_ps >= interval) {
                    applyOneStagedRound(
                        ext,
                        config_,
                        rate_bps_,
                        counters_,
                        ext.round_start_ps + interval);
                }
            } else if (now_ps >= ext.round_start_ps
                       && now_ps - ext.round_start_ps >= interval
                       && ext.round_tx_wire_bytes >= ext.staged.byte_reset_bytes) {
                applyOneStagedRound(ext, config_, rate_bps_, counters_, now_ps);
            }
            next_increase_ps_ = ext.round_start_ps + interval;
            return;
        }
    }

    if (next_increase_ps_ <= now_ps) {
        const std::uint64_t elapsed = now_ps - next_increase_ps_;
        const std::uint64_t ticks = elapsed / config_.increase_interval_ps + 1;
        counters_.rate_increases += ticks;
        const std::uint64_t headroom = config_.ceiling_bps - rate_bps_;
        const std::uint64_t gain =
            ticks > headroom / config_.increase_step_bps
            ? headroom
            : ticks * config_.increase_step_bps;
        rate_bps_ += std::min(gain, headroom);
        next_increase_ps_ += ticks * config_.increase_interval_ps;
    }
}

void noteRnicCcReactionTxBytes(
    RnicCcReactionPoint& reaction,
    std::uint64_t wire_bytes,
    Picoseconds now_ps) {
    if (wire_bytes == 0) {
        return;
    }
    bool staged_active = false;
    {
        std::lock_guard<std::mutex> lock(ccExtMutex());
        const auto& map = ccExtMap();
        const auto found = map.find(&reaction);
        staged_active = (found != map.end() && found->second.staged.enabled);
    }
    if (!staged_active) {
        return;
    }
    reaction.progress(now_ps);
    {
        std::lock_guard<std::mutex> lock(ccExtMutex());
        auto& map = ccExtMap();
        const auto found = map.find(&reaction);
        if (found == map.end() || !found->second.staged.enabled) {
            return;
        }
        CcReactionExtensionState& ext = found->second;
        if (wire_bytes > std::numeric_limits<std::uint64_t>::max()
                - ext.round_tx_wire_bytes) {
            ext.round_tx_wire_bytes = std::numeric_limits<std::uint64_t>::max();
        } else {
            ext.round_tx_wire_bytes += wire_bytes;
        }
    }
    reaction.progress(now_ps);
}

void RnicCcReactionPoint::onNotification(Picoseconds now_ps) {
    progress(now_ps);
    ++counters_.cnps_handled;
    notified_in_interval_ = true;

    {
        std::lock_guard<std::mutex> lock(ccExtMutex());
        auto& map = ccExtMap();
        const auto found = map.find(this);
        if (found != map.end() && found->second.staged.enabled) {
            CcReactionExtensionState& ext = found->second;
            if (ext.has_last_cut && ext.staged.rate_reduce_ps > 0
                && now_ps >= ext.last_cut_ps
                && now_ps - ext.last_cut_ps < ext.staged.rate_reduce_ps) {
                return;
            }
            if (ext.in_slow_restart) {
                ++ext.roce_slow_restart;
                ++ext.roce_slow_restart_trans;
                alpha_ppm_ = std::max(alpha_ppm_, config_.alpha_init_ppm);
                ext.in_slow_restart = false;
            }
            if (ext.armed_target_capture) {
                ext.target_rate_bps = rate_bps_;
                ext.armed_target_capture = false;
            }
            alpha_ppm_ +=
                (kRnicCcAlphaScale - alpha_ppm_) * config_.alpha_gain_ppm
                / kRnicCcAlphaScale;
            const std::uint64_t cut =
                rate_bps_ * alpha_ppm_ / (2 * kRnicCcAlphaScale);
            const std::uint64_t prev_rate = rate_bps_;
            rate_bps_ = cut >= rate_bps_
                ? config_.floor_bps
                : std::max(rate_bps_ - cut, config_.floor_bps);
            if (rate_bps_ == config_.floor_bps) {
                ++ext.roce_slow_restart;
                if (prev_rate > config_.floor_bps) {
                    ++ext.roce_slow_restart_trans;
                }
            }
            ++counters_.rate_cuts;
            counters_.min_rate_bps = std::min(counters_.min_rate_bps, rate_bps_);
            ext.has_last_cut = true;
            ext.last_cut_ps = now_ps;
            ext.completed_rounds = 0;
            ext.recovery_stage = 0;
            ext.round_start_ps = now_ps;
            ext.round_tx_wire_bytes = 0;
            next_increase_ps_ = now_ps + config_.increase_interval_ps;
            return;
        }
    }

    // alpha <- (1 - g) alpha + g, in parts per million.
    alpha_ppm_ += (kRnicCcAlphaScale - alpha_ppm_) * config_.alpha_gain_ppm
        / kRnicCcAlphaScale;
    const std::uint64_t cut = rate_bps_ * alpha_ppm_ / (2 * kRnicCcAlphaScale);
    rate_bps_ = cut >= rate_bps_ ? config_.floor_bps
                                 : std::max(rate_bps_ - cut, config_.floor_bps);
    ++counters_.rate_cuts;
    counters_.min_rate_bps = std::min(counters_.min_rate_bps, rate_bps_);
}

void RnicCcReactionPoint::onRateUpdate(
    std::uint64_t rate_bps,
    Picoseconds now_ps) {
    if (rate_bps < config_.floor_bps || rate_bps > config_.ceiling_bps) {
        throw std::invalid_argument(
            "RNIC congestion reaction rate update lies outside [floor, ceiling]");
    }
    if (config_.increase_interval_ps
        > std::numeric_limits<Picoseconds>::max() - now_ps) {
        throw std::overflow_error(
            "RNIC congestion reaction rate-update timestamp overflow");
    }
    progress(now_ps);
    rate_bps_ = rate_bps;
    next_increase_ps_ = now_ps + config_.increase_interval_ps;
    counters_.min_rate_bps = std::min(counters_.min_rate_bps, rate_bps_);

    std::lock_guard<std::mutex> lock(ccExtMutex());
    auto& map = ccExtMap();
    const auto found = map.find(this);
    if (found != map.end() && found->second.staged.enabled) {
        CcReactionExtensionState& ext = found->second;
        ext.target_rate_bps = rate_bps;
        ext.recovery_stage = 0;
        ext.completed_rounds = 0;
        ext.round_start_ps = now_ps;
        ext.round_tx_wire_bytes = 0;
        ext.armed_target_capture = true;
        if (rate_bps == config_.ceiling_bps) {
            ext.in_slow_restart = true;
        }
    }
}

std::optional<Picoseconds> RnicCcReactionPoint::nextEventTime() const {
    {
        std::lock_guard<std::mutex> lock(ccExtMutex());
        const auto& map = ccExtMap();
        const auto found = map.find(this);
        if (found != map.end() && found->second.staged.enabled) {
            const CcReactionExtensionState& ext = found->second;
            const Picoseconds timer_due =
                ext.round_start_ps + config_.increase_interval_ps;
            const bool bytes_ready = (ext.staged.byte_reset_bytes == 0
                || ext.round_tx_wire_bytes >= ext.staged.byte_reset_bytes);
            if (timer_due > last_now_ps_ || bytes_ready) {
                return std::min(next_alpha_ps_, timer_due);
            }
            return next_alpha_ps_;
        }
    }
    return std::min(next_alpha_ps_, next_increase_ps_);
}

std::uint64_t RnicCcReactionPoint::rateBps() const noexcept {
    return rate_bps_;
}

std::uint64_t RnicCcReactionPoint::alphaPpm() const noexcept {
    return alpha_ppm_;
}

const RnicCcReactionConfig& RnicCcReactionPoint::config() const noexcept {
    return config_;
}

const RnicCcReactionCounters&
RnicCcReactionPoint::counters() const noexcept {
    return counters_;
}

void RnicCcReactionPoint::validateInvariants() const {
    if (rate_bps_ < config_.floor_bps || rate_bps_ > config_.ceiling_bps) {
        throw std::logic_error(
            "RNIC congestion reaction rate left its configured interval");
    }
    if (alpha_ppm_ > kRnicCcAlphaScale) {
        throw std::logic_error("RNIC congestion reaction alpha left its range");
    }
    if (counters_.cnps_ignored != 0) {
        throw std::logic_error(
            "RNIC congestion reaction point ignored a notification");
    }
}

}  // namespace simllm::rnic
