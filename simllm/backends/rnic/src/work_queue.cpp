#include "simllm/rnic/work_queue.h"

#include <algorithm>
#include <deque>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

#include "simllm/rnic/pcie_fabric.h"

namespace simllm::rnic {
namespace {

Picoseconds checkedAdd(Picoseconds lhs, Picoseconds rhs) {
    if (rhs > std::numeric_limits<Picoseconds>::max() - lhs) {
        throw std::overflow_error("RNIC timestamp overflow");
    }
    return lhs + rhs;
}

void validateServiceTime(Picoseconds value, const char* field_name) {
    constexpr Picoseconds max_service_time =
        static_cast<Picoseconds>(std::numeric_limits<std::int64_t>::max());
    if (value > max_service_time) {
        throw std::invalid_argument(
            std::string("RNIC ") + field_name
            + " must be between 0 and INT64_MAX ps");
    }
}

std::uint32_t ringByteOffset(
    std::uint32_t base_offset,
    std::uint64_t sequence,
    std::size_t depth,
    std::uint64_t entry_bytes) {
    if (sequence == 0 || depth == 0) {
        throw std::logic_error("invalid RNIC ring-offset input");
    }
    const std::uint64_t slot = (sequence - 1) % depth;
    const std::uint64_t offset = (
        base_offset
        + (slot % 4096) * (entry_bytes % 4096))
        % 4096;
    return static_cast<std::uint32_t>(offset);
}

std::uint64_t ringAllocationOffset(
    std::uint64_t sequence,
    std::size_t depth,
    std::uint64_t entry_bytes) {
    if (sequence == 0 || depth == 0 || entry_bytes == 0) {
        throw std::logic_error("invalid RNIC ring-allocation offset input");
    }
    const std::uint64_t slot = (sequence - 1) % depth;
    if (slot > std::numeric_limits<std::uint64_t>::max() / entry_bytes) {
        throw std::overflow_error("RNIC ring-allocation offset overflow");
    }
    return slot * entry_bytes;
}

bool validDropLocation(DropLocation location) {
    switch (location) {
    case DropLocation::None:
    case DropLocation::TxPort:
    case DropLocation::Fabric:
    case DropLocation::RxPort:
        return true;
    default:
        return false;
    }
}

bool validDropReason(DropReason reason) {
    switch (reason) {
    case DropReason::None:
    case DropReason::Injected:
    case DropReason::QueueOverflow:
    case DropReason::LinkDown:
    case DropReason::PolicyRejected:
        return true;
    default:
        return false;
    }
}

bool validNetworkPacketKind(NetworkPacketKind kind) {
    switch (kind) {
    case NetworkPacketKind::Data:
    case NetworkPacketKind::Retransmission:
    case NetworkPacketKind::Ack:
    case NetworkPacketKind::Nak:
    case NetworkPacketKind::Cnp:
    case NetworkPacketKind::Pfc:
    case NetworkPacketKind::OtherControl:
        return true;
    default:
        return false;
    }
}

bool validDropEvidence(DropEvidenceProvenance evidence) {
    switch (evidence) {
    case DropEvidenceProvenance::None:
    case DropEvidenceProvenance::Controlled:
    case DropEvidenceProvenance::Asserted:
    case DropEvidenceProvenance::Observed:
    case DropEvidenceProvenance::Inferred:
        return true;
    default:
        return false;
    }
}

bool sameAgent(
    const RnicSubmissionAgent& lhs,
    const RnicSubmissionAgent& rhs) noexcept {
    return lhs.version == rhs.version && lhs.kind == rhs.kind
        && lhs.id == rhs.id;
}

bool sameOptionalAgent(
    const std::optional<RnicSubmissionAgent>& lhs,
    const std::optional<RnicSubmissionAgent>& rhs) noexcept {
    return lhs.has_value() == rhs.has_value()
        && (!lhs.has_value() || sameAgent(*lhs, *rhs));
}

}  // namespace

class WorkQueue::Impl {
public:
    struct InflightExtent {
        WqeId wqe_id{0};
        std::uint32_t abi_version{kNetworkPortAbiVersionV1};
        std::uint32_t extent_index{0};
    };

    struct PacketAttemptState {
        NetworkToken extent_token{0};
        NetworkEvent started;
        bool tx_finished{false};
        bool rx_arrived{false};
    };

    struct PlannedBusCrossing {
        Picoseconds crossing_at_ps{0};
        std::string source_endpoint_id;
        std::string signal_name;
        RnicBusPayload payload;
    };

    Impl(
        WorkQueueConfig config,
        NetworkPort& network_port,
        PcieFabric* pcie_fabric,
        std::optional<WorkQueuePcieBinding> pcie_binding,
        bool qpc_lookup_enabled,
        VirtualHostMemory* host_memory,
        std::optional<WorkQueueHostMemoryBinding> host_memory_binding,
        HostMemoryDeviceOwnerId host_memory_device_owner_id,
        PcieEndpointId fabric_endpoint_id,
        std::optional<RnicSubmissionProfile> submission_profile,
        RnicSubsystemBus* subsystem_bus,
        std::optional<RnicDeviceBusEndpoints> bus_endpoints)
        : config_(std::move(config)),
          network_port_(network_port),
          network_capabilities_(network_port.capabilities()),
          pcie_fabric_(pcie_fabric),
          pcie_binding_(std::move(pcie_binding)),
          qpc_lookup_enabled_(qpc_lookup_enabled),
          host_memory_(host_memory),
          host_memory_binding_(std::move(host_memory_binding)),
          host_memory_device_owner_id_(host_memory_device_owner_id),
          fabric_endpoint_id_(fabric_endpoint_id),
          submission_profile_(std::move(submission_profile)),
          subsystem_bus_(subsystem_bus),
          bus_endpoints_(std::move(bus_endpoints)) {
        if (config_.version != kWorkQueueConfigVersion) {
            throw std::invalid_argument("unsupported RNIC work-queue config version");
        }
        if (config_.sq_depth == 0 || config_.cq_depth == 0) {
            throw std::invalid_argument("RNIC SQ and CQ depths must be positive");
        }
        if (config_.qpn == 0) {
            throw std::invalid_argument("RNIC QPN must be nonzero");
        }
        if (config_.policy_context_token == 0) {
            throw std::invalid_argument(
                "RNIC policy-context token must be nonzero");
        }
        if (network_capabilities_.abi_version != kNetworkPortAbiVersionV1
            && network_capabilities_.abi_version
                != kNetworkPortAbiVersionV2) {
            throw std::invalid_argument(
                "RNIC network port advertises an unsupported ABI");
        }
        if (network_capabilities_.abi_version == kNetworkPortAbiVersionV1
            && (network_capabilities_.packet_attempt_events
                || network_capabilities_.ecn_cnp_events
                || network_capabilities_.policy_update_events
                || network_capabilities_.pfc_events
                || network_capabilities_.dynamic_link_events)) {
            throw std::invalid_argument(
                "RNIC NetworkPort ABI v1 cannot advertise v2 capabilities");
        }
        validateServiceTime(
            config_.doorbell_service_ps, "doorbell_service_ps");
        validateServiceTime(
            config_.wqe_fetch_service_ps, "wqe_fetch_service_ps");
        validateServiceTime(
            config_.qpc_lookup_service_ps, "qpc_lookup_service_ps");
        validateServiceTime(
            config_.scheduler_service_ps, "scheduler_service_ps");
        validateServiceTime(
            config_.cqe_write_service_ps, "cqe_write_service_ps");
        if (!qpc_lookup_enabled_ && config_.qpc_lookup_service_ps != 0) {
            throw std::invalid_argument(
                "RNIC disabled QPC cannot charge scalar lookup service");
        }
        if (pcie_fabric_ != nullptr) {
            if (!submission_profile_.has_value()) {
                submission_profile_ = resolveRnicSubmissionProfile(
                    RnicSubmissionConfig{}, config_.qpn);
            }
            if (submission_profile_->version
                    != kRnicSubmissionProfileVersion
                || submission_profile_->producer.version
                    != kRnicSubmissionAgentVersion
                || submission_profile_->producer.id == 0
                || submission_profile_->cq_consumer.version
                    != kRnicSubmissionAgentVersion
                || submission_profile_->cq_consumer.id == 0
                || submission_profile_->rnic_requester_id == 0) {
                throw std::invalid_argument(
                    "RNIC PCIe WQ requires a valid submission profile");
            }
            if (!pcie_binding_.has_value()
                || pcie_binding_->version
                    != kWorkQueuePcieBindingVersion) {
                throw std::invalid_argument(
                    "unsupported RNIC WQ PCIe binding version");
            }
            if (config_.doorbell_service_ps != 0
                || config_.wqe_fetch_service_ps != 0
                || config_.cqe_write_service_ps != 0) {
                throw std::invalid_argument(
                    "RNIC PCIe mode cannot also charge doorbell, WQE-fetch "
                    "or CQE-write scalar service");
            }
            if (config_.sq_id == 0 || config_.cq_id == 0
                || config_.sq_id
                    > (std::numeric_limits<std::uint64_t>::max() >> 1)
                || config_.cq_id
                    > (std::numeric_limits<std::uint64_t>::max() >> 1)) {
                throw std::invalid_argument(
                    "RNIC PCIe mode requires nonzero 63-bit SQ and CQ IDs");
            }
            if (pcie_binding_->pcie_submission_ordering_domain == 0) {
                pcie_binding_->pcie_submission_ordering_domain =
                    (config_.sq_id << 1) | 1;
            }
            if (pcie_binding_->pcie_completion_ordering_domain == 0) {
                pcie_binding_->pcie_completion_ordering_domain =
                    config_.cq_id << 1;
            }
            if (pcie_binding_->pcie_doorbell_record_bytes == 0
                || pcie_binding_->pcie_uar_doorbell_bytes == 0
                || pcie_binding_->pcie_wqe_bytes == 0
                || pcie_binding_->pcie_cqe_bytes == 0) {
                throw std::invalid_argument(
                    "RNIC PCIe WQ transfer sizes must be positive");
            }
            if (pcie_binding_->pcie_uar_first_byte_offset >= 4096
                || pcie_binding_->pcie_doorbell_record_first_byte_offset
                    >= 4096
                || pcie_binding_->pcie_sq_first_byte_offset >= 4096
                || pcie_binding_->pcie_cq_first_byte_offset >= 4096) {
                throw std::invalid_argument(
                    "RNIC PCIe WQ byte offsets must be below 4096");
            }
            const PcieFabricConfig pcie_config = pcie_fabric_->config();
            const auto find_enabled_path = [&pcie_config](
                                               std::uint32_t path_id) {
                const auto path = std::find_if(
                    pcie_config.paths.begin(),
                    pcie_config.paths.end(),
                    [path_id](const PciePathConfig& path) {
                        return path.path_id == path_id && path.enabled;
                    });
                return path == pcie_config.paths.end() ? nullptr : &*path;
            };
            const PciePathConfig* uar_path = find_enabled_path(
                pcie_binding_->pcie_uar_path_id);
            const PciePathConfig* db_path = find_enabled_path(
                pcie_binding_->pcie_doorbell_record_path_id);
            const PciePathConfig* sq_path = find_enabled_path(
                pcie_binding_->pcie_sq_memory_path_id);
            const PciePathConfig* cq_path = find_enabled_path(
                pcie_binding_->pcie_cq_memory_path_id);
            if (uar_path == nullptr || db_path == nullptr
                || sq_path == nullptr || cq_path == nullptr) {
                throw std::invalid_argument(
                    "RNIC PCIe WQ references an unknown or disabled path");
            }
            const PcieEndpointKind queue_endpoint =
                submission_profile_->queue_endpoint;
            if (uar_path->endpoint != PcieEndpointKind::MmioBar
                || db_path->endpoint != queue_endpoint
                || sq_path->endpoint != queue_endpoint
                || cq_path->endpoint != queue_endpoint) {
                throw std::invalid_argument(
                    "RNIC PCIe WQ path endpoint kind is incompatible");
            }
        } else if (submission_profile_.has_value()) {
            throw std::invalid_argument(
                "RNIC submission profile requires PCIe DMA");
        }
        if (host_memory_ != nullptr) {
            if (pcie_fabric_ == nullptr || !pcie_binding_.has_value()
                || !host_memory_binding_.has_value()
                || host_memory_device_owner_id_ == 0
                || host_memory_binding_->version
                    != kWorkQueueHostMemoryBindingVersion) {
                throw std::invalid_argument(
                    "RNIC host-memory WQ requires PCIe and a valid binding");
            }
            if (!qpc_lookup_enabled_ || config_.qpc_lookup_service_ps != 0) {
                throw std::invalid_argument(
                    "RNIC host-memory QPC requires enabled non-scalar lookup");
            }
            const auto& binding = *host_memory_binding_;
            if (binding.qpc_icm_allocation_id == 0
                || binding.sq_ring_allocation_id == 0
                || binding.rq_ring_allocation_id == 0
                || binding.cq_ring_allocation_id == 0
                || binding.doorbell_record_allocation_id == 0
                || binding.qpc_context_bytes == 0) {
                throw std::invalid_argument(
                    "RNIC host-memory WQ allocation identities must be positive");
            }
        } else if (host_memory_binding_.has_value()
                   || host_memory_device_owner_id_ != 0) {
            throw std::invalid_argument(
                "RNIC host-memory binding requires an attached registry");
        }
        if (fabric_endpoint_id_ != 0 && pcie_fabric_ == nullptr) {
            throw std::invalid_argument(
                "RNIC fabric endpoint identity requires PCIe DMA");
        }
    }

    PostResult postSend(const WorkRequest& request, Picoseconds now_ps) {
        validateRequestMemory(request);
        observeTime(now_ps);
        if (fatal_) {
            return PostResult{PostStatus::Fatal, 0, 0};
        }
        if (occupied_sq_entries_ == config_.sq_depth) {
            ++counters_.sq_full_rejections;
            evidence_.push_back(EvidenceEvent{
                EvidenceTier::Controlled,
                EvidenceKind::SqFull,
                0,
                request.wr_id,
                now_ps,
                DropLocation::None,
                DropReason::QueueOverflow,
            });
            return PostResult{PostStatus::SqFull, 0, 0};
        }

        const WqeId wqe_id = next_wqe_id_++;
        const std::uint64_t sq_sequence = next_sq_sequence_++;
        WqeRecord record;
        record.wqe_id = wqe_id;
        record.sq_sequence = sq_sequence;
        record.request = request;
        record.timeline.posted_at_ps = now_ps;
        records_.push_back(record);
        unpublished_.push_back(wqe_id);

        ++occupied_sq_entries_;
        ++counters_.posted_wqes;
        counters_.sq_high_watermark =
            std::max(counters_.sq_high_watermark, occupied_sq_entries_);
        return PostResult{PostStatus::Accepted, wqe_id, sq_sequence};
    }

    PostBatchResult postSendBatch(
        const std::vector<WorkRequest>& requests,
        Picoseconds now_ps) {
        PostBatchResult batch;
        batch.accepted.reserve(requests.size());
        for (std::size_t index = 0; index < requests.size(); ++index) {
            PostResult result = postSend(requests[index], now_ps);
            if (result.status != PostStatus::Accepted) {
                batch.status = result.status;
                batch.bad_wr_index = index;
                break;
            }
            batch.accepted.push_back(result);
        }
        return batch;
    }

    DoorbellBatch ringDoorbell(
        Picoseconds now_ps,
        const std::optional<RnicProducerTaskLink>& producer_task) {
        validateTime(now_ps);
        requireBusSealed("ringDoorbell");
        if (unpublished_.empty()) {
            if (producer_task.has_value()) {
                throw std::invalid_argument(
                    "RNIC producer task link requires an unpublished WQE");
            }
            last_observed_time_ps_ = now_ps;
            if (hasLiveBus()) {
                subsystem_bus_->flushThrough(now_ps);
            }
            return DoorbellBatch{0, 0, now_ps, now_ps};
        }
        if (fatal_) {
            throw std::logic_error("cannot ring RNIC doorbell after fatal error");
        }
        if (producer_task.has_value()) {
            if (!submission_profile_.has_value()) {
                throw std::invalid_argument(
                    "RNIC producer task link requires a submission profile");
            }
            validateRnicProducerTaskLink(
                *submission_profile_, *producer_task, now_ps);
            const auto duplicate = std::find_if(
                submission_records_.begin(),
                submission_records_.end(),
                [&producer_task](const RnicSubmissionRecord& record) {
                    return record.producer_task.has_value()
                        && record.producer_task->task_id
                            == producer_task->task_id;
                });
            if (duplicate != submission_records_.end()) {
                throw std::invalid_argument(
                    "RNIC producer task identity was already linked");
            }
        }

        if (next_batch_id_ == std::numeric_limits<std::uint64_t>::max()) {
            throw std::overflow_error("RNIC doorbell batch ID overflow");
        }
        const std::uint64_t batch_id = next_batch_id_;
        const std::size_t count = unpublished_.size();

        std::optional<PcieFabric::Plan> pcie_plan;
        std::vector<HostMemoryAccessRecord> planned_memory_accesses;
        std::vector<PlannedBusCrossing> planned_bus_crossings;
        Picoseconds observed_at = 0;
        if (pcie_fabric_ != nullptr) {
            pcie_plan.emplace(pcie_fabric_->beginPlan());
            PcieTransactionResult db_result;
            if (host_memory_ != nullptr) {
                HostMemoryAccessRequest db_record;
                db_record.allocation_id =
                    host_memory_binding_->doorbell_record_allocation_id;
                db_record.client_id = submission_profile_->producer.id;
                db_record.requester_endpoint_id = fabric_endpoint_id_;
                db_record.client_token = batch_id;
                db_record.service_class = PcieServiceClass::DoorbellRecord;
                db_record.operation = PcieOperation::HostStore;
                db_record.request_direction = PcieDirection::HostToDevice;
                db_record.ordering = PcieOrdering::VisibilityDependency;
                db_record.ordering_domain =
                    pcie_binding_->pcie_submission_ordering_domain;
                db_record.useful_bytes =
                    pcie_binding_->pcie_doorbell_record_bytes;
                db_record.transfer_bytes =
                    pcie_binding_->pcie_doorbell_record_bytes;
                db_record.submitted_at_ps = now_ps;
                HostMemoryAccessResult result = host_memory_->scheduleAccess(
                    *pcie_fabric_, *pcie_plan, db_record);
                db_result = result.access_transaction;
                planned_memory_accesses.push_back(std::move(result.record));
            } else {
                PcieTransactionRequest db_record;
                db_record.client_id = submission_profile_->producer.id;
                db_record.client_token = batch_id;
                db_record.service_class = PcieServiceClass::DoorbellRecord;
                db_record.operation = PcieOperation::HostStore;
                db_record.request_direction = PcieDirection::HostToDevice;
                db_record.ordering = PcieOrdering::VisibilityDependency;
                db_record.path_id =
                    pcie_binding_->pcie_doorbell_record_path_id;
                db_record.ordering_domain =
                    pcie_binding_->pcie_submission_ordering_domain;
                db_record.useful_bytes =
                    pcie_binding_->pcie_doorbell_record_bytes;
                db_record.transfer_bytes =
                    pcie_binding_->pcie_doorbell_record_bytes;
                db_record.first_byte_offset =
                    pcie_binding_->pcie_doorbell_record_first_byte_offset;
                db_record.submitted_at_ps = now_ps;
                db_result = pcie_fabric_->schedule(*pcie_plan, db_record);
            }

            PcieTransactionRequest uar;
            uar.client_id = submission_profile_->producer.id;
            uar.client_token = batch_id;
            uar.service_class = PcieServiceClass::UarDoorbell;
            uar.operation = PcieOperation::PostedWrite;
            uar.request_direction = PcieDirection::HostToDevice;
            uar.ordering = PcieOrdering::VisibilityDependency;
            uar.path_id = pcie_binding_->pcie_uar_path_id;
            uar.ordering_domain =
                pcie_binding_->pcie_submission_ordering_domain;
            uar.useful_bytes = pcie_binding_->pcie_uar_doorbell_bytes;
            uar.transfer_bytes = pcie_binding_->pcie_uar_doorbell_bytes;
            uar.first_byte_offset =
                pcie_binding_->pcie_uar_first_byte_offset;
            uar.submitted_at_ps = db_result.completed_at_ps;
            observed_at = pcie_fabric_->schedule(
                *pcie_plan, uar).completed_at_ps;
            if (hasLiveBus()) {
                const std::uint64_t db_bytes = checkedAdd(
                    pcie_binding_->pcie_doorbell_record_bytes,
                    pcie_binding_->pcie_uar_doorbell_bytes);
                planned_bus_crossings.push_back(PlannedBusCrossing{
                    observed_at,
                    bus_endpoints_->pcie_dma,
                    "doorbell_arrived",
                    RnicBusPayload{
                        config_.qpn, 0, batch_id, 0, db_bytes, "doorbell"}});
            }
        } else {
            const Picoseconds doorbell_base = std::max(
                now_ps, doorbell_cursor_ps_);
            observed_at = checkedAdd(
                doorbell_base, config_.doorbell_service_ps);
        }

        struct PlannedDoorbellWqe {
            WqeId wqe_id{0};
            Picoseconds fetch_begin{0};
            Picoseconds fetch_end{0};
            std::optional<Picoseconds> qpc_ready;
            Picoseconds admitted{0};
        };
        std::vector<PlannedDoorbellWqe> plan;
        plan.reserve(count);
        std::deque<WqeId> planned_ready = ready_;
        Picoseconds planned_fetch_cursor = wqe_fetch_cursor_ps_;
        Picoseconds planned_scheduler_cursor = scheduler_cursor_ps_;
        for (const WqeId wqe_id : unpublished_) {
            const WqeRecord& record = wqe(wqe_id);
            if (record.state != WqeState::Posted) {
                throw std::logic_error(
                    "unpublished RNIC WQE is not in Posted state");
            }
            Picoseconds fetch_begin = 0;
            Picoseconds fetch_end = 0;
            if (pcie_fabric_ != nullptr) {
                PcieTransactionResult fetch;
                if (host_memory_ != nullptr) {
                    HostMemoryAccessRequest wqe_read;
                    wqe_read.allocation_id =
                        host_memory_binding_->sq_ring_allocation_id;
                    wqe_read.client_id =
                        submission_profile_->rnic_requester_id;
                    wqe_read.requester_endpoint_id = fabric_endpoint_id_;
                    wqe_read.client_token = wqe_id;
                    wqe_read.service_class = PcieServiceClass::WqeRead;
                    wqe_read.operation = PcieOperation::NonPostedRead;
                    wqe_read.request_direction = PcieDirection::DeviceToHost;
                    wqe_read.ordering = PcieOrdering::Independent;
                    wqe_read.ordering_domain =
                        pcie_binding_->pcie_submission_ordering_domain;
                    wqe_read.allocation_offset_bytes = ringAllocationOffset(
                        record.sq_sequence,
                        config_.sq_depth,
                        pcie_binding_->pcie_wqe_bytes);
                    wqe_read.useful_bytes = pcie_binding_->pcie_wqe_bytes;
                    wqe_read.transfer_bytes = pcie_binding_->pcie_wqe_bytes;
                    wqe_read.submitted_at_ps = observed_at;
                    HostMemoryAccessResult result =
                        host_memory_->scheduleAccess(
                            *pcie_fabric_, *pcie_plan, wqe_read);
                    fetch = result.access_transaction;
                    planned_memory_accesses.push_back(
                        std::move(result.record));
                } else {
                    PcieTransactionRequest wqe_read;
                    wqe_read.client_id =
                        submission_profile_->rnic_requester_id;
                    wqe_read.client_token = wqe_id;
                    wqe_read.service_class = PcieServiceClass::WqeRead;
                    wqe_read.operation = PcieOperation::NonPostedRead;
                    wqe_read.request_direction = PcieDirection::DeviceToHost;
                    wqe_read.ordering = PcieOrdering::Independent;
                    wqe_read.path_id =
                        pcie_binding_->pcie_sq_memory_path_id;
                    wqe_read.ordering_domain =
                        pcie_binding_->pcie_submission_ordering_domain;
                    wqe_read.useful_bytes = pcie_binding_->pcie_wqe_bytes;
                    wqe_read.transfer_bytes = pcie_binding_->pcie_wqe_bytes;
                    wqe_read.first_byte_offset = ringByteOffset(
                        pcie_binding_->pcie_sq_first_byte_offset,
                        record.sq_sequence,
                        config_.sq_depth,
                        pcie_binding_->pcie_wqe_bytes);
                    wqe_read.submitted_at_ps = observed_at;
                    fetch = pcie_fabric_->schedule(*pcie_plan, wqe_read);
                }
                fetch_begin = fetch.first_issue_at_ps;
                fetch_end = fetch.completed_at_ps;
                planned_fetch_cursor = std::max(
                    planned_fetch_cursor, fetch_end);
                if (hasLiveBus()) {
                    planned_bus_crossings.push_back(PlannedBusCrossing{
                        fetch_begin,
                        bus_endpoints_->queue_core,
                        "wqe_fetch_requested",
                        RnicBusPayload{
                            config_.qpn,
                            wqe_id,
                            batch_id,
                            0,
                            pcie_binding_->pcie_wqe_bytes,
                            "wqe_read"}});
                    planned_bus_crossings.push_back(PlannedBusCrossing{
                        fetch_end,
                        bus_endpoints_->pcie_dma,
                        "wqe_fetch_completed",
                        RnicBusPayload{
                            config_.qpn,
                            wqe_id,
                            batch_id,
                            0,
                            pcie_binding_->pcie_wqe_bytes,
                            "wqe_read"}});
                }
            } else {
                fetch_begin = std::max(
                    observed_at, planned_fetch_cursor);
                fetch_end = checkedAdd(
                    fetch_begin, config_.wqe_fetch_service_ps);
                planned_fetch_cursor = fetch_end;
            }
            std::optional<Picoseconds> qpc_ready;
            Picoseconds data_ready = fetch_end;
            if (qpc_lookup_enabled_) {
                if (hasLiveBus()) {
                    planned_bus_crossings.push_back(PlannedBusCrossing{
                        fetch_end,
                        bus_endpoints_->queue_core,
                        "qpc_lookup_requested",
                        RnicBusPayload{
                            config_.qpn,
                            wqe_id,
                            batch_id,
                            0,
                            16ULL,
                            "qpc_lookup"}});
                }
                if (host_memory_ != nullptr) {
                    HostMemoryAccessRequest qpc_read;
                    qpc_read.allocation_id =
                        host_memory_binding_->qpc_icm_allocation_id;
                    qpc_read.client_id =
                        submission_profile_->rnic_requester_id;
                    qpc_read.requester_endpoint_id = fabric_endpoint_id_;
                    qpc_read.client_token = wqe_id;
                    qpc_read.service_class = PcieServiceClass::QpcIcm;
                    qpc_read.operation = PcieOperation::NonPostedRead;
                    qpc_read.request_direction = PcieDirection::DeviceToHost;
                    qpc_read.ordering = PcieOrdering::Independent;
                    qpc_read.ordering_domain =
                        pcie_binding_->pcie_submission_ordering_domain;
                    qpc_read.useful_bytes =
                        host_memory_binding_->qpc_context_bytes;
                    qpc_read.transfer_bytes =
                        host_memory_binding_->qpc_context_bytes;
                    qpc_read.submitted_at_ps = fetch_end;
                    HostMemoryAccessResult result =
                        host_memory_->scheduleAccess(
                            *pcie_fabric_, *pcie_plan, qpc_read);
                    qpc_ready = result.access_transaction.completed_at_ps;
                    planned_memory_accesses.push_back(
                        std::move(result.record));
                    if (hasLiveBus()) {
                        planned_bus_crossings.push_back(PlannedBusCrossing{
                            fetch_end,
                            bus_endpoints_->qpc_management,
                            "qpc_icm_dma_requested",
                            RnicBusPayload{
                                config_.qpn,
                                wqe_id,
                                batch_id,
                                0,
                                host_memory_binding_->qpc_context_bytes,
                                "qpc_icm"}});
                        planned_bus_crossings.push_back(PlannedBusCrossing{
                            *qpc_ready,
                            bus_endpoints_->pcie_dma,
                            "qpc_icm_dma_completed",
                            RnicBusPayload{
                                config_.qpn,
                                wqe_id,
                                batch_id,
                                0,
                                host_memory_binding_->qpc_context_bytes,
                                "qpc_icm"}});
                    }
                } else {
                    qpc_ready = checkedAdd(
                        fetch_end, config_.qpc_lookup_service_ps);
                }
                if (hasLiveBus()) {
                    const std::uint64_t qpc_ctx_bytes = host_memory_ != nullptr
                        ? host_memory_binding_->qpc_context_bytes
                        : 256ULL;
                    planned_bus_crossings.push_back(PlannedBusCrossing{
                        *qpc_ready,
                        bus_endpoints_->qpc_management,
                        "qpc_context_ready",
                        RnicBusPayload{
                            config_.qpn,
                            wqe_id,
                            batch_id,
                            0,
                            qpc_ctx_bytes,
                            "qpc_context"}});
                }
                data_ready = *qpc_ready;
            }
            if (host_memory_ != nullptr && record.request.payload_bytes != 0) {
                const WorkRequestDataMemory& data =
                    *record.request.data_memory;
                HostMemoryAccessRequest payload_read;
                payload_read.allocation_id = data.allocation_id;
                payload_read.mkey = data.mkey;
                payload_read.client_id =
                    submission_profile_->rnic_requester_id;
                payload_read.requester_endpoint_id = fabric_endpoint_id_;
                payload_read.client_token = wqe_id;
                payload_read.service_class = PcieServiceClass::PayloadRead;
                payload_read.operation = PcieOperation::NonPostedRead;
                payload_read.request_direction = PcieDirection::DeviceToHost;
                payload_read.ordering = PcieOrdering::Independent;
                payload_read.ordering_domain =
                    pcie_binding_->pcie_submission_ordering_domain;
                payload_read.allocation_offset_bytes =
                    data.allocation_offset_bytes;
                payload_read.useful_bytes = record.request.payload_bytes;
                payload_read.transfer_bytes = record.request.payload_bytes;
                const Picoseconds translate_begin_ps = data_ready;
                payload_read.submitted_at_ps = translate_begin_ps;
                HostMemoryAccessResult result = host_memory_->scheduleAccess(
                    *pcie_fabric_, *pcie_plan, payload_read);
                const Picoseconds mtt_done_ps =
                    result.translation_transactions.empty()
                    ? translate_begin_ps
                    : result.translation_transactions.back().completed_at_ps;
                data_ready = result.access_transaction.completed_at_ps;
                planned_memory_accesses.push_back(std::move(result.record));
                if (hasLiveBus()) {
                    const std::uint64_t mtt_bytes = checkedAdd(
                        host_memory_->config().mpt_entry_bytes,
                        host_memory_->config().mtt_entry_bytes);
                    planned_bus_crossings.push_back(PlannedBusCrossing{
                        translate_begin_ps,
                        bus_endpoints_->queue_core,
                        "mkey_translate_requested",
                        RnicBusPayload{
                            config_.qpn,
                            wqe_id,
                            batch_id,
                            0,
                            16ULL,
                            "mkey_translate"}});
                    planned_bus_crossings.push_back(PlannedBusCrossing{
                        translate_begin_ps,
                        bus_endpoints_->qpc_management,
                        "mtt_dma_read_requested",
                        RnicBusPayload{
                            config_.qpn,
                            wqe_id,
                            batch_id,
                            0,
                            mtt_bytes,
                            "mtt_mpt"}});
                    planned_bus_crossings.push_back(PlannedBusCrossing{
                        mtt_done_ps,
                        bus_endpoints_->pcie_dma,
                        "mtt_dma_read_completed",
                        RnicBusPayload{
                            config_.qpn,
                            wqe_id,
                            batch_id,
                            0,
                            mtt_bytes,
                            "mtt_mpt"}});
                    planned_bus_crossings.push_back(PlannedBusCrossing{
                        mtt_done_ps,
                        bus_endpoints_->qpc_management,
                        "mkey_translate_ready",
                        RnicBusPayload{
                            config_.qpn,
                            wqe_id,
                            batch_id,
                            0,
                            16ULL,
                            "mkey_translate"}});
                    planned_bus_crossings.push_back(PlannedBusCrossing{
                        mtt_done_ps,
                        bus_endpoints_->queue_core,
                        "payload_dma_requested",
                        RnicBusPayload{
                            config_.qpn,
                            wqe_id,
                            batch_id,
                            0,
                            record.request.payload_bytes,
                            "payload_read"}});
                    planned_bus_crossings.push_back(PlannedBusCrossing{
                        data_ready,
                        bus_endpoints_->pcie_dma,
                        "payload_dma_completed",
                        RnicBusPayload{
                            config_.qpn,
                            wqe_id,
                            batch_id,
                            0,
                            record.request.payload_bytes,
                            "payload_read"}});
                }
            }
            const Picoseconds scheduler_begin =
                std::max(
                    data_ready,
                    planned_scheduler_cursor);
            const Picoseconds admitted =
                checkedAdd(scheduler_begin, config_.scheduler_service_ps);
            planned_scheduler_cursor = admitted;
            plan.push_back(PlannedDoorbellWqe{
                wqe_id, fetch_begin, fetch_end, qpc_ready, admitted});
            planned_ready.push_back(wqe_id);
        }

        std::vector<RnicSubmissionRecord> planned_submission_records;
        if (submission_profile_.has_value()) {
            if (submission_records_.size()
                > std::numeric_limits<std::size_t>::max() - count) {
                throw std::overflow_error(
                    "RNIC submission-record capacity overflow");
            }
            submission_records_.reserve(submission_records_.size() + count);
            planned_submission_records.reserve(count);
            std::uint64_t sequence = submission_records_.size() + 1U;
            for (const PlannedDoorbellWqe& item : plan) {
                const WqeRecord& record = wqe(item.wqe_id);
                planned_submission_records.push_back(RnicSubmissionRecord{
                    kRnicSubmissionRecordVersion,
                    sequence++,
                    record.wqe_id,
                    config_.sq_id,
                    config_.qpn,
                    batch_id,
                    submission_profile_->producer,
                    submission_profile_->descriptor_writer,
                    submission_profile_->descriptor_queue_allocation_id,
                    submission_profile_->descriptor_queue_endpoint,
                    submission_profile_->queue_endpoint,
                    submission_profile_->queue_endpoint,
                    submission_profile_->uar_mapping_owner,
                    producer_task,
                    record.timeline.posted_at_ps,
                    now_ps,
                    observed_at,
                });
            }
        }

        if (pcie_plan.has_value()) {
            memory_accesses_.reserve(
                memory_accesses_.size() + planned_memory_accesses.size());
            pcie_fabric_->commit(std::move(*pcie_plan));
            for (HostMemoryAccessRecord& access : planned_memory_accesses) {
                memory_accesses_.push_back(std::move(access));
            }
        }
        for (const PlannedDoorbellWqe& item : plan) {
            WqeRecord& record = mutableWqe(item.wqe_id);
            record.doorbell_batch_id = batch_id;
            record.timeline.doorbelled_at_ps = now_ps;
            record.timeline.doorbell_seen_at_ps = observed_at;
            record.timeline.wqe_fetch_begin_at_ps = item.fetch_begin;
            record.timeline.wqe_fetch_end_at_ps = item.fetch_end;
            record.timeline.qpc_ready_at_ps = item.qpc_ready;
            record.timeline.admitted_at_ps = item.admitted;
            record.state = WqeState::Doorbelled;
        }
        for (RnicSubmissionRecord& record : planned_submission_records) {
            submission_records_.push_back(std::move(record));
        }
        if (hasLiveBus()) {
            subsystem_bus_->flushThrough(now_ps);
            for (const PlannedBusCrossing& crossing : planned_bus_crossings) {
                subsystem_bus_->scheduleSignal(
                    crossing.crossing_at_ps,
                    crossing.source_endpoint_id,
                    crossing.signal_name,
                    crossing.payload);
            }
            subsystem_bus_->flushThrough(now_ps);
        }
        ready_.swap(planned_ready);
        unpublished_.clear();
        ++next_batch_id_;
        last_observed_time_ps_ = now_ps;
        doorbell_cursor_ps_ = observed_at;
        wqe_fetch_cursor_ps_ = planned_fetch_cursor;
        scheduler_cursor_ps_ = planned_scheduler_cursor;
        ++counters_.doorbells;
        counters_.doorbelled_wqes += count;
        return DoorbellBatch{batch_id, count, now_ps, observed_at};
    }

    std::size_t progress(Picoseconds now_ps) {
        requireBusSealed("progress");
        observeTime(now_ps);
        if (hasLiveBus()) {
            subsystem_bus_->flushThrough(now_ps);
        }
        if (fatal_) {
            return 0;
        }
        std::size_t changes = publishDueCqes(now_ps);
        if (fatal_) {
            return changes;
        }

        if (network_blocked_) {
            if (!network_retry_at_ps_.has_value()
                || now_ps < *network_retry_at_ps_) {
                return changes;
            }
            network_blocked_ = false;
            network_retry_at_ps_.reset();
        }

        while (!ready_.empty()) {
            WqeRecord& record = mutableWqe(ready_.front());
            if (!record.timeline.admitted_at_ps.has_value()) {
                throw std::logic_error("doorbelled WQE has no admission time");
            }
            if (*record.timeline.admitted_at_ps > now_ps) {
                break;
            }

            NetworkTxDescriptor descriptor;
            descriptor.abi_version = network_capabilities_.abi_version;
            descriptor.wqe_id = record.wqe_id;
            descriptor.wr_id = record.request.wr_id;
            descriptor.flow_id = record.request.flow_id;
            descriptor.flow_tag = record.request.flow_tag;
            descriptor.policy_context_token = config_.policy_context_token;
            descriptor.source = config_.source;
            descriptor.destination = record.request.destination;
            descriptor.qpn = config_.qpn;
            descriptor.traffic_class = record.request.traffic_class;
            descriptor.payload_bytes = record.request.payload_bytes;
            descriptor.eligible_at_ps = *record.timeline.admitted_at_ps;

            ++counters_.network_submit_attempts;
            if (hasLiveBus()) {
                subsystem_bus_->emitSignal(
                    now_ps,
                    bus_endpoints_->queue_core,
                    "tx_extent_submitted",
                    RnicBusPayload{
                        config_.qpn,
                        record.wqe_id,
                        record.doorbell_batch_id,
                        0,
                        32ULL,
                        "tx_extent"});
            }
            const NetworkSubmitResult result =
                network_port_.trySubmit(descriptor, now_ps);
            switch (result.status) {
            case NetworkSubmitStatus::Busy:
                if (!result.has_retry_time || result.retry_at_ps <= now_ps) {
                    throw std::logic_error(
                        "busy RNIC network port must provide a future retry time");
                }
                if (result.token != 0
                    || result.rejection_location != DropLocation::None
                    || result.rejection_reason != DropReason::None) {
                    throw std::logic_error(
                        "busy RNIC network result carries contradictory fields");
                }
                ++counters_.network_busy;
                network_blocked_ = true;
                network_retry_at_ps_ = result.retry_at_ps;
                break;
            case NetworkSubmitStatus::Accepted:
                if (result.has_retry_time
                    || result.rejection_location != DropLocation::None
                    || result.rejection_reason != DropReason::None) {
                    throw std::logic_error(
                        "accepted RNIC network result carries contradictory fields");
                }
                if (result.token == 0 || inflight_.count(result.token) != 0
                    || seen_network_tokens_.count(result.token) != 0) {
                    throw std::logic_error(
                        "RNIC network port returned an invalid or duplicate token");
                }
                ready_.pop_front();
                record.network_token = result.token;
                record.timeline.network_accepted_at_ps = now_ps;
                record.state = WqeState::InFlight;
                inflight_.emplace(
                    result.token,
                    InflightExtent{
                        record.wqe_id,
                        descriptor.abi_version,
                        descriptor.extent_index});
                seen_network_tokens_.insert(result.token);
                ++counters_.network_accepted;
                ++changes;
                continue;
            case NetworkSubmitStatus::Rejected: {
                if (result.token != 0 || result.has_retry_time
                    || !validDropLocation(result.rejection_location)
                    || !validDropReason(result.rejection_reason)
                    || result.rejection_location == DropLocation::None
                    || result.rejection_reason == DropReason::None) {
                    throw std::logic_error(
                        "rejected RNIC network result lacks controlled evidence");
                }
                NetworkEvent event;
                event.kind = NetworkEventKind::Dropped;
                event.wqe_id = record.wqe_id;
                event.event_time_ps = now_ps;
                event.drop_location = result.rejection_location;
                event.drop_reason = result.rejection_reason;
                const CandidateOutcome candidate{
                    record.wqe_id,
                    PendingOutcome{
                        event, CompletionStatus::NetworkRejected}};
                RetirementPlan retirement_plan =
                    planRetirements(&candidate);
                evidence_.reserve(evidence_.size() + 1);
                const auto inserted = pending_outcomes_.emplace(
                    candidate.wqe_id, candidate.outcome);
                if (!inserted.second) {
                    throw std::logic_error(
                        "duplicate RNIC WQE network outcome");
                }
                try {
                    commitRetirementPcie(retirement_plan);
                } catch (...) {
                    pending_outcomes_.erase(candidate.wqe_id);
                    throw;
                }

                ready_.pop_front();
                ++counters_.network_rejected;
                evidence_.push_back(EvidenceEvent{
                    EvidenceTier::Controlled,
                    EvidenceKind::NetworkRejected,
                    record.wqe_id,
                    record.request.wr_id,
                    now_ps,
                    result.rejection_location,
                    result.rejection_reason,
                });
                record.timeline.network_outcome_at_ps = now_ps;
                record.state = WqeState::AwaitingOrderedRetirement;
                if (hasLiveBus()) {
                    subsystem_bus_->emitSignal(
                        now_ps,
                        bus_endpoints_->cca,
                        "tx_extent_outcome",
                        RnicBusPayload{
                            config_.qpn,
                            record.wqe_id,
                            record.doorbell_batch_id,
                            0,
                            16ULL,
                            "tx_extent_rejected"});
                    scheduleBusCrossings(retirement_plan.bus_crossings);
                    subsystem_bus_->flushThrough(now_ps);
                }
                commitRetirements(std::move(retirement_plan));
                ++changes;
                continue;
            }
            default:
                throw std::logic_error("invalid RNIC network submit status");
            }
            // Busy retains the SQ head and ends this progress pass.
            break;
        }

        changes += publishDueCqes(now_ps);
        if (hasLiveBus()) {
            subsystem_bus_->flushThrough(now_ps);
        }
        return changes;
    }

    void onNetworkEvent(const NetworkEvent& event) {
        if (event.abi_version != network_capabilities_.abi_version) {
            throw std::invalid_argument("unsupported RNIC network event ABI");
        }
        if (!validDropLocation(event.drop_location)
            || !validDropReason(event.drop_reason)
            || !validDropEvidence(event.drop_evidence)) {
            throw std::invalid_argument(
                "RNIC network event carries an invalid evidence enum");
        }
        validateTime(event.event_time_ps);
        requireBusSealed("onNetworkEvent");
        switch (event.scope) {
        case NetworkEventScope::FlowExtent:
            onFlowExtentEvent(event);
            break;
        case NetworkEventScope::PacketAttempt:
            onPacketAttemptEvent(event);
            break;
        case NetworkEventScope::TransportControl:
            onTransportControlEvent(event);
            break;
        default:
            throw std::invalid_argument("invalid RNIC network event scope");
        }
        last_observed_time_ps_ = event.event_time_ps;
    }

    const InflightExtent& requireInflightExtent(
        NetworkToken token, WqeId wqe_id) const {
        const auto inflight = inflight_.find(token);
        if (inflight == inflight_.end()) {
            throw std::logic_error("unknown or duplicate RNIC network token");
        }
        if (wqe_id != inflight->second.wqe_id) {
            throw std::logic_error("RNIC network token/WQE mismatch");
        }
        return inflight->second;
    }

    void validateEventAfterAcceptance(
        const NetworkEvent& event, const InflightExtent& extent) const {
        if (event.abi_version != extent.abi_version
            || event.extent_index != extent.extent_index) {
            throw std::invalid_argument(
                "RNIC network event changed its negotiated extent identity");
        }
        const WqeRecord& record = wqe(extent.wqe_id);
        if (!record.timeline.network_accepted_at_ps.has_value()
            || event.event_time_ps
                < *record.timeline.network_accepted_at_ps) {
            throw std::logic_error("RNIC network event predates acceptance");
        }
    }

    void onFlowExtentEvent(const NetworkEvent& event) {
        if (event.parent_token != 0
            || (event.kind != NetworkEventKind::Delivered
                && event.kind != NetworkEventKind::Dropped)) {
            throw std::invalid_argument(
                "RNIC flow extent requires one terminal event");
        }
        if (event.kind == NetworkEventKind::Delivered) {
            if (event.drop_location != DropLocation::None
                || event.drop_reason != DropReason::None
                || event.drop_evidence != DropEvidenceProvenance::None
                || event.drop_resource_id != 0) {
                throw std::invalid_argument(
                    "delivered RNIC network event carries drop evidence");
            }
        } else if (event.drop_location == DropLocation::None
                   || event.drop_reason == DropReason::None
                   || (event.abi_version == kNetworkPortAbiVersionV2
                       && (event.drop_evidence
                               == DropEvidenceProvenance::None
                           || event.drop_resource_id == 0))) {
            throw std::invalid_argument(
                "dropped RNIC network event lacks typed evidence");
        }
        const InflightExtent extent = requireInflightExtent(
            event.token, event.wqe_id);
        validateEventAfterAcceptance(event, extent);
        for (const auto& token_and_attempt : packet_attempts_) {
            if (token_and_attempt.second.extent_token == event.token) {
                throw std::logic_error(
                    "RNIC extent terminated with a live packet attempt");
            }
        }

        WqeRecord& record = mutableWqe(event.wqe_id);
        CompletionStatus status = CompletionStatus::Success;
        if (event.kind == NetworkEventKind::Dropped) {
            status = CompletionStatus::TransportError;
        }
        const CandidateOutcome candidate{
            record.wqe_id, PendingOutcome{event, status}};
        RetirementPlan retirement_plan = planRetirements(&candidate);
        if (event.kind == NetworkEventKind::Dropped) {
            evidence_.reserve(evidence_.size() + 1);
        }
        const auto inserted = pending_outcomes_.emplace(
            candidate.wqe_id, candidate.outcome);
        if (!inserted.second) {
            throw std::logic_error("duplicate RNIC WQE network outcome");
        }
        try {
            commitRetirementPcie(retirement_plan);
        } catch (...) {
            pending_outcomes_.erase(candidate.wqe_id);
            throw;
        }
        inflight_.erase(event.token);
        for (auto attempt = completed_packet_attempts_.begin();
             attempt != completed_packet_attempts_.end();) {
            if (attempt->second.extent_token == event.token) {
                attempt = completed_packet_attempts_.erase(attempt);
            } else {
                ++attempt;
            }
        }
        record.timeline.network_outcome_at_ps = event.event_time_ps;
        record.state = WqeState::AwaitingOrderedRetirement;
        record.ecn_marked = record.ecn_marked || event.ecn_marked;
        if (event.kind == NetworkEventKind::Delivered) {
            ++counters_.network_delivered;
        } else {
            ++counters_.network_dropped;
            evidence_.push_back(EvidenceEvent{
                EvidenceTier::Controlled,
                EvidenceKind::NetworkDrop,
                record.wqe_id,
                record.request.wr_id,
                event.event_time_ps,
                event.drop_location,
                event.drop_reason,
            });
        }
        if (hasLiveBus()) {
            subsystem_bus_->emitSignal(
                event.event_time_ps,
                bus_endpoints_->cca,
                "tx_extent_outcome",
                RnicBusPayload{
                    config_.qpn,
                    record.wqe_id,
                    record.doorbell_batch_id,
                    event.token,
                    16ULL,
                    event.kind == NetworkEventKind::Delivered
                        ? "tx_extent_delivered"
                        : "tx_extent_dropped"});
            scheduleBusCrossings(retirement_plan.bus_crossings);
            subsystem_bus_->flushThrough(event.event_time_ps);
        }
        commitRetirements(std::move(retirement_plan));
    }

    static bool samePacketAttempt(
        const NetworkEvent& event, const NetworkEvent& started) {
        return event.token == started.token
            && event.parent_token == started.parent_token
            && event.wqe_id == started.wqe_id
            && event.extent_index == started.extent_index
            && event.packet_index == started.packet_index
            && event.transmission_attempt == started.transmission_attempt
            && event.payload_offset_bytes == started.payload_offset_bytes
            && event.payload_bytes == started.payload_bytes
            && event.wire_bytes == started.wire_bytes
            && event.packet_kind == started.packet_kind;
    }

    void validatePacketAttemptEnvelope(
        const NetworkEvent& event, const InflightExtent& extent) const {
        if (event.abi_version != kNetworkPortAbiVersionV2
            || !network_capabilities_.packet_attempt_events
            || event.token == 0 || event.parent_token == 0
            || event.token == event.parent_token
            || !validNetworkPacketKind(event.packet_kind)
            || event.wire_bytes == 0
            || event.payload_bytes > event.wire_bytes) {
            throw std::invalid_argument(
                "RNIC packet attempt has an invalid ABI-v2 envelope");
        }
        validateEventAfterAcceptance(event, extent);
        const WqeRecord& record = wqe(event.wqe_id);
        if (event.payload_offset_bytes > record.request.payload_bytes
            || event.payload_bytes
                > record.request.payload_bytes - event.payload_offset_bytes) {
            throw std::out_of_range(
                "RNIC packet attempt exceeds its WQE payload");
        }
    }

    void onPacketAttemptEvent(const NetworkEvent& event) {
        const InflightExtent& extent = requireInflightExtent(
            event.parent_token, event.wqe_id);
        validatePacketAttemptEnvelope(event, extent);
        const bool terminal = event.kind == NetworkEventKind::Delivered
                           || event.kind == NetworkEventKind::Dropped;
        if (!terminal
            && (event.drop_location != DropLocation::None
                || event.drop_reason != DropReason::None
                || event.drop_evidence != DropEvidenceProvenance::None
                || event.drop_resource_id != 0)) {
            throw std::invalid_argument(
                "intermediate RNIC packet event carries drop evidence");
        }

        if (event.kind == NetworkEventKind::PacketTxStarted) {
            if (seen_network_tokens_.count(event.token) != 0
                || packet_attempts_.count(event.token) != 0
                || completed_packet_attempts_.count(event.token) != 0) {
                throw std::logic_error(
                    "RNIC packet attempt token was reused in one session");
            }
            const auto seen = seen_network_tokens_.insert(event.token);
            try {
                const auto inserted = packet_attempts_.emplace(
                    event.token,
                    PacketAttemptState{event.parent_token, event, false, false});
                if (!inserted.second) {
                    throw std::logic_error(
                        "RNIC packet attempt token is already live");
                }
            } catch (...) {
                seen_network_tokens_.erase(seen.first);
                throw;
            }
            if (event.packet_kind == NetworkPacketKind::Data
                || event.packet_kind == NetworkPacketKind::Retransmission) {
                WqeTimeline& timeline = mutableWqe(event.wqe_id).timeline;
                if (!timeline.first_packet_at_ps.has_value()) {
                    timeline.first_packet_at_ps = event.event_time_ps;
                }
                timeline.last_packet_at_ps = event.event_time_ps;
            }
            if (hasLiveBus()) {
                subsystem_bus_->emitSignal(
                    event.event_time_ps,
                    bus_endpoints_->cca,
                    "tx_packet_issued",
                    RnicBusPayload{
                        config_.qpn,
                        event.wqe_id,
                        wqe(event.wqe_id).doorbell_batch_id,
                        event.token,
                        16ULL,
                        "tx_packet"});
            }
            return;
        }

        const auto attempt = packet_attempts_.find(event.token);
        if (attempt == packet_attempts_.end()) {
            throw std::logic_error(
                "unknown or duplicate RNIC packet attempt token");
        }
        if (!samePacketAttempt(event, attempt->second.started)
            || event.event_time_ps
                < attempt->second.started.event_time_ps) {
            throw std::logic_error(
                "RNIC packet attempt observation changed identity or time");
        }
        switch (event.kind) {
        case NetworkEventKind::PacketTxFinished:
            if (attempt->second.tx_finished) {
                throw std::logic_error(
                    "RNIC packet attempt finished TX more than once");
            }
            attempt->second.tx_finished = true;
            return;
        case NetworkEventKind::PacketRxArrived:
            if (!attempt->second.tx_finished || attempt->second.rx_arrived) {
                throw std::logic_error(
                    "RNIC packet RX arrival violated attempt order");
            }
            attempt->second.rx_arrived = true;
            return;
        case NetworkEventKind::Delivered:
            if (!attempt->second.rx_arrived
                || event.drop_location != DropLocation::None
                || event.drop_reason != DropReason::None
                || event.drop_evidence != DropEvidenceProvenance::None
                || event.drop_resource_id != 0) {
                throw std::invalid_argument(
                    "RNIC packet delivery has an invalid lifecycle");
            }
            if (!completed_packet_attempts_.emplace(
                    event.token, attempt->second).second) {
                throw std::logic_error(
                    "RNIC packet delivery repeated a completed token");
            }
            packet_attempts_.erase(attempt);
            return;
        case NetworkEventKind::Dropped:
            if (event.drop_location == DropLocation::None
                || event.drop_reason == DropReason::None
                || event.drop_evidence == DropEvidenceProvenance::None
                || event.drop_resource_id == 0) {
                throw std::invalid_argument(
                    "RNIC packet drop lacks stable evidence");
            }
            if (!completed_packet_attempts_.emplace(
                    event.token, attempt->second).second) {
                throw std::logic_error(
                    "RNIC packet drop repeated a completed token");
            }
            packet_attempts_.erase(attempt);
            return;
        default:
            throw std::invalid_argument(
                "invalid RNIC packet-attempt event kind");
        }
    }

    void onTransportControlEvent(const NetworkEvent& event) {
        if (event.abi_version != kNetworkPortAbiVersionV2) {
            throw std::invalid_argument(
                "RNIC transport control requires NetworkPort ABI v2");
        }
        WqeRecord* record = nullptr;
        if (event.parent_token != 0) {
            const InflightExtent& extent = requireInflightExtent(
                event.parent_token, event.wqe_id);
            validateEventAfterAcceptance(event, extent);
            record = &mutableWqe(event.wqe_id);
        }
        switch (event.kind) {
        case NetworkEventKind::EcnMarked:
        case NetworkEventKind::CnpReceived:
            if (!network_capabilities_.ecn_cnp_events || record == nullptr
                || event.token == 0) {
                throw std::invalid_argument(
                    "RNIC ECN or CNP event lacks packet correlation");
            }
            {
                const auto attempt = packet_attempts_.find(event.token);
                const auto completed =
                    completed_packet_attempts_.find(event.token);
                const PacketAttemptState* state =
                    attempt != packet_attempts_.end()
                    ? &attempt->second
                    : completed != completed_packet_attempts_.end()
                    ? &completed->second
                    : nullptr;
                if (state == nullptr
                    || state->extent_token != event.parent_token
                    || state->started.wqe_id != event.wqe_id) {
                    throw std::invalid_argument(
                        "RNIC ECN or CNP token is not retained by its extent");
                }
            }
            if (event.kind == NetworkEventKind::EcnMarked) {
                record->ecn_marked = true;
            } else if (hasLiveBus()) {
                subsystem_bus_->emitSignal(
                    event.event_time_ps,
                    bus_endpoints_->cca,
                    "cc_control_applied",
                    RnicBusPayload{
                        config_.qpn,
                        event.wqe_id,
                        record->doorbell_batch_id,
                        event.token,
                        16ULL,
                        "cnp"});
            }
            return;
        case NetworkEventKind::EligibilityUpdated:
        case NetworkEventKind::RateUpdated:
            if (!network_capabilities_.policy_update_events
                || record == nullptr
                || event.policy_context_token != config_.policy_context_token
                || event.effective_at_ps < event.event_time_ps
                || (event.kind == NetworkEventKind::RateUpdated
                    && (!event.has_effective_rate
                        || event.effective_rate_bps == 0))) {
                throw std::invalid_argument(
                    "RNIC policy update has an invalid effective payload");
            }
            if (event.kind == NetworkEventKind::RateUpdated && hasLiveBus()) {
                subsystem_bus_->emitSignal(
                    event.event_time_ps,
                    bus_endpoints_->cca,
                    "cc_control_applied",
                    RnicBusPayload{
                        config_.qpn,
                        event.wqe_id,
                        record->doorbell_batch_id,
                        event.token,
                        16ULL,
                        "rate_update"});
            }
            return;
        case NetworkEventKind::PfcFrameSubmitted:
        case NetworkEventKind::PfcPaused:
        case NetworkEventKind::PfcResumed:
            if (!network_capabilities_.pfc_events
                || (event.link_id == 0
                    && event.source == event.destination)
                || (event.kind == NetworkEventKind::PfcPaused
                    && event.pause_quanta == 0
                    && !event.has_pause_duration)
                || (event.kind == NetworkEventKind::PfcResumed
                    && (event.pause_quanta != 0
                        || event.has_pause_duration))) {
                throw std::invalid_argument(
                    "RNIC PFC event has an invalid control payload");
            }
            if ((event.kind == NetworkEventKind::PfcPaused
                 || event.kind == NetworkEventKind::PfcResumed)
                && hasLiveBus()) {
                subsystem_bus_->emitSignal(
                    event.event_time_ps,
                    bus_endpoints_->cca,
                    "cc_control_applied",
                    RnicBusPayload{
                        config_.qpn,
                        event.wqe_id,
                        0,
                        event.token,
                        16ULL,
                        event.kind == NetworkEventKind::PfcPaused
                            ? "pfc_pause"
                            : "pfc_resume"});
            }
            return;
        case NetworkEventKind::LinkStateChanged:
            if (!network_capabilities_.dynamic_link_events
                || event.link_id == 0
                || (event.link_state != NetworkLinkState::Up
                    && event.link_state != NetworkLinkState::Down)
                || (event.has_effective_rate
                    && event.effective_rate_bps == 0)) {
                throw std::invalid_argument(
                    "RNIC link-state event has an invalid transition payload");
            }
            return;
        default:
            throw std::invalid_argument(
                "invalid RNIC transport-control event kind");
        }
    }

    std::vector<CompletionEntry> pollCompletionQueue(
        std::size_t max_entries,
        Picoseconds now_ps) {
        return pollCompletionQueueImpl(max_entries, now_ps, nullptr);
    }

    std::vector<CompletionEntry> pollCompletionQueue(
        std::size_t max_entries,
        Picoseconds now_ps,
        const std::vector<RnicCqConsumerTaskLink>& consumer_tasks) {
        return pollCompletionQueueImpl(max_entries, now_ps, &consumer_tasks);
    }

    std::vector<CompletionEntry> pollCompletionQueueImpl(
        std::size_t max_entries,
        Picoseconds now_ps,
        const std::vector<RnicCqConsumerTaskLink>* consumer_tasks) {
        requireBusSealed("pollCompletionQueue");
        validateTime(now_ps);
        if (consumer_tasks != nullptr) {
            if (!submission_profile_.has_value()) {
                throw std::invalid_argument(
                    "RNIC CQ consumer task link requires a submission profile");
            }
            std::vector<const CompletionEntry*> preview_entries;
            preview_entries.reserve(std::min(max_entries, config_.cq_depth));
            for (const CompletionEntry& entry : cq_) {
                if (preview_entries.size() == max_entries) {
                    break;
                }
                preview_entries.push_back(&entry);
            }
            if (!fatal_ && preview_entries.size() < max_entries) {
                std::size_t virtual_cq_size = cq_.size();
                for (const auto& [key, entry] : pending_cqes_) {
                    if (key.first >= now_ps
                        || virtual_cq_size >= config_.cq_depth
                        || preview_entries.size() == max_entries) {
                        break;
                    }
                    preview_entries.push_back(&entry);
                    ++virtual_cq_size;
                }
            }
            if (consumer_tasks->empty()
                || consumer_tasks->size() != preview_entries.size()) {
                throw std::invalid_argument(
                    "RNIC CQ consumer task-link count disagrees with polled CQEs");
            }
            std::set<std::pair<std::string, std::uint64_t>> batch_task_cqes;
            std::map<std::string, const RnicCqConsumerTaskLink*> batch_tasks;
            for (std::size_t idx = 0; idx < preview_entries.size(); ++idx) {
                const CompletionEntry& preview = *preview_entries[idx];
                const RnicCqConsumerTaskLink& link = (*consumer_tasks)[idx];
                validateRnicCqConsumerTaskLink(
                    *submission_profile_,
                    preview.cqe_sequence,
                    preview.wqe_id,
                    preview.visible_at_ps,
                    link,
                    now_ps);
                const auto duplicate = std::find_if(
                    cq_consumption_records_.begin(),
                    cq_consumption_records_.end(),
                    [&link](const RnicCqConsumptionRecord& existing) {
                        return existing.consumer_task.has_value()
                            && existing.consumer_task->task_id == link.task_id;
                    });
                if (duplicate != cq_consumption_records_.end()) {
                    throw std::invalid_argument(
                        "RNIC CQ consumer task identity was already linked");
                }
                if (!batch_task_cqes.emplace(link.task_id, link.cqe_sequence)
                         .second) {
                    throw std::invalid_argument(
                        "RNIC CQ consumer task link duplicates a CQE sequence");
                }
                const auto [item, inserted] =
                    batch_tasks.emplace(link.task_id, &link);
                if (!inserted) {
                    const RnicCqConsumerTaskLink& first = *item->second;
                    if (first.producer_shape != link.producer_shape
                        || !sameAgent(first.consumer, link.consumer)
                        || first.callback_instructions
                            != link.callback_instructions
                        || first.submitted_at_ps != link.submitted_at_ps
                        || first.eligible_at_ps != link.eligible_at_ps
                        || first.started_at_ps != link.started_at_ps
                        || first.finished_at_ps != link.finished_at_ps
                        || first.callback_completed_at_ps
                            != link.callback_completed_at_ps
                        || first.completed_at_ps != link.completed_at_ps) {
                        throw std::invalid_argument(
                            "RNIC CQ consumer task link disagrees within poll batch");
                    }
                }
            }
            if (cq_consumption_records_.size()
                > std::numeric_limits<std::size_t>::max()
                    - preview_entries.size()) {
                throw std::overflow_error(
                    "RNIC CQ-consumption record capacity overflow");
            }
            if (next_poll_batch_id_
                == std::numeric_limits<std::uint64_t>::max()) {
                throw std::overflow_error("RNIC poll batch ID overflow");
            }
        }
        observeTime(now_ps);
        if (hasLiveBus()) {
            subsystem_bus_->flushThrough(now_ps);
        }
        if (!fatal_) {
            publishCqesBefore(now_ps);
        }
        std::vector<CompletionEntry> result;
        const std::size_t consume_count = std::min(max_entries, cq_.size());
        if (consume_count > 0
            && next_poll_batch_id_
                == std::numeric_limits<std::uint64_t>::max()) {
            throw std::overflow_error("RNIC poll batch ID overflow");
        }
        result.reserve(consume_count);
        if (submission_profile_.has_value()) {
            if (cq_consumption_records_.size()
                > std::numeric_limits<std::size_t>::max() - consume_count) {
                throw std::overflow_error(
                    "RNIC CQ-consumption record capacity overflow");
            }
            cq_consumption_records_.reserve(
                cq_consumption_records_.size() + consume_count);
        }
        const std::uint64_t poll_batch_id =
            consume_count > 0 ? next_poll_batch_id_++ : 0;
        std::size_t index = 0;
        while (result.size() < max_entries && !cq_.empty()) {
            CompletionEntry entry = cq_.front();
            cq_.pop_front();
            entry.polled_at_ps = now_ps;
            WqeRecord& record = mutableWqe(entry.wqe_id);
            record.timeline.polled_at_ps = now_ps;
            record.state = WqeState::Completed;
            reclaimThrough(entry.sq_sequence, now_ps);
            ++counters_.cqes_polled;
            if (submission_profile_.has_value()) {
                std::optional<RnicCqConsumerTaskLink> task_link;
                if (consumer_tasks != nullptr) {
                    task_link = (*consumer_tasks)[index];
                }
                cq_consumption_records_.push_back(RnicCqConsumptionRecord{
                    kRnicCqConsumptionRecordVersion,
                    cq_consumption_records_.size() + 1U,
                    entry.cqe_sequence,
                    entry.wqe_id,
                    config_.cq_id,
                    config_.qpn,
                    poll_batch_id,
                    submission_profile_->cq_consumer,
                    submission_profile_->queue_endpoint,
                    entry.visible_at_ps,
                    now_ps,
                    std::move(task_link),
                });
            }
            result.push_back(entry);
            ++index;
        }
        return result;
    }

    std::optional<Picoseconds> nextEventTime() const {
        if (fatal_) {
            return std::nullopt;
        }
        std::optional<Picoseconds> next;
        if (!pending_cqes_.empty()) {
            next = std::max(
                pending_cqes_.begin()->first.first,
                last_observed_time_ps_);
        }
        if (!ready_.empty()) {
            const WqeRecord& record = wqe(ready_.front());
            if (!record.timeline.admitted_at_ps.has_value()) {
                throw std::logic_error("ready RNIC WQE has no admission time");
            }
            Picoseconds ready_at = std::max(
                *record.timeline.admitted_at_ps,
                last_observed_time_ps_);
            if (network_blocked_) {
                if (!network_retry_at_ps_.has_value()) {
                    return next;
                }
                ready_at = std::max(ready_at, *network_retry_at_ps_);
            }
            if (!next.has_value() || ready_at < *next) {
                next = ready_at;
            }
        }
        return next;
    }

    bool peekNextAdmission(
        Picoseconds* out_admitted_at_ps,
        std::uint64_t* out_payload_bytes) const {
        if (fatal_ || ready_.empty() || out_admitted_at_ps == nullptr
            || out_payload_bytes == nullptr) {
            return false;
        }
        const WqeRecord& record = wqe(ready_.front());
        if (!record.timeline.admitted_at_ps.has_value()) {
            throw std::logic_error("ready RNIC WQE has no admission time");
        }
        Picoseconds ready_at = std::max(
            *record.timeline.admitted_at_ps,
            last_observed_time_ps_);
        if (network_blocked_) {
            if (!network_retry_at_ps_.has_value()) {
                return false;
            }
            ready_at = std::max(ready_at, *network_retry_at_ps_);
        }
        *out_admitted_at_ps = ready_at;
        *out_payload_bytes = record.request.payload_bytes;
        return true;
    }

    bool hasPendingPhysicalWork() const noexcept {
        return fatal_ || !unpublished_.empty() || !ready_.empty()
            || !inflight_.empty() || !packet_attempts_.empty()
            || !pending_outcomes_.empty()
            || !pending_cqes_.empty() || !cq_.empty();
    }

    bool fatal() const noexcept { return fatal_; }
    std::size_t occupiedSqEntries() const noexcept {
        return occupied_sq_entries_;
    }
    std::size_t completionQueueDepth() const noexcept { return cq_.size(); }
    std::size_t unpublishedWqeCount() const noexcept {
        return unpublished_.size();
    }
    const WorkQueueConfig& config() const noexcept { return config_; }
    std::optional<WorkQueuePcieBinding> pcieBinding() const {
        return pcie_binding_;
    }
    const WorkQueueCounters& counters() const noexcept { return counters_; }
    const std::vector<WqeRecord>& records() const noexcept { return records_; }
    const std::vector<EvidenceEvent>& evidence() const noexcept {
        return evidence_;
    }
    const std::vector<HostMemoryAccessRecord>& memoryAccesses() const noexcept {
        return memory_accesses_;
    }
    const std::optional<RnicSubmissionProfile>& submissionProfile()
        const noexcept {
        return submission_profile_;
    }
    const std::vector<RnicSubmissionRecord>& submissionRecords()
        const noexcept {
        return submission_records_;
    }
    const std::vector<RnicCqConsumptionRecord>& cqConsumptionRecords()
        const noexcept {
        return cq_consumption_records_;
    }

    const WqeRecord& wqe(WqeId wqe_id) const {
        if (wqe_id == 0 || wqe_id > records_.size()) {
            throw std::out_of_range("unknown RNIC WQE ID");
        }
        const WqeRecord& record = records_[static_cast<std::size_t>(wqe_id - 1)];
        if (record.wqe_id != wqe_id) {
            throw std::logic_error("RNIC WQE index invariant failed");
        }
        return record;
    }

    void validateInvariants() const {
        if (occupied_sq_entries_ > config_.sq_depth) {
            throw std::logic_error("RNIC SQ occupancy exceeds depth");
        }
        if (cq_.size() > config_.cq_depth) {
            throw std::logic_error("RNIC CQ occupancy exceeds depth");
        }
        if (counters_.posted_wqes != records_.size()) {
            throw std::logic_error("RNIC posted counter disagrees with records");
        }
        if (host_memory_ == nullptr && !memory_accesses_.empty()) {
            throw std::logic_error(
                "RNIC compatibility WQ retained host-memory accesses");
        }
        for (const HostMemoryAccessRecord& access : memory_accesses_) {
            if (access.version != kHostMemoryAccessRecordVersion
                || access.allocation_id == 0
                || access.client_id == 0
                || access.access_transaction_id == 0
                || access.completed_at_ps < access.submitted_at_ps) {
                throw std::logic_error(
                    "RNIC host-memory access record is invalid");
            }
            if (access.translation_transaction_ids.size()
                > access.translation_stages.size()) {
                throw std::logic_error(
                    "RNIC host-memory translation projection is invalid");
            }
            if (access.object_kind == HostMemoryObjectKind::QpcIcm
                && (!access.translation_stages.empty()
                    || !access.translation_transaction_ids.empty())) {
                throw std::logic_error(
                    "RNIC QPC access consumed a translation event");
            }
        }

        if (submission_profile_.has_value()) {
            const RnicSubmissionProfile& profile = *submission_profile_;
            if (pcie_fabric_ == nullptr
                || profile.version != kRnicSubmissionProfileVersion
                || profile.producer.id == 0
                || profile.cq_consumer.id == 0
                || profile.rnic_requester_id == 0) {
                throw std::logic_error(
                    "RNIC submission profile is not live and valid");
            }
            if (submission_records_.size() != counters_.doorbelled_wqes) {
                throw std::logic_error(
                    "RNIC submission ledger disagrees with doorbelled WQEs");
            }
            std::map<std::string, std::uint64_t> producer_task_batches;
            for (std::size_t index = 0;
                 index < submission_records_.size(); ++index) {
                const RnicSubmissionRecord& submission =
                    submission_records_[index];
                const WqeRecord& record = wqe(submission.wqe_id);
                if (submission.version != kRnicSubmissionRecordVersion
                    || submission.sequence != index + 1U
                    || submission.sq_id != config_.sq_id
                    || submission.qpn != config_.qpn
                    || submission.doorbell_batch_id
                        != record.doorbell_batch_id
                    || !sameAgent(submission.producer, profile.producer)
                    || !sameOptionalAgent(
                        submission.descriptor_writer,
                        profile.descriptor_writer)
                    || submission.descriptor_queue_allocation_id
                        != profile.descriptor_queue_allocation_id
                    || submission.descriptor_queue_endpoint
                        != profile.descriptor_queue_endpoint
                    || submission.sq_endpoint != profile.queue_endpoint
                    || submission.doorbell_endpoint
                        != profile.queue_endpoint
                    || submission.uar_mapping_owner
                        != profile.uar_mapping_owner
                    || submission.posted_at_ps
                        != record.timeline.posted_at_ps
                    || !record.timeline.doorbelled_at_ps.has_value()
                    || submission.submitted_at_ps
                        != *record.timeline.doorbelled_at_ps
                    || !record.timeline.doorbell_seen_at_ps.has_value()
                    || submission.visible_to_rnic_at_ps
                        != *record.timeline.doorbell_seen_at_ps) {
                    throw std::logic_error(
                        "RNIC submission record is not a faithful projection");
                }
                if (submission.producer_task.has_value()) {
                    try {
                        validateRnicProducerTaskLink(
                            profile,
                            *submission.producer_task,
                            submission.submitted_at_ps);
                    } catch (const std::invalid_argument&) {
                        throw std::logic_error(
                            "RNIC submission record has an invalid producer task link");
                    }
                    const auto [item, inserted] = producer_task_batches.emplace(
                        submission.producer_task->task_id,
                        submission.doorbell_batch_id);
                    if (!inserted
                        && item->second != submission.doorbell_batch_id) {
                        throw std::logic_error(
                            "RNIC producer task link spans doorbell batches");
                    }
                }
            }
            if (cq_consumption_records_.size() != counters_.cqes_polled) {
                throw std::logic_error(
                    "RNIC CQ-consumption ledger disagrees with polled CQEs");
            }
            std::uint64_t previous_cqe_sequence = 0;
            std::uint64_t previous_poll_batch_id = 0;
            std::map<std::string, std::uint64_t> consumer_task_batches;
            std::set<std::pair<std::string, std::uint64_t>> consumer_task_cqes;
            for (std::size_t index = 0;
                 index < cq_consumption_records_.size(); ++index) {
                const RnicCqConsumptionRecord& consumption =
                    cq_consumption_records_[index];
                const WqeRecord& record = wqe(consumption.wqe_id);
                if (consumption.version
                        != kRnicCqConsumptionRecordVersion
                    || consumption.sequence != index + 1U
                    || consumption.cqe_sequence <= previous_cqe_sequence
                    || consumption.cq_id != config_.cq_id
                    || consumption.qpn != config_.qpn
                    || consumption.poll_batch_id == 0
                    || consumption.poll_batch_id < previous_poll_batch_id
                    || !sameAgent(
                        consumption.consumer, profile.cq_consumer)
                    || consumption.cq_endpoint != profile.queue_endpoint
                    || !record.timeline.cqe_visible_at_ps.has_value()
                    || consumption.visible_at_ps
                        != *record.timeline.cqe_visible_at_ps
                    || !record.timeline.polled_at_ps.has_value()
                    || consumption.consumed_at_ps
                        != *record.timeline.polled_at_ps) {
                    throw std::logic_error(
                        "RNIC CQ-consumption record is not a faithful projection");
                }
                if (consumption.consumer_task.has_value()) {
                    try {
                        validateRnicCqConsumerTaskLink(
                            profile,
                            consumption.cqe_sequence,
                            consumption.wqe_id,
                            consumption.visible_at_ps,
                            *consumption.consumer_task,
                            consumption.consumed_at_ps);
                    } catch (const std::invalid_argument&) {
                        throw std::logic_error(
                            "RNIC CQ-consumption record has an invalid consumer task link");
                    }
                    if (!consumer_task_cqes
                             .emplace(
                                 consumption.consumer_task->task_id,
                                 consumption.cqe_sequence)
                             .second) {
                        throw std::logic_error(
                            "RNIC CQ consumer task link duplicates a CQE sequence");
                    }
                    const auto [item, inserted] = consumer_task_batches.emplace(
                        consumption.consumer_task->task_id,
                        consumption.poll_batch_id);
                    if (!inserted
                        && item->second != consumption.poll_batch_id) {
                        throw std::logic_error(
                            "RNIC CQ consumer task link spans poll batches");
                    }
                }
                previous_cqe_sequence = consumption.cqe_sequence;
                previous_poll_batch_id = consumption.poll_batch_id;
            }
        } else if (!submission_records_.empty()
                   || !cq_consumption_records_.empty()) {
            throw std::logic_error(
                "RNIC WQ without a submission profile retained projections");
        }

        std::vector<std::size_t> owner_counts(records_.size(), 0);
        const auto mark_owned = [this, &owner_counts](
                                    WqeId wqe_id,
                                    WqeState expected_state) {
            const WqeRecord& record = wqe(wqe_id);
            if (record.state != expected_state) {
                throw std::logic_error(
                    "RNIC WQE state disagrees with its owner container");
            }
            std::size_t& count = owner_counts[static_cast<std::size_t>(
                wqe_id - 1)];
            ++count;
            if (count != 1) {
                throw std::logic_error(
                    "RNIC WQE appears in multiple owner containers");
            }
        };
        for (const WqeId wqe_id : unpublished_) {
            mark_owned(wqe_id, WqeState::Posted);
        }
        for (const WqeId wqe_id : ready_) {
            mark_owned(wqe_id, WqeState::Doorbelled);
        }
        for (const auto& token_and_wqe : inflight_) {
            const WqeRecord& record = wqe(token_and_wqe.second.wqe_id);
            if (!record.network_token.has_value()
                || *record.network_token != token_and_wqe.first) {
                throw std::logic_error(
                    "RNIC in-flight token accounting mismatch");
            }
            mark_owned(token_and_wqe.second.wqe_id, WqeState::InFlight);
        }
        for (const auto& token_and_attempt : packet_attempts_) {
            const PacketAttemptState& attempt = token_and_attempt.second;
            const auto extent = inflight_.find(attempt.extent_token);
            if (token_and_attempt.first != attempt.started.token
                || extent == inflight_.end()
                || attempt.started.parent_token != attempt.extent_token
                || attempt.started.wqe_id != extent->second.wqe_id
                || seen_network_tokens_.count(token_and_attempt.first) == 0) {
                throw std::logic_error(
                    "RNIC packet-attempt ownership accounting mismatch");
            }
        }
        for (const auto& token_and_attempt : completed_packet_attempts_) {
            const PacketAttemptState& attempt = token_and_attempt.second;
            const auto extent = inflight_.find(attempt.extent_token);
            if (token_and_attempt.first != attempt.started.token
                || extent == inflight_.end()
                || packet_attempts_.count(token_and_attempt.first) != 0
                || attempt.started.parent_token != attempt.extent_token
                || attempt.started.wqe_id != extent->second.wqe_id
                || seen_network_tokens_.count(token_and_attempt.first) == 0) {
                throw std::logic_error(
                    "RNIC completed packet tombstone accounting mismatch");
            }
        }
        for (const auto& wqe_and_outcome : pending_outcomes_) {
            if (wqe_and_outcome.first
                != wqe_and_outcome.second.event.wqe_id) {
                throw std::logic_error(
                    "RNIC pending outcome/WQE identity mismatch");
            }
            mark_owned(
                wqe_and_outcome.first,
                WqeState::AwaitingOrderedRetirement);
        }
        for (const auto& key_and_entry : pending_cqes_) {
            const CompletionEntry& entry = key_and_entry.second;
            if (key_and_entry.first.first != entry.visible_at_ps
                || key_and_entry.first.second != entry.cqe_sequence) {
                throw std::logic_error(
                    "RNIC pending CQE key disagrees with its entry");
            }
            mark_owned(entry.wqe_id, WqeState::CompletionPending);
        }
        for (const CompletionEntry& entry : cq_) {
            mark_owned(entry.wqe_id, WqeState::CqeVisible);
        }

        std::size_t unreclaimed = 0;
        std::size_t reclaimed = 0;
        for (std::size_t index = 0; index < records_.size(); ++index) {
            const WqeRecord& record = records_[index];
            if (record.wqe_id != index + 1 || record.sq_sequence != index + 1) {
                throw std::logic_error("RNIC WQE identity/sequence is not monotonic");
            }
            if (record.timeline.sq_reclaimed_at_ps.has_value()) {
                ++reclaimed;
                if (!record.timeline.transport_retired_at_ps.has_value()) {
                    throw std::logic_error("RNIC reclaimed an unretired WQE");
                }
            } else {
                ++unreclaimed;
            }
            if (record.timeline.first_packet_at_ps.has_value()
                    != record.timeline.last_packet_at_ps.has_value()
                || (record.timeline.first_packet_at_ps.has_value()
                    && (*record.timeline.first_packet_at_ps
                            > *record.timeline.last_packet_at_ps
                        || !record.timeline.network_accepted_at_ps.has_value()
                        || *record.timeline.first_packet_at_ps
                            < *record.timeline.network_accepted_at_ps))) {
                throw std::logic_error(
                    "RNIC packet timeline is not an ordered live projection");
            }
            bool needs_owner = false;
            switch (record.state) {
            case WqeState::Posted:
            case WqeState::Doorbelled:
            case WqeState::InFlight:
            case WqeState::AwaitingOrderedRetirement:
            case WqeState::CompletionPending:
            case WqeState::CqeVisible:
                needs_owner = true;
                break;
            case WqeState::RetiredUnsignaled:
            case WqeState::Reclaimed:
            case WqeState::Completed:
            case WqeState::Error:
                break;
            default:
                throw std::logic_error("invalid RNIC WQE state");
            }
            if (owner_counts[index] != (needs_owner ? 1U : 0U)) {
                throw std::logic_error(
                    "RNIC WQE owner-container conservation failed");
            }
        }
        if (unreclaimed != occupied_sq_entries_
            || reclaimed != counters_.sq_reclaimed_wqes) {
            throw std::logic_error("RNIC SQ reclaim accounting mismatch");
        }
        if (counters_.cqes_visible < counters_.cqes_polled
            || counters_.cqes_visible - counters_.cqes_polled != cq_.size()) {
            throw std::logic_error("RNIC CQ producer/consumer accounting mismatch");
        }
        if (fatal_ != fatal_lost_sq_sequence_.has_value()) {
            throw std::logic_error("RNIC fatal CQ-overrun accounting mismatch");
        }
        if (fatal_lost_sq_sequence_.has_value()) {
            const WqeRecord& lost =
                wqe(static_cast<WqeId>(*fatal_lost_sq_sequence_));
            if (lost.state != WqeState::Error
                || lost.timeline.sq_reclaimed_at_ps.has_value()) {
                throw std::logic_error("RNIC reclaimed its first lost CQE");
            }
        }
    }

private:
    struct PendingOutcome {
        NetworkEvent event;
        CompletionStatus status{CompletionStatus::Success};
    };

    using PendingCqeKey = std::pair<Picoseconds, std::uint64_t>;

    struct CandidateOutcome {
        WqeId wqe_id{0};
        PendingOutcome outcome;
    };

    struct PlannedRetirement {
        WqeId wqe_id{0};
        Picoseconds retired_at_ps{0};
        CompletionStatus status{CompletionStatus::Success};
        bool completion_pending{false};
    };

    struct RetirementPlan {
        std::vector<PlannedRetirement> retirements;
        std::map<PendingCqeKey, CompletionEntry> pending_cqes;
        std::optional<PcieFabric::Plan> pcie_plan;
        std::vector<HostMemoryAccessRecord> memory_accesses;
        std::vector<PlannedBusCrossing> bus_crossings;
        Picoseconds retirement_cursor_ps{0};
        Picoseconds cqe_write_cursor_ps{0};
        std::uint64_t next_cqe_sequence{1};
        std::uint64_t next_retire_sequence{1};
    };

    bool hasLiveBus() const noexcept {
        return subsystem_bus_ != nullptr && subsystem_bus_->config().enabled
            && bus_endpoints_.has_value();
    }

    void requireBusSealed(const char* action) const {
        if (hasLiveBus() && !subsystem_bus_->isSealed()) {
            throw std::logic_error(
                std::string("unsealed RNIC subsystem bus rejects ") + action);
        }
    }

    void scheduleBusCrossings(
        const std::vector<PlannedBusCrossing>& crossings) {
        if (!hasLiveBus()) {
            return;
        }
        for (const PlannedBusCrossing& item : crossings) {
            subsystem_bus_->scheduleSignal(
                item.crossing_at_ps,
                item.source_endpoint_id,
                item.signal_name,
                item.payload);
        }
    }

    void validateRequestMemory(const WorkRequest& request) const {
        if (host_memory_ == nullptr) {
            if (request.data_memory.has_value()) {
                throw std::invalid_argument(
                    "RNIC data-memory descriptor requires host memory");
            }
            return;
        }
        if (request.payload_bytes == 0) {
            if (request.data_memory.has_value()) {
                throw std::invalid_argument(
                    "zero-byte RNIC WQE cannot carry data memory");
            }
            return;
        }
        if (!request.data_memory.has_value()
            || request.data_memory->version != kWorkRequestDataMemoryVersion
            || request.data_memory->allocation_id == 0
            || request.data_memory->mkey == 0) {
            throw std::invalid_argument(
                "RNIC host-memory WQE requires a valid data descriptor");
        }
        const HostMemoryDeviceOwnerId peer =
            request.data_memory->peer_device_owner_id;
        if (peer != 0 && peer == host_memory_device_owner_id_) {
            throw std::invalid_argument(
                "RNIC WQE peer data descriptor names its own device");
        }
        const HostMemoryAllocation& allocation = host_memory_->allocation(
            request.data_memory->allocation_id);
        const HostMemoryDeviceOwnerId expected_owner =
            peer == 0 ? host_memory_device_owner_id_ : peer;
        if (allocation.object_kind != HostMemoryObjectKind::DataRegion
            || allocation.device_owner_id != expected_owner
            || allocation.mkey != request.data_memory->mkey) {
            throw std::invalid_argument(
                "RNIC WQE data descriptor does not match its device "
                "allocation");
        }
        // A peer region needs both halves of the contract: this descriptor
        // names the owning device, and that device granted this device read
        // access to its data regions.
        if (peer != 0
            && !host_memory_->peerReadGranted(
                   peer, host_memory_device_owner_id_)) {
            throw std::invalid_argument(
                "RNIC WQE data descriptor names an ungranted peer region");
        }
        if (request.data_memory->allocation_offset_bytes
                > allocation.length_bytes
            || request.payload_bytes
                > allocation.length_bytes
                    - request.data_memory->allocation_offset_bytes) {
            throw std::out_of_range(
                "RNIC WQE data descriptor exceeds its allocation");
        }
    }

    void validateTime(Picoseconds now_ps) const {
        if (now_ps < last_observed_time_ps_) {
            throw std::logic_error("RNIC model time regressed");
        }
    }

    void observeTime(Picoseconds now_ps) {
        validateTime(now_ps);
        last_observed_time_ps_ = now_ps;
    }

    WqeRecord& mutableWqe(WqeId wqe_id) {
        return const_cast<WqeRecord&>(wqe(wqe_id));
    }

    CompletionEntry makeCqe(
        const WqeRecord& record,
        CompletionStatus status,
        Picoseconds retired_at_ps,
        Picoseconds cqe_write_cursor_ps,
        std::uint64_t cqe_sequence,
        RetirementPlan& retirement_plan) const {
        CompletionEntry entry;
        entry.cqe_sequence = cqe_sequence;
        entry.wr_id = record.request.wr_id;
        entry.wqe_id = record.wqe_id;
        entry.sq_sequence = record.sq_sequence;
        entry.qpn = config_.qpn;
        entry.opcode = record.request.opcode;
        entry.status = status;
        entry.valid_fields = kCqeValidWrId | kCqeValidQpn
            | kCqeValidOpcode | kCqeValidStatus | kCqeValidVendorSyndrome;
        // SEND byte count is not a valid raw CQE field. Keep it zero and do
        // not set kCqeValidByteCount; payload size remains in the WQE record.
        entry.byte_count = 0;
        if (status == CompletionStatus::TransportError) {
            entry.vendor_syndrome = 1;
        } else if (status == CompletionStatus::NetworkRejected) {
            entry.vendor_syndrome = 2;
        }
        if (pcie_fabric_ != nullptr) {
            if (!retirement_plan.pcie_plan.has_value()) {
                retirement_plan.pcie_plan.emplace(
                    pcie_fabric_->beginPlan());
            }
            if (host_memory_ != nullptr) {
                HostMemoryAccessRequest cqe_write;
                cqe_write.allocation_id =
                    host_memory_binding_->cq_ring_allocation_id;
                cqe_write.client_id =
                    submission_profile_->rnic_requester_id;
                cqe_write.requester_endpoint_id = fabric_endpoint_id_;
                cqe_write.client_token = record.wqe_id;
                cqe_write.service_class = PcieServiceClass::CqeWrite;
                cqe_write.operation = PcieOperation::PostedWrite;
                cqe_write.request_direction = PcieDirection::DeviceToHost;
                cqe_write.ordering = PcieOrdering::VisibilityDependency;
                cqe_write.ordering_domain =
                    pcie_binding_->pcie_completion_ordering_domain;
                cqe_write.allocation_offset_bytes = ringAllocationOffset(
                    cqe_sequence,
                    config_.cq_depth,
                    pcie_binding_->pcie_cqe_bytes);
                cqe_write.useful_bytes = pcie_binding_->pcie_cqe_bytes;
                cqe_write.transfer_bytes = pcie_binding_->pcie_cqe_bytes;
                cqe_write.submitted_at_ps = retired_at_ps;
                HostMemoryAccessResult result = host_memory_->scheduleAccess(
                    *pcie_fabric_, *retirement_plan.pcie_plan, cqe_write);
                entry.visible_at_ps =
                    result.access_transaction.completed_at_ps;
                retirement_plan.memory_accesses.push_back(
                    std::move(result.record));
            } else {
                PcieTransactionRequest cqe_write;
                cqe_write.client_id =
                    submission_profile_->rnic_requester_id;
                cqe_write.client_token = record.wqe_id;
                cqe_write.service_class = PcieServiceClass::CqeWrite;
                cqe_write.operation = PcieOperation::PostedWrite;
                cqe_write.request_direction = PcieDirection::DeviceToHost;
                cqe_write.ordering = PcieOrdering::VisibilityDependency;
                cqe_write.path_id =
                    pcie_binding_->pcie_cq_memory_path_id;
                cqe_write.ordering_domain =
                    pcie_binding_->pcie_completion_ordering_domain;
                cqe_write.useful_bytes = pcie_binding_->pcie_cqe_bytes;
                cqe_write.transfer_bytes = pcie_binding_->pcie_cqe_bytes;
                cqe_write.first_byte_offset = ringByteOffset(
                    pcie_binding_->pcie_cq_first_byte_offset,
                    cqe_sequence,
                    config_.cq_depth,
                    pcie_binding_->pcie_cqe_bytes);
                cqe_write.submitted_at_ps = retired_at_ps;
                entry.visible_at_ps = pcie_fabric_->schedule(
                    *retirement_plan.pcie_plan,
                    cqe_write).completed_at_ps;
            }
            if (hasLiveBus()) {
                retirement_plan.bus_crossings.push_back(PlannedBusCrossing{
                    retired_at_ps,
                    bus_endpoints_->queue_core,
                    "cqe_dma_write_requested",
                    RnicBusPayload{
                        config_.qpn,
                        record.wqe_id,
                        record.doorbell_batch_id,
                        cqe_sequence,
                        pcie_binding_->pcie_cqe_bytes,
                        "cqe_write"}});
                retirement_plan.bus_crossings.push_back(PlannedBusCrossing{
                    entry.visible_at_ps,
                    bus_endpoints_->pcie_dma,
                    "cqe_dma_write_completed",
                    RnicBusPayload{
                        config_.qpn,
                        record.wqe_id,
                        record.doorbell_batch_id,
                        cqe_sequence,
                        pcie_binding_->pcie_cqe_bytes,
                        "cqe_write"}});
            }
        } else {
            const Picoseconds write_begin =
                std::max(retired_at_ps, cqe_write_cursor_ps);
            entry.visible_at_ps =
                checkedAdd(write_begin, config_.cqe_write_service_ps);
        }
        return entry;
    }

    RetirementPlan planRetirements(
        const CandidateOutcome* candidate = nullptr) const {
        RetirementPlan plan;
        plan.retirement_cursor_ps = retirement_cursor_ps_;
        plan.cqe_write_cursor_ps = cqe_write_cursor_ps_;
        plan.next_cqe_sequence = next_cqe_sequence_;
        plan.next_retire_sequence = next_retire_sequence_;
        if (next_retire_sequence_ <= records_.size()) {
            plan.retirements.reserve(
                records_.size()
                - static_cast<std::size_t>(next_retire_sequence_) + 1);
        }

        while (plan.next_retire_sequence <= records_.size()) {
            const WqeRecord& record =
                records_[plan.next_retire_sequence - 1];
            const PendingOutcome* outcome = nullptr;
            const bool is_candidate =
                candidate != nullptr && candidate->wqe_id == record.wqe_id;
            if (is_candidate) {
                if (pending_outcomes_.count(record.wqe_id) != 0) {
                    throw std::logic_error(
                        "duplicate RNIC WQE network outcome");
                }
                outcome = &candidate->outcome;
            } else {
                const auto outcome_it =
                    pending_outcomes_.find(record.wqe_id);
                if (outcome_it == pending_outcomes_.end()) {
                    break;
                }
                outcome = &outcome_it->second;
            }

            if (is_candidate) {
                if (record.timeline.network_outcome_at_ps.has_value()) {
                    throw std::logic_error(
                        "candidate RNIC retirement already has an outcome");
                }
            } else if (record.state
                           != WqeState::AwaitingOrderedRetirement
                       || !record.timeline.network_outcome_at_ps.has_value()
                       || *record.timeline.network_outcome_at_ps
                           != outcome->event.event_time_ps) {
                throw std::logic_error(
                    "RNIC retirement lacks its recorded network outcome");
            }

            const Picoseconds retired_at = std::max(
                outcome->event.event_time_ps,
                plan.retirement_cursor_ps);
            const bool completion_pending = record.request.signaled
                || outcome->status != CompletionStatus::Success;
            if (completion_pending) {
                if (plan.next_cqe_sequence
                    == std::numeric_limits<std::uint64_t>::max()) {
                    throw std::overflow_error(
                        "RNIC CQE sequence overflow");
                }
                CompletionEntry entry = makeCqe(
                    record,
                    outcome->status,
                    retired_at,
                    plan.cqe_write_cursor_ps,
                    plan.next_cqe_sequence,
                    plan);
                const PendingCqeKey key{
                    entry.visible_at_ps, entry.cqe_sequence};
                if (pending_cqes_.count(key) != 0
                    || !plan.pending_cqes.emplace(key, entry).second) {
                    throw std::logic_error(
                        "duplicate RNIC pending CQE key");
                }
                plan.cqe_write_cursor_ps = entry.visible_at_ps;
                ++plan.next_cqe_sequence;
            }
            plan.retirement_cursor_ps = retired_at;
            plan.retirements.push_back(PlannedRetirement{
                record.wqe_id,
                retired_at,
                outcome->status,
                completion_pending,
            });
            ++plan.next_retire_sequence;
        }
        return plan;
    }

    void commitRetirementPcie(RetirementPlan& plan) {
        if (plan.pcie_plan.has_value()) {
            memory_accesses_.reserve(
                memory_accesses_.size() + plan.memory_accesses.size());
            pcie_fabric_->commit(std::move(*plan.pcie_plan));
            plan.pcie_plan.reset();
            for (HostMemoryAccessRecord& access : plan.memory_accesses) {
                memory_accesses_.push_back(std::move(access));
            }
            plan.memory_accesses.clear();
        }
    }

    void commitRetirements(RetirementPlan&& plan) {
        if (plan.pcie_plan.has_value()) {
            throw std::logic_error(
                "RNIC retirement PCIe plan was not committed first");
        }
        pending_cqes_.merge(plan.pending_cqes);
        for (const PlannedRetirement& item : plan.retirements) {
            pending_outcomes_.erase(item.wqe_id);
            WqeRecord& record = mutableWqe(item.wqe_id);
            record.timeline.transport_retired_at_ps = item.retired_at_ps;
            record.completion_status = item.status;
            record.state = item.completion_pending
                ? WqeState::CompletionPending
                : WqeState::RetiredUnsignaled;
        }
        retirement_cursor_ps_ = plan.retirement_cursor_ps;
        cqe_write_cursor_ps_ = plan.cqe_write_cursor_ps;
        next_cqe_sequence_ = plan.next_cqe_sequence;
        next_retire_sequence_ = plan.next_retire_sequence;
    }

    std::size_t publishCqes(
        Picoseconds boundary_ps,
        bool include_boundary) {
        std::size_t published = 0;
        while (!pending_cqes_.empty()) {
            const Picoseconds visible_at =
                pending_cqes_.begin()->first.first;
            if (visible_at > boundary_ps
                || (!include_boundary && visible_at == boundary_ps)) {
                break;
            }
            CompletionEntry entry = pending_cqes_.begin()->second;
            pending_cqes_.erase(pending_cqes_.begin());
            WqeRecord& record = mutableWqe(entry.wqe_id);
            if (cq_.size() == config_.cq_depth) {
                fatal_ = true;
                fatal_lost_sq_sequence_ = entry.sq_sequence;
                ++counters_.cq_overruns;
                evidence_.push_back(EvidenceEvent{
                    EvidenceTier::Controlled,
                    EvidenceKind::CqOverrun,
                    record.wqe_id,
                    record.request.wr_id,
                    entry.visible_at_ps,
                    DropLocation::None,
                    DropReason::QueueOverflow,
                });
                record.state = WqeState::Error;
                break;
            }

            entry.cq_producer_index = counters_.cqes_visible;
            entry.cq_slot = static_cast<std::size_t>(
                entry.cq_producer_index % config_.cq_depth);
            entry.owner_generation = static_cast<std::uint8_t>(
                (entry.cq_producer_index / config_.cq_depth) & 1U);
            record.timeline.cqe_visible_at_ps = entry.visible_at_ps;
            record.state = WqeState::CqeVisible;
            cq_.push_back(entry);
            ++counters_.cqes_visible;
            counters_.cq_high_watermark =
                std::max(counters_.cq_high_watermark, cq_.size());
            ++published;
        }
        return published;
    }

    std::size_t publishDueCqes(Picoseconds now_ps) {
        return publishCqes(now_ps, true);
    }

    std::size_t publishCqesBefore(Picoseconds now_ps) {
        return publishCqes(now_ps, false);
    }

    void reclaimThrough(std::uint64_t sq_sequence, Picoseconds now_ps) {
        if (sq_sequence < sq_reclaimed_through_) {
            throw std::logic_error("RNIC SQ reclaim sequence regressed");
        }
        if (fatal_lost_sq_sequence_.has_value()
            && sq_sequence >= *fatal_lost_sq_sequence_) {
            throw std::logic_error(
                "RNIC CQ poll cannot reclaim through a lost CQE");
        }
        while (sq_reclaimed_through_ < sq_sequence) {
            WqeRecord& record = records_[sq_reclaimed_through_];
            if (!record.timeline.transport_retired_at_ps.has_value()) {
                throw std::logic_error("RNIC CQE attempted to reclaim live WQE");
            }
            if (!record.timeline.sq_reclaimed_at_ps.has_value()) {
                record.timeline.sq_reclaimed_at_ps = now_ps;
                if (record.state != WqeState::Completed) {
                    record.state = WqeState::Reclaimed;
                }
                --occupied_sq_entries_;
                ++counters_.sq_reclaimed_wqes;
            }
            ++sq_reclaimed_through_;
        }
    }

    WorkQueueConfig config_;
    NetworkPort& network_port_;
    NetworkPortCapabilities network_capabilities_;
    PcieFabric* pcie_fabric_{nullptr};
    std::optional<WorkQueuePcieBinding> pcie_binding_;
    bool qpc_lookup_enabled_{true};
    VirtualHostMemory* host_memory_{nullptr};
    std::optional<WorkQueueHostMemoryBinding> host_memory_binding_;
    HostMemoryDeviceOwnerId host_memory_device_owner_id_{0};
    PcieEndpointId fabric_endpoint_id_{0};
    std::optional<RnicSubmissionProfile> submission_profile_;
    RnicSubsystemBus* subsystem_bus_{nullptr};
    std::optional<RnicDeviceBusEndpoints> bus_endpoints_;
    WorkQueueCounters counters_;
    std::vector<WqeRecord> records_;
    std::vector<EvidenceEvent> evidence_;
    std::vector<HostMemoryAccessRecord> memory_accesses_;
    std::vector<RnicSubmissionRecord> submission_records_;
    std::vector<RnicCqConsumptionRecord> cq_consumption_records_;
    std::deque<WqeId> unpublished_;
    std::deque<WqeId> ready_;
    std::map<NetworkToken, InflightExtent> inflight_;
    std::map<NetworkToken, PacketAttemptState> packet_attempts_;
    std::map<NetworkToken, PacketAttemptState> completed_packet_attempts_;
    std::set<NetworkToken> seen_network_tokens_;
    std::map<WqeId, PendingOutcome> pending_outcomes_;
    std::map<PendingCqeKey, CompletionEntry> pending_cqes_;
    std::deque<CompletionEntry> cq_;

    WqeId next_wqe_id_{1};
    std::uint64_t next_sq_sequence_{1};
    std::uint64_t next_batch_id_{1};
    std::uint64_t next_poll_batch_id_{1};
    std::uint64_t next_cqe_sequence_{1};
    std::uint64_t next_retire_sequence_{1};
    std::uint64_t sq_reclaimed_through_{0};
    std::size_t occupied_sq_entries_{0};

    Picoseconds last_observed_time_ps_{0};
    Picoseconds doorbell_cursor_ps_{0};
    Picoseconds wqe_fetch_cursor_ps_{0};
    Picoseconds scheduler_cursor_ps_{0};
    Picoseconds retirement_cursor_ps_{0};
    Picoseconds cqe_write_cursor_ps_{0};
    bool network_blocked_{false};
    std::optional<Picoseconds> network_retry_at_ps_;
    bool fatal_{false};
    std::optional<std::uint64_t> fatal_lost_sq_sequence_;
};

WorkQueue::WorkQueue(WorkQueueConfig config, NetworkPort& network_port)
    : WorkQueue(
          std::move(config),
          network_port,
          nullptr,
          std::nullopt,
          true,
          nullptr,
          std::nullopt,
          0,
          0,
          std::nullopt) {}

WorkQueue::WorkQueue(
    WorkQueueConfig config,
    NetworkPort& network_port,
    PcieFabric& pcie_fabric,
    WorkQueuePcieBinding pcie_binding)
    : WorkQueue(
          std::move(config),
          network_port,
          &pcie_fabric,
          std::move(pcie_binding),
          true,
          nullptr,
          std::nullopt,
          0,
          0,
          std::nullopt) {}

WorkQueue::WorkQueue(
    WorkQueueConfig config,
    NetworkPort& network_port,
    PcieFabric* pcie_fabric,
    std::optional<WorkQueuePcieBinding> pcie_binding,
    bool qpc_lookup_enabled,
    VirtualHostMemory* host_memory,
    std::optional<WorkQueueHostMemoryBinding> host_memory_binding,
    HostMemoryDeviceOwnerId host_memory_device_owner_id,
    PcieEndpointId fabric_endpoint_id,
    std::optional<RnicSubmissionProfile> submission_profile,
    RnicSubsystemBus* subsystem_bus,
    std::optional<RnicDeviceBusEndpoints> bus_endpoints)
    : impl_(std::make_unique<Impl>(
          std::move(config),
          network_port,
          pcie_fabric,
          std::move(pcie_binding),
          qpc_lookup_enabled,
          host_memory,
          std::move(host_memory_binding),
          host_memory_device_owner_id,
          fabric_endpoint_id,
          std::move(submission_profile),
          subsystem_bus,
          std::move(bus_endpoints))) {}

WorkQueue::~WorkQueue() = default;
WorkQueue::WorkQueue(WorkQueue&&) noexcept = default;
WorkQueue& WorkQueue::operator=(WorkQueue&&) noexcept = default;

PostResult WorkQueue::postSend(
    const WorkRequest& request,
    Picoseconds now_ps) {
    return impl_->postSend(request, now_ps);
}

PostBatchResult WorkQueue::postSendBatch(
    const std::vector<WorkRequest>& requests,
    Picoseconds now_ps) {
    return impl_->postSendBatch(requests, now_ps);
}

DoorbellBatch WorkQueue::ringDoorbell(Picoseconds now_ps) {
    return impl_->ringDoorbell(now_ps, std::nullopt);
}

DoorbellBatch WorkQueue::ringDoorbell(
    Picoseconds now_ps,
    const RnicProducerTaskLink& producer_task) {
    return impl_->ringDoorbell(now_ps, producer_task);
}

std::size_t WorkQueue::progress(Picoseconds now_ps) {
    return impl_->progress(now_ps);
}

void WorkQueue::onNetworkEvent(const NetworkEvent& event) {
    impl_->onNetworkEvent(event);
}

std::vector<CompletionEntry> WorkQueue::pollCompletionQueue(
    std::size_t max_entries,
    Picoseconds now_ps) {
    return impl_->pollCompletionQueue(max_entries, now_ps);
}

std::vector<CompletionEntry> WorkQueue::pollCompletionQueue(
    std::size_t max_entries,
    Picoseconds now_ps,
    const std::vector<RnicCqConsumerTaskLink>& consumer_tasks) {
    return impl_->pollCompletionQueue(max_entries, now_ps, consumer_tasks);
}

std::optional<Picoseconds> WorkQueue::nextEventTime() const {
    return impl_->nextEventTime();
}

bool WorkQueue::peekNextAdmission(
    Picoseconds* out_admitted_at_ps,
    std::uint64_t* out_payload_bytes) const {
    return impl_->peekNextAdmission(out_admitted_at_ps, out_payload_bytes);
}

bool WorkQueue::hasPendingPhysicalWork() const noexcept {
    return impl_->hasPendingPhysicalWork();
}

bool WorkQueue::fatal() const noexcept { return impl_->fatal(); }

std::size_t WorkQueue::occupiedSqEntries() const noexcept {
    return impl_->occupiedSqEntries();
}

std::size_t WorkQueue::completionQueueDepth() const noexcept {
    return impl_->completionQueueDepth();
}

std::size_t WorkQueue::unpublishedWqeCount() const noexcept {
    return impl_->unpublishedWqeCount();
}

const WorkQueueConfig& WorkQueue::config() const noexcept {
    return impl_->config();
}

std::optional<WorkQueuePcieBinding> WorkQueue::pcieBinding() const {
    return impl_->pcieBinding();
}

const WorkQueueCounters& WorkQueue::counters() const noexcept {
    return impl_->counters();
}

const std::vector<WqeRecord>& WorkQueue::records() const noexcept {
    return impl_->records();
}

const std::vector<EvidenceEvent>& WorkQueue::evidence() const noexcept {
    return impl_->evidence();
}

const std::vector<HostMemoryAccessRecord>&
WorkQueue::memoryAccesses() const noexcept {
    return impl_->memoryAccesses();
}

const std::optional<RnicSubmissionProfile>&
WorkQueue::submissionProfile() const noexcept {
    return impl_->submissionProfile();
}

const std::vector<RnicSubmissionRecord>&
WorkQueue::submissionRecords() const noexcept {
    return impl_->submissionRecords();
}

const std::vector<RnicCqConsumptionRecord>&
WorkQueue::cqConsumptionRecords() const noexcept {
    return impl_->cqConsumptionRecords();
}

const WqeRecord& WorkQueue::wqe(WqeId wqe_id) const {
    return impl_->wqe(wqe_id);
}

void WorkQueue::validateInvariants() const {
    impl_->validateInvariants();
}

}  // namespace simllm::rnic
