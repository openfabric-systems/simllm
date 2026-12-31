"""vLLM KV-connector seam for a simulated prefill/decode session.

The real vLLM scheduler calls this connector. SimExecutor has no paged KV
tensor, so worker-side load and save methods are deliberately empty. The
producer returns the exact prompt coverage and bootstrap token through
``kv_transfer_params``; the consumer reports that coverage to its scheduler.
Transfer timing belongs to the session's core KV-handoff event. When
``SimPdProducerRetentionHandle`` is registered for a producer engine (CORE-70),
``request_finished`` returns ``delay_free_blocks=True`` so stock vLLM retains
producer ``BlockPool`` blocks until the shared KV handoff join completes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
)

if TYPE_CHECKING:
    from vllm.forward_context import ForwardContext
    from vllm.v1.attention.backend import AttentionMetadata
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

PD_KV_PARAMS_SCHEMA = "simllm-pd-kv-params-v1"
PD_CONNECTOR_NAME = "SimPdConnector"
PD_CONNECTOR_MODULE = "simllm.adapters.vllm.pd_connector"


@dataclass(frozen=True)
class RetainedProducerLease:
    """Lifecycle evidence for one producer request's retained BlockPool blocks."""

    engine_id: str
    session_request_id: str
    internal_request_id: str
    block_ids: tuple[int, ...]
    retained_at_ps: int
    handoff_completed_at_ps: int | None = None
    released_at_ps: int | None = None


class SimPdProducerRetentionHandle:
    """Track native producer block retention across an in-flight shared KV handoff."""

    def __init__(self, engine_id: str, now_ps_reader: Callable[[], int]) -> None:
        if not isinstance(engine_id, str) or not engine_id.strip():
            raise ValueError("engine_id must be a nonblank string")
        if not callable(now_ps_reader):
            raise TypeError("now_ps_reader must be callable")
        self.engine_id = engine_id
        self._now_ps = now_ps_reader
        self._in_flight: dict[str, RetainedProducerLease] = {}
        self._pending_release: dict[str, RetainedProducerLease] = {}
        self._internal_to_session: dict[str, str] = {}
        self._history: list[RetainedProducerLease] = []

    @property
    def has_in_flight(self) -> bool:
        return bool(self._in_flight)

    @property
    def has_pending_release(self) -> bool:
        return bool(self._pending_release)

    @property
    def has_unreleased_blocks(self) -> bool:
        return bool(self._in_flight or self._pending_release)

    @property
    def history(self) -> tuple[RetainedProducerLease, ...]:
        return tuple(self._history)

    def snapshot_values(self) -> tuple:
        return (
            tuple(sorted(self._in_flight.items())),
            tuple(sorted(self._pending_release.items())),
            tuple(self._history),
        )

    def retain(
        self,
        session_request_id: str,
        internal_request_id: str,
        block_ids: list[int],
    ) -> None:
        if (
            session_request_id in self._in_flight
            or session_request_id in self._pending_release
            or internal_request_id in self._internal_to_session
        ):
            raise RuntimeError("duplicate producer KV block retention lease")
        blocks = tuple(int(b) for b in block_ids)
        if not blocks:
            raise RuntimeError("producer KV retention received no allocated blocks")
        lease = RetainedProducerLease(
            engine_id=self.engine_id,
            session_request_id=session_request_id,
            internal_request_id=internal_request_id,
            block_ids=blocks,
            retained_at_ps=int(self._now_ps()),
        )
        self._in_flight[session_request_id] = lease
        self._internal_to_session[internal_request_id] = session_request_id

    def mark_handoff_completed(
        self, session_request_id: str, completed_at_ps: int
    ) -> None:
        lease = self._in_flight.pop(session_request_id, None)
        if lease is None:
            raise RuntimeError(
                f"completed handoff {session_request_id!r} has no retained producer lease"
            )
        self._pending_release[session_request_id] = RetainedProducerLease(
            engine_id=lease.engine_id,
            session_request_id=lease.session_request_id,
            internal_request_id=lease.internal_request_id,
            block_ids=lease.block_ids,
            retained_at_ps=lease.retained_at_ps,
            handoff_completed_at_ps=completed_at_ps,
        )

    def peek_pending_release_internal_ids(self) -> tuple[str, ...]:
        return tuple(
            lease.internal_request_id for lease in self._pending_release.values()
        )

    def commit_released_internal_ids(
        self, internal_ids: tuple[str, ...], released_at_ps: int
    ) -> None:
        expected = self.peek_pending_release_internal_ids()
        ids = tuple(internal_ids)
        if expected[: len(ids)] != ids:
            raise RuntimeError("producer retention release set changed while pending")
        for internal_id in ids:
            session_id = self._internal_to_session.pop(internal_id)
            lease = self._pending_release.pop(session_id)
            self._history.append(
                RetainedProducerLease(
                    engine_id=lease.engine_id,
                    session_request_id=lease.session_request_id,
                    internal_request_id=lease.internal_request_id,
                    block_ids=lease.block_ids,
                    retained_at_ps=lease.retained_at_ps,
                    handoff_completed_at_ps=lease.handoff_completed_at_ps,
                    released_at_ps=released_at_ps,
                )
            )


_PRODUCER_RETENTION_HANDLES: dict[str, SimPdProducerRetentionHandle] = {}


def register_producer_retention(
    engine_id: str, handle: SimPdProducerRetentionHandle
) -> None:
    if not isinstance(handle, SimPdProducerRetentionHandle) or handle.engine_id != engine_id:
        raise ValueError("invalid producer retention handle binding")
    if engine_id in _PRODUCER_RETENTION_HANDLES:
        raise ValueError(f"producer retention handle already exists for {engine_id!r}")
    _PRODUCER_RETENTION_HANDLES[engine_id] = handle


def unregister_producer_retention(engine_id: str) -> None:
    _PRODUCER_RETENTION_HANDLES.pop(engine_id, None)


@dataclass(frozen=True)
class SimPdConnectorMetadata(KVConnectorMetadata):
    """Opaque no-tensor metadata accepted by SimExecutor."""

    request_ids: tuple[str, ...] = ()


def _params_for_consumer(request: Request) -> dict[str, Any] | None:
    params = request.kv_transfer_params
    if not params or not params.get("do_remote_prefill"):
        return None
    if params.get("schema") != PD_KV_PARAMS_SCHEMA:
        raise ValueError("decode request has unsupported SimLLM KV parameters")
    session_request_id = params.get("session_request_id")
    if not isinstance(session_request_id, str) or not session_request_id:
        raise ValueError("decode request is missing its session request identity")
    if params.get("remote_request_id") != session_request_id:
        raise ValueError("decode request identity disagrees with remote KV parameters")
    remote_num_tokens = params.get("remote_num_tokens")
    if isinstance(remote_num_tokens, bool) or type(remote_num_tokens) is not int:
        raise TypeError("remote_num_tokens must be an integer")
    if not 0 < remote_num_tokens < request.num_prompt_tokens:
        raise ValueError(
            "remote_num_tokens must cover the original prompt and leave the "
            "decode bootstrap token local"
        )
    bootstrap = params.get("bootstrap_token_id")
    if isinstance(bootstrap, bool) or type(bootstrap) is not int or bootstrap < 0:
        raise ValueError("bootstrap_token_id must be a nonnegative integer")
    if request.prompt_token_ids is None or request.prompt_token_ids[-1] != bootstrap:
        raise ValueError("decode prompt does not end with the producer bootstrap token")
    return params


class SimPdConnector(KVConnectorBase_V1):
    """Scheduler-active, tensor-free connector for SimExecutor."""

    def __init__(
        self,
        vllm_config: Any,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        kv_role = self._kv_transfer_config.kv_role
        if kv_role not in ("kv_producer", "kv_consumer"):
            raise ValueError(
                "SimPdConnector requires an exact kv_producer or kv_consumer role"
            )
        self._scheduled_request_ids: set[str] = set()

    @property
    def declared_pool_role(self) -> str:
        return (
            "prefill"
            if self._kv_transfer_config.kv_role == "kv_producer"
            else "decode"
        )

    def start_load_kv(self, forward_context: ForwardContext, **kwargs: Any) -> None:
        return None

    def wait_for_layer_load(self, layer_name: str) -> None:
        return None

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: Any,
        attn_metadata: AttentionMetadata,
        **kwargs: Any,
    ) -> None:
        return None

    def wait_for_save(self) -> None:
        return None

    def get_num_new_matched_tokens(
        self,
        request: Request,
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        if self._kv_transfer_config.kv_role != "kv_consumer":
            return 0, False
        params = _params_for_consumer(request)
        if params is None:
            return 0, False
        count = int(params["remote_num_tokens"]) - int(num_computed_tokens)
        return max(count, 0), False

    def update_state_after_alloc(
        self,
        request: Request,
        blocks: KVCacheBlocks,
        num_external_tokens: int,
    ) -> None:
        if num_external_tokens > 0:
            if self._kv_transfer_config.kv_role != "kv_consumer":
                raise RuntimeError("a producer cannot admit external KV tokens")
            _params_for_consumer(request)
            self._scheduled_request_ids.add(request.request_id)

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> SimPdConnectorMetadata:
        request_ids = tuple(sorted(self._scheduled_request_ids))
        self._scheduled_request_ids.clear()
        return SimPdConnectorMetadata(request_ids=request_ids)

    def request_finished(
        self,
        request: Request,
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        if self._kv_transfer_config.kv_role != "kv_producer":
            return False, None
        from vllm.v1.request import RequestStatus

        if request.status in (
            RequestStatus.FINISHED_ABORTED,
            RequestStatus.FINISHED_ERROR,
        ):
            return False, None
        output_token_ids = tuple(request.output_token_ids)
        if len(output_token_ids) != 1:
            raise ValueError(
                "the simulated prefill producer must finish with one bootstrap token"
            )
        input_params = request.kv_transfer_params
        if not isinstance(input_params, dict):
            raise TypeError("prefill request is missing its session parameters")
        if input_params.get("schema") != PD_KV_PARAMS_SCHEMA:
            raise ValueError("prefill request has unsupported session parameters")
        session_request_id = input_params.get("session_request_id")
        if not isinstance(session_request_id, str) or not session_request_id:
            raise ValueError("prefill request is missing its session request identity")
        params = {
            "schema": PD_KV_PARAMS_SCHEMA,
            "do_remote_prefill": True,
            "do_remote_decode": False,
            "remote_engine_id": self._kv_transfer_config.engine_id,
            "remote_request_id": session_request_id,
            "session_request_id": session_request_id,
            "remote_num_tokens": request.num_prompt_tokens,
            "bootstrap_token_id": int(output_token_ids[0]),
            "worker_tensor_transfer": False,
            "timing_authority": "simllm-declared-kv-handoff-v1",
        }
        handle = _PRODUCER_RETENTION_HANDLES.get(
            str(self._kv_transfer_config.engine_id or "")
        )
        if handle is not None:
            handle.retain(session_request_id, request.request_id, block_ids)
            return True, params
        return False, params


__all__ = [
    "PD_CONNECTOR_MODULE",
    "PD_CONNECTOR_NAME",
    "PD_KV_PARAMS_SCHEMA",
    "RetainedProducerLease",
    "SimPdConnector",
    "SimPdConnectorMetadata",
    "SimPdProducerRetentionHandle",
    "register_producer_retention",
    "unregister_producer_retention",
]
