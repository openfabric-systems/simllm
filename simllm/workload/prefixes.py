"""Shared-prefix synthetic prompt builders for system pools and multi-turn sessions (WORK-1)."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral

from simllm.workload.serving import HashedTokenPrompts

SHARED_PREFIX_PROMPTS_AUTHORITY = "simllm-shared-prefix-prompts-v1"


def _require_int(name: str, value: object, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    ival = int(value)
    if minimum is not None and ival < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return ival


def _hashed_token(seed: int, domain: str, key_body: str, first_token_id: int, span: int) -> int:
    raw = f"{seed}\0{domain}\0{key_body}".encode()
    digest = hashlib.blake2b(raw, digest_size=8, person=b"simllm-prefix").digest()
    return first_token_id + int.from_bytes(digest, "big", signed=False) % span


@dataclass(frozen=True)
class SharedPrefixPrompts:
    """Deterministic prompt builder with system-prompt pools and multi-turn sessions.

    When ``system_prefix_tokens == 0``, ``turns_per_session == 1``,
    ``turn_history_tokens == 0``, and ``session_overrides is None``, calls
    delegate directly to :class:`HashedTokenPrompts`, preserving unshared
    synthetic prompts byte for byte.
    """

    vocab_size: int
    seed: int = 0
    first_token_id: int = 0
    num_system_prompts: int = 1
    system_prefix_tokens: int = 0
    turns_per_session: int = 1
    turn_history_tokens: int = 0
    pool_selection: str = "round-robin"
    session_overrides: Mapping[str, tuple[int, int]] | None = None

    def __post_init__(self) -> None:
        v_size = _require_int("vocab_size", self.vocab_size, minimum=1)
        s_val = _require_int("seed", self.seed)
        first_id = _require_int("first_token_id", self.first_token_id, minimum=0)
        if first_id >= v_size:
            raise ValueError("first_token_id must be inside the vocabulary")
        n_pools = _require_int(
            "num_system_prompts", self.num_system_prompts, minimum=1
        )
        sys_toks = _require_int(
            "system_prefix_tokens", self.system_prefix_tokens, minimum=0
        )
        turns = _require_int(
            "turns_per_session", self.turns_per_session, minimum=1
        )
        hist_toks = _require_int(
            "turn_history_tokens", self.turn_history_tokens, minimum=0
        )
        if self.pool_selection not in ("round-robin", "hashed"):
            raise ValueError(
                "pool_selection must be 'round-robin' or 'hashed'"
            )
        if self.session_overrides is not None:
            if not isinstance(self.session_overrides, Mapping):
                raise TypeError("session_overrides must be a Mapping or None")
            normalized: dict[str, tuple[int, int]] = {}
            for req_id, pair in self.session_overrides.items():
                if not isinstance(req_id, str) or not req_id:
                    raise ValueError(
                        "session_overrides keys must be nonempty strings"
                    )
                if not isinstance(pair, tuple) or len(pair) != 2:
                    raise TypeError(
                        "session_overrides values must be (session_index, turn_index) pairs"
                    )
                s_idx = _require_int("session_index", pair[0], minimum=0)
                t_idx = _require_int("turn_index", pair[1], minimum=0)
                normalized[req_id] = (s_idx, t_idx)
            object.__setattr__(self, "session_overrides", normalized)

        object.__setattr__(self, "vocab_size", v_size)
        object.__setattr__(self, "seed", s_val)
        object.__setattr__(self, "first_token_id", first_id)
        object.__setattr__(self, "num_system_prompts", n_pools)
        object.__setattr__(self, "system_prefix_tokens", sys_toks)
        object.__setattr__(self, "turns_per_session", turns)
        object.__setattr__(self, "turn_history_tokens", hist_toks)

    @property
    def is_zero_prefix_identity(self) -> bool:
        return (
            self.system_prefix_tokens == 0
            and self.turns_per_session == 1
            and self.turn_history_tokens == 0
            and self.session_overrides is None
        )

    def pool_for_session(self, session_index: int) -> int:
        _require_int("session_index", session_index, minimum=0)
        if self.pool_selection == "round-robin":
            return session_index % self.num_system_prompts
        raw = f"{self.seed}\0pool\0{session_index}".encode()
        digest = hashlib.blake2b(raw, digest_size=8, person=b"simllm-prefix").digest()
        return int.from_bytes(digest, "big", signed=False) % self.num_system_prompts

    def _system_prefix(self, pool_id: int) -> tuple[int, ...]:
        if self.system_prefix_tokens == 0:
            return ()
        span = self.vocab_size - self.first_token_id
        base0 = _hashed_token(self.seed, "sys-anchor", "0", 0, span)
        tok0 = self.first_token_id + ((base0 + pool_id) % span)
        rest = [
            _hashed_token(
                self.seed, "sys", f"{pool_id}\0{pos}", self.first_token_id, span
            )
            for pos in range(1, self.system_prefix_tokens)
        ]
        return (tok0, *rest)

    def _turn_block(
        self, session_index: int, turn_index: int, length: int
    ) -> tuple[int, ...]:
        if length <= 0:
            return ()
        span = self.vocab_size - self.first_token_id
        base0 = _hashed_token(
            self.seed, "turn-anchor", f"{turn_index}", 0, span
        )
        tok0 = self.first_token_id + ((base0 + session_index) % span)
        rest = [
            _hashed_token(
                self.seed,
                "turn",
                f"{session_index}\0{turn_index}\0{pos}",
                self.first_token_id,
                span,
            )
            for pos in range(1, length)
        ]
        return (tok0, *rest)

    def __call__(
        self, request_id: str, prompt_length: int, ordinal: int
    ) -> tuple[int, ...]:
        p_len = _require_int("prompt_length", prompt_length, minimum=1)
        ord_val = _require_int("ordinal", ordinal, minimum=0)
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("request_id must be a nonempty string")

        if self.is_zero_prefix_identity:
            return HashedTokenPrompts(
                vocab_size=self.vocab_size,
                seed=self.seed,
                first_token_id=self.first_token_id,
            )(request_id, p_len, ord_val)

        if self.session_overrides is not None and request_id in self.session_overrides:
            session_idx, turn_idx = self.session_overrides[request_id]
        else:
            session_idx, turn_idx = divmod(ord_val, self.turns_per_session)

        required_shared = (
            self.system_prefix_tokens + turn_idx * self.turn_history_tokens
        )
        if p_len < required_shared:
            raise ValueError(
                f"prompt_length {p_len} for request {request_id!r} is shorter "
                f"than required shared prefix {required_shared}"
            )

        pool_id = self.pool_for_session(session_idx)
        tokens: list[int] = list(self._system_prefix(pool_id))
        for prior_turn in range(turn_idx):
            tokens.extend(
                self._turn_block(session_idx, prior_turn, self.turn_history_tokens)
            )

        remaining = p_len - len(tokens)
        if remaining > 0 and self.turn_history_tokens > 0:
            cur_take = min(self.turn_history_tokens, remaining)
            tokens.extend(self._turn_block(session_idx, turn_idx, cur_take))
            remaining = p_len - len(tokens)

        if remaining > 0:
            span = self.vocab_size - self.first_token_id
            base0 = _hashed_token(self.seed, "priv-anchor", "0", 0, span)
            tok0 = self.first_token_id + ((base0 + ord_val + session_idx) % span)
            tokens.append(tok0)
            for pos in range(1, remaining):
                tokens.append(
                    _hashed_token(
                        self.seed,
                        "priv",
                        f"{ord_val}\0{request_id}\0{pos}",
                        self.first_token_id,
                        span,
                    )
                )

        return tuple(tokens)


__all__ = ["SHARED_PREFIX_PROMPTS_AUTHORITY", "SharedPrefixPrompts"]
