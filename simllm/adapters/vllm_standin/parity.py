"""Compare the stand-ins with an installed vLLM.

The stand-ins claim to match the pinned release. This check tells whether they
do, and what to transcribe again when the pin moves::

    python -m simllm.adapters.vllm_standin.parity

It prints one line per difference and needs vLLM, but no GPU.
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import itertools
import re
from collections.abc import Iterator
from enum import Enum
from functools import cached_property
from typing import Any

from simllm.adapters.vllm_standin import _CONTENTS, config, transcribed

_CONFIG_CLASSES = (
    config.VllmConfig,
    config.ModelConfig,
    config.CacheConfig,
    config.ParallelConfig,
    config.SchedulerConfig,
    config.CompilationConfig,
)


def differences_from_vllm() -> list[str]:
    """Every point in which a stand-in differs from the installed vLLM.

    Of a data type, the fields, their order and their defaults are compared; of
    a class, the methods the stand-in has and their signatures; of the
    configuration, whether vLLM has the attributes at all, because their values
    are the user's.
    """

    found: list[str] = []
    for module_name, names in _CONTENTS.items():
        module = importlib.import_module(module_name)
        for name in names:
            theirs = getattr(module, name, None)
            if theirs is None:
                found.append(f"{name}: missing in {module_name}")
            else:
                found += _differences(name, getattr(transcribed, name), theirs)
    vllm_config = importlib.import_module("vllm.config")
    for ours in _CONFIG_CLASSES:
        theirs = getattr(vllm_config, ours.__name__)
        known = _attribute_names(theirs)
        found += [
            f"{ours.__name__}.{field.name}: missing in vLLM"
            for field in dataclasses.fields(ours)
            if field.name not in known
        ]
        found += _method_differences(ours.__name__, ours, theirs)
    return found


def _differences(name: str, ours: Any, theirs: Any) -> Iterator[str]:
    if inspect.isfunction(ours):
        yield from _compare(name, "signature", _signature(ours), _signature(theirs))
        if ours is transcribed.get_pp_indices:
            for layers, size in itertools.product(range(1, 65), range(1, 9)):
                for rank in range(min(size, layers)):
                    stage = (layers, rank, size)
                    yield from _compare(f"{name}{stage}", "result", ours(*stage), theirs(*stage))
    elif issubclass(ours, Enum):
        for member in ours:
            value = getattr(theirs, member.name, None)
            yield from _compare(f"{name}.{member.name}", "value", _plain(member), _plain(value))
    elif issubclass(ours, tuple):
        for attribute in ("_fields", "_field_defaults"):
            yield from _compare(
                name, attribute, getattr(ours, attribute), getattr(theirs, attribute, None)
            )
    else:
        if dataclasses.is_dataclass(ours):
            yield from _compare(name, "fields", _fields(ours), _fields(theirs))
        elif ours is transcribed.IterationStats:
            yield from _compare(name, "attributes", _attributes(ours()), _attributes(theirs()))
        yield from _method_differences(name, ours, theirs)


def _method_differences(name: str, ours: type, theirs: type) -> Iterator[str]:
    generated = set() if not dataclasses.is_dataclass(ours) else set(dir(_Generated))
    known = _attribute_names(theirs)
    for method, value in vars(ours).items():
        if method in generated or not _is_method(value):
            continue
        path = f"{name}.{method}"
        if method not in known:
            yield f"{path}: missing in vLLM"
        elif not isinstance(value, (property, cached_property)):
            other = inspect.getattr_static(theirs, method, None)
            yield from _compare(path, "kind", type(value).__name__, type(other).__name__)
            yield from _compare(path, "signature", _signature(value), _signature(other))


@dataclasses.dataclass(frozen=True)
class _Generated:
    """The methods that a dataclass gets without writing them."""


def _attribute_names(cls: type) -> set[str]:
    """What an instance has: members, annotated fields, and what methods assign."""

    annotated = {name for base in cls.__mro__ for name in getattr(base, "__annotations__", {})}
    assigned = re.findall(r"\bself\.(\w+)(?:: [^=\n]+)? = ", inspect.getsource(cls))
    return annotated.union(dir(cls), assigned)


def _is_method(value: Any) -> bool:
    return inspect.isfunction(value) or isinstance(
        value, (classmethod, staticmethod, property, cached_property)
    )


def _compare(name: str, what: str, ours: Any, theirs: Any) -> Iterator[str]:
    if ours != theirs:
        yield f"{name}: {what} {ours!r}, in vLLM {theirs!r}"


def _signature(function: Any) -> list[tuple[str, str, Any]]:
    parameters = inspect.signature(getattr(function, "__func__", function)).parameters
    return [(p.name, p.kind.name, _plain(p.default)) for p in parameters.values()]


def _fields(cls: type) -> list[tuple[str, bool, Any]]:
    described = []
    for field in dataclasses.fields(cls):
        default = field.default
        if field.default_factory is not dataclasses.MISSING:
            default = field.default_factory()
        described.append((field.name, field.kw_only, _plain(default)))
    return described


def _attributes(value: Any) -> list[tuple[str, Any]]:
    return [
        (name, "a time" if name.endswith("timestamp") else _plain(attribute))
        for name, attribute in vars(value).items()
    ]


def _plain(value: Any) -> Any:
    """``value`` without the identity of the class it comes from."""

    if value is inspect.Parameter.empty or value is dataclasses.MISSING:
        return "required"
    if isinstance(value, Enum):
        return type(value).__name__, value.name, value.value
    if dataclasses.is_dataclass(value):
        return type(value).__name__, [
            (field.name, _plain(getattr(value, field.name)))
            for field in dataclasses.fields(value)
        ]
    return value


def main() -> int:
    import vllm

    found = differences_from_vllm()
    print(f"vLLM {vllm.__version__}: {len(found)} differences")
    for line in found:
        print(line)
    return bool(found)


if __name__ == "__main__":
    raise SystemExit(main())
