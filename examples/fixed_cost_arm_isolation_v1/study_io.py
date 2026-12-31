"""What the programs of this study share: the frozen numbers, verdicts and answers.

It imports nothing of the repository, because one program runs it with the packages
of the freeze commit.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

STUDY = Path(__file__).resolve().parent
REPOSITORY = STUDY.parents[1]
EXPECTED = json.loads((STUDY / "expectations.json").read_text(encoding="utf-8"))
INTRA, CROSS, MEASURED = EXPECTED["envelopes"]


def arm(envelope: str, name: str) -> dict[str, Any]:
    """The options of a sink that select one arm of an envelope."""

    return {"collective_fixed_cost_envelope": envelope, "collective_fixed_cost_arm": name}


#: the off arm, and both arms of the two envelopes that existed before this study
FIVE_ARMS = {"off": arm(INTRA, "off")} | {
    f"{short}-{name}": arm(envelope, name)
    for short, envelope in (("intra", INTRA), ("cross", CROSS))
    for name in ("lower", "upper")
}


def verdict(checks: dict[str, bool], **observed: Any) -> dict[str, Any]:
    return {"passed": bool(checks) and all(checks.values()), "checks": checks, **observed}


def message_of(action: Callable[[], Any], kind: type[Exception] = ValueError) -> str | None:
    """What the action says when it refuses, or None when it does not."""

    try:
        action()
    except kind as error:
        return str(error)
    return None


def refused(words: Iterable[str], action: Callable[[], Any], kind=ValueError) -> bool:
    """The action refuses, and its message has these words."""

    message = message_of(action, kind)
    return message is not None and all(word in message for word in words)


def write_answer(folder: Path, answer: dict[str, Any]) -> None:
    text = json.dumps(answer, indent=2, sort_keys=True)
    (folder / "answer.json").write_text(text, encoding="utf-8", newline="\n")
