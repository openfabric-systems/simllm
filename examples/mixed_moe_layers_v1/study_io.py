"""What the programs of this study share: the frozen numbers, verdicts and answers.

It imports nothing of the repository, because some programs run it with the packages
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


def verdict(checks: dict[str, bool], **observed: Any) -> dict[str, Any]:
    return {"passed": bool(checks) and all(checks.values()), "checks": checks, **observed}


def refused(
    words: Iterable[str],
    action: Callable[[], Any],
    kind: type[Exception] | tuple[type[Exception], ...] = ValueError,
) -> bool:
    """The action refuses, and its message has these words."""

    try:
        action()
    except kind as error:
        return all(word in str(error) for word in words)
    return False


def write_answer(folder: Path, answer: dict[str, Any]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(answer, indent=2, sort_keys=True)
    (folder / "answer.json").write_text(text, encoding="utf-8", newline="\n")
