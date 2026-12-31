"""What the programs of this study share: the frozen numbers, verdicts and answers.

It imports nothing of the repository, because one program runs it with the packages
of the freeze commit.
"""

from __future__ import annotations

import importlib
import importlib.abc
import json
import sys
from pathlib import Path
from typing import Any

STUDY = Path(__file__).resolve().parent
REPOSITORY = STUDY.parents[1]
EXPECTED = json.loads((STUDY / "expectations.json").read_text(encoding="utf-8"))
ENGINES = ("vllm", "torch")


class Unavailable(importlib.abc.MetaPathFinder):
    """Guard G3: vLLM and torch cannot be imported, whatever is installed."""

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> None:
        if fullname.partition(".")[0] in ENGINES:
            raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)


def verdict(checks: dict[str, bool], **observed: Any) -> dict[str, Any]:
    return {"passed": bool(checks) and all(checks.values()), "checks": checks, **observed}


def isolation() -> dict[str, Any]:
    """Whether the engines stayed out of this process, to be asked at its end."""

    def missing(name: str) -> bool:
        try:
            importlib.import_module(name)
        except ModuleNotFoundError:
            return True
        return False

    loaded = {name.partition(".")[0] for name in sys.modules}
    checks = {f"{name}_not_loaded": name not in loaded for name in ENGINES}
    return verdict(checks | {f"{name}_missing": missing(name) for name in ENGINES})


def write_answer(folder: Path, answer: dict[str, Any]) -> None:
    text = json.dumps(answer, indent=2, sort_keys=True)
    (folder / "answer.json").write_text(text, encoding="utf-8", newline="\n")
