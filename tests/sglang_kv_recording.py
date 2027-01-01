"""Write down what a live SGLang scheduler does to its KV cache, and play it again without SGLang.

The KV observer of the SGLang adapter stands around methods of the scheduler's own objects. A
recording has every call of these methods from a live run, in the same order and nesting, and
between them what the observer can read off the objects at that moment. :class:`Playback` makes
the same calls on stand-ins, so the observer meets the same scheduler again without SGLang and
without torch.

    python tests/sglang_kv_recording.py NAME FILE

writes the run NAME of :data:`RUNS` to FILE in an environment with SGLang. The tracked files
are ``tests/fixtures/sglang/kv_calls_NAME.json``.

In a recording a list is a call: its name, its arguments, what happened inside, and its result.
An object is a change: requests by their names, and ``pool`` for what is free and what only the
tree keeps. Slots are written as ranges, such as ``1-4 9-12``.
"""

from __future__ import annotations

import functools
import importlib.util
import json
import sys
import tempfile
from collections.abc import Callable, Iterable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

REPOSITORY = Path(__file__).resolve().parents[1]
STUDY = REPOSITORY / "examples/sglang_kv_lifecycle_cases_v1"
FIXTURES = Path(__file__).parent / "fixtures/sglang"

#: the methods around which the observer stands, by the object that has them
METHODS = {
    "scheduler": ("get_next_batch_to_run", "get_new_batch_prefill"),
    "policy": ("calc_priority",),
    "tree": ("match_prefix", "evict", "cache_unfinished_req", "cache_finished_req", "reset"),
    "table": ("alloc",),
    "allocator": ("alloc", "alloc_extend", "alloc_decode", "free", "free_segment"),
}
PASS = "scheduler.get_next_batch_to_run"

#: a model with two layers, which the kernels of the simulated GPU compute in no time
MODEL = {
    "architectures": ["Qwen2ForCausalLM"],
    "model_type": "qwen2",
    "torch_dtype": "bfloat16",
    "hidden_act": "silu",
    "hidden_size": 128,
    "intermediate_size": 256,
    "num_attention_heads": 4,
    "num_hidden_layers": 2,
    "num_key_value_heads": 2,
    "vocab_size": 8192,
    "max_position_embeddings": 4096,
    "rms_norm_eps": 1e-06,
    "rope_theta": 10000.0,
    "tie_word_embeddings": False,
}


def engine(**settings: Any) -> dict[str, Any]:
    """Return the settings of a small engine with some changes."""

    return {
        "page_tokens": 1,
        "pool_tokens": 64,
        "radix_cache": True,
        "max_requests": 8,
        "max_prefill_tokens": 16384,
        "chunk_tokens": None,
        "mixed_chunk": False,
        "context_length": 4096,
    } | settings


def waves(*private: int, **settings: Any) -> dict[str, Any]:
    return {"kind": "waves", "private_tokens": list(private), **settings}


#: The runs with a recording. Their numbers were chosen so that much happens in a few steps.
#: ``aborts`` names the requests that a client takes back before a pass, by its number, and
#: ``policy`` the order of the waiting requests, where it is not that of their arrival.
RUNS: dict[str, dict[str, Any]] = {
    # texts that two requests compute at once, evictions and a retraction, one slot at a time
    "slots": {
        "engine": engine(pool_tokens=96, max_requests=5),
        "workload": waves(6, 13, waves=3, shared_tokens=8, outputs=7, gap_ps=1_000_000),
    },
    # the same in pages, with prompts that are computed in pieces beside outputs
    "pieces": {
        "engine": engine(
            page_tokens=4, pool_tokens=96, max_requests=5, chunk_tokens=24, mixed_chunk=True
        ),
        "workload": waves(3, 10, waves=4, shared_tokens=16, outputs=17, gap_ps=10_000_000),
    },
    # without a radix tree SGLang has a cache of another kind, which keeps no text
    "no-tree": {
        "engine": engine(
            page_tokens=4, pool_tokens=96, radix_cache=False, max_requests=5, chunk_tokens=16
        ),
        "workload": waves(8, 12, waves=3, shared_tokens=8, outputs=7, gap_ps=3_000_000),
    },
    # SGLang looks up all that wait, and the longest known text comes first
    "longest-prefix": {
        "engine": engine(pool_tokens=96, max_requests=5),
        "workload": waves(6, 13, waves=3, shared_tokens=8, outputs=7, gap_ps=1_000_000),
        "policy": "lpm",
    },
    # two requests with the same prompt, whose answers are the same too
    "twins": {
        "engine": engine(page_tokens=4, pool_tokens=64),
        "workload": {
            "kind": "listed",
            "requests": [
                {"name": name, "prompt": [[1000, 14]], "outputs": 7, "at_ps": 0}
                for name in ("w00", "w01")
            ],
        },
    },
    # clients that give up in the middle of a prompt, while they wait for slots, and in the
    # middle of an answer; at the end the cache is emptied
    "aborts": {
        "engine": engine(page_tokens=4, pool_tokens=64, max_requests=4, chunk_tokens=16),
        "workload": waves(40, 9, 9, 20, waves=1, shared_tokens=8, outputs=6, gap_ps=0),
        "aborts": {"2": "w00", "5": "w03", "6": "w02"},
    },
}


def cell_of(name: str) -> dict[str, Any]:
    """Return a run in the form that the model of the study takes."""

    return {"model": "tiny", "gpu": "h100", **RUNS[name]}


def constants() -> dict[str, Any]:
    """Return the other numbers that the model takes: those of its study with the tiny model."""

    return study_program("predict").landed() | {"models": {"tiny": MODEL}}


def study_program(name: str) -> ModuleType:
    """Import a program of the study of SGLang under a name that no other study has."""

    title = f"{STUDY.name}_{name}"
    if title not in sys.modules:
        spec = importlib.util.spec_from_file_location(title, STUDY / f"{name}.py")
        sys.modules[title] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[title])
    return sys.modules[title]


# Slots as text


def to_text(slots: Iterable[int]) -> str:
    """Write slots as ranges."""

    runs: list[list[int]] = []
    for slot in map(int, slots):
        if runs and slot == runs[-1][1] + 1:
            runs[-1][1] = slot
        else:
            runs.append([slot, slot])
    return " ".join(str(first) if first == last else f"{first}-{last}" for first, last in runs)


class Slots(tuple):
    """Slots with the few things that the observer does to a tensor of them."""

    __slots__ = ()

    @classmethod
    def from_text(cls, text: str) -> Slots:
        ends = ([int(end) for end in part.split("-")] for part in text.split())
        return cls(slot for end in ends for slot in range(end[0], end[-1] + 1))

    def __getitem__(self, key: Any) -> Any:
        found = super().__getitem__(key)
        return Slots(found) if isinstance(key, slice) else found

    def tolist(self) -> list[int]:
        return list(self)


# The live side


class Recorder:
    """Stand around the methods of a live scheduler and write down every call."""

    def __init__(self, scheduler: Any) -> None:
        self.scheduler = scheduler
        #: where the next entry goes: the top, or the inside of a call
        self.entries: list[Any] = []
        self.calls = self.entries
        self.requests: dict[str, Any] = {}
        #: what the recording says of each request and of the pool so far
        self.told: dict[str, dict[str, Any]] = {}
        self.table = scheduler.req_to_token_pool
        self.allocator = scheduler.token_to_kv_pool_allocator
        self.tree = scheduler.tree_cache
        owners = {"scheduler": scheduler, "policy": scheduler.policy, "tree": self.tree}
        owners |= {"table": self.table, "allocator": self.allocator}
        for owner, names in METHODS.items():
            for name in names:
                method = getattr(owners[owner], name)
                setattr(owners[owner], name, self.around(f"{owner}.{name}", method))

    def around(self, title: str, method: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(method)
        def seen(*args: Any, **named: Any) -> Any:
            arguments = self.arguments(title, args, named)
            self.look()
            outside, inside = self.entries, []
            outside.append([title, arguments, inside])
            self.entries = inside
            result = method(*args, **named)
            self.look()
            self.entries = outside
            outside[-1].append(self.result(title, result))
            return result

        return seen

    def arguments(self, title: str, args: tuple, named: dict[str, Any]) -> Any:
        """Return what the observer reads of the arguments, or passes on."""

        if title == PASS:
            self.know(self.scheduler.waiting_queue)
        elif title == "tree.match_prefix":
            return None if args[0].req is None else self.know([args[0].req])[0]
        elif title in ("tree.cache_unfinished_req", "tree.cache_finished_req"):
            return {"req": self.know(args[:1])[0], "args": list(args[1:]), **named}
        elif title == "table.alloc":
            return self.know(args[0])
        elif title in ("allocator.free", "allocator.free_segment"):
            return to_text(args[0].tolist())
        elif title == "tree.reset" and not self.tree.is_chunk_cache():
            return to_text(self.tree.all_values_flatten().tolist())
        return None

    def result(self, title: str, result: Any) -> Any:
        if title == PASS:
            return result.batch_to_run and [req.rid for req in result.batch_to_run.reqs]
        if title == "scheduler.get_new_batch_prefill":
            return bool(result.running_batch.batch_is_full)
        if title in ("allocator.alloc", "allocator.alloc_extend", "allocator.alloc_decode"):
            return None if result is None else to_text(result.tolist())
        return result if title == "table.alloc" else None

    def know(self, reqs: Iterable[Any]) -> list[str]:
        """Return the names of requests, and keep an eye on them from now on."""

        for req in reqs:
            self.requests.setdefault(req.rid, req)
        return [req.rid for req in reqs]

    def look(self) -> None:
        """Write down what has changed since the last time."""

        now = {name: self.state_of(req) for name, req in self.requests.items()}
        free, kept = self.allocator.available_size(), self.tree.evictable_size()
        now["pool"] = {"free": free, "kept": kept}
        changes = {}
        for name, state in now.items():
            told = self.told.setdefault(name, {})
            new = {key: value for key, value in state.items() if told.get(key, self) != value}
            if new:
                changes[name] = new
                told |= new
        if changes:
            self.entries.append(changes)

    def state_of(self, req: Any) -> dict[str, Any]:
        row, status = req.req_pool_idx, getattr(req.to_finish, "status_code", None)
        held = req.kv and self.table.req_to_token[row, : req.kv.kv_allocated_len]
        return {
            "row": row,
            "slots": to_text(() if held is None else held),
            "found": to_text(req.prefix_indices),
            "committed": req.kv_committed_len,
            "finished": req.finished_reason is not None,
            "status": None if status is None else int(status),
        }


def record(name: str) -> dict[str, Any]:
    """Run one of :data:`RUNS` in a live engine without any observer and return its recording."""

    arm, cell = study_program("engine_arm"), cell_of(name)
    with tempfile.TemporaryDirectory(prefix="kv-") as folder:
        model = Path(folder) / "model"
        model.mkdir()
        (model / "config.json").write_text(json.dumps(MODEL), encoding="utf-8")
        job = {"cell": cell, "model": str(model), "model_config": MODEL, "gaps": []}
        job |= {"gpu": constants()["gpus"][cell["gpu"]], "packages": str(REPOSITORY)}
        arm.load_packages(job)
        from sglang import __version__
        from sglang.srt.managers.io_struct import AbortReq
        from sglang.srt.managers.schedule_policy import CacheAwarePolicy

        scheduler, pump, worker = arm.build_engine(job, arm.sink_without_a_pool(job))
        if "policy" in cell:
            scheduler.policy.policy = CacheAwarePolicy(cell["policy"])
        recorder, aborts, step = Recorder(scheduler), cell.get("aborts", {}), pump.step
        answers = scheduler.ipc_channels.send_to_tokenizer
        send = answers.send_output

        def seen_step() -> Any:
            request = aborts.get(str(pump.step_ordinal))
            if request is not None:
                scheduler.abort_request(AbortReq(rid=request))
            return step()

        def seen_send(output: Any, request: Any = None) -> None:
            # SGLang says in another way that it gave up a request which does not run
            if isinstance(output, AbortReq):
                pump._finished.add(output.rid)
            send(output, request)

        pump.step, answers.send_output = seen_step, seen_send
        requests = arm.predict.expand(cell["workload"], job["gaps"])
        arm.play(pump, worker.clock, requests, lambda request, at_ps: None)
        if "aborts" in cell and not scheduler.flush_cache():
            raise RuntimeError("SGLang did not empty its cache")
        recorder.look()
    steps = [
        [
            record.virtual_time_ps,
            [
                [item.request_id, item.phase.value, item.num_new_tokens, item.context_length]
                for item in record.scheduled
            ],
            record.sampled_request_ids,
        ]
        for record in worker.step_records
    ]
    return {
        "source": f"SGLang {__version__} with SimTpModelWorker, tests/sglang_kv_recording.py",
        "run": cell,
        "cache": type(scheduler.tree_cache).__name__,
        "steps": steps,
        "calls": recorder.calls,
    }


def write(recording: dict[str, Any], path: Path) -> None:
    """Write a recording with one line for each step and each call at the top."""

    lines = []
    for key, value in recording.items():
        if isinstance(value, list):
            rows = ",\n  ".join(json.dumps(row, separators=(",", ":")) for row in value)
            lines.append(f"{json.dumps(key)}: [\n  {rows}\n ]")
        else:
            lines.append(f"{json.dumps(key)}: {json.dumps(value)}")
    path.write_text("{" + ",\n ".join(lines) + "}\n", encoding="utf-8", newline="\n")


# The side without SGLang


class Playback:
    """Stand-ins for a scheduler and its objects, whose methods make the recorded calls."""

    def __init__(self, recording: dict[str, Any]) -> None:
        self.recording = recording
        settings = recording["run"]["engine"]
        self.requests: dict[str, Any] = {}
        self.free = self.kept = 0
        #: the call that somebody has to make next
        self.coming: list[Any] | None = None
        methods = {
            owner: {name: self.stand_in(f"{owner}.{name}") for name in names}
            for owner, names in METHODS.items()
        }
        self.tree = type(recording["cache"], (), {})()
        vars(self.tree).update(
            methods["tree"],
            is_chunk_cache=lambda: not settings["radix_cache"],
            supports_swa=lambda: False,
            supports_mamba=lambda: False,
            evictable_size=lambda: self.kept,
            all_values_flatten=lambda: Slots.from_text(self.coming[1]),
        )
        self.allocator = SimpleNamespace(
            **methods["allocator"],
            page_size=settings["page_tokens"],
            size=settings["pool_tokens"],
            dtype=DataType("torch.bfloat16", 2),
            available_size=lambda: self.free,
        )
        self.table = SimpleNamespace(**methods["table"], req_to_token=Table(self.requests))
        self.policy = SimpleNamespace(**methods["policy"])
        self.scheduler = SimpleNamespace(
            **methods["scheduler"],
            policy=self.policy,
            tree_cache=self.tree,
            req_to_token_pool=self.table,
            token_to_kv_pool_allocator=self.allocator,
            model_config=SimpleNamespace(
                num_hidden_layers=MODEL["num_hidden_layers"],
                head_dim=MODEL["hidden_size"] // MODEL["num_attention_heads"],
                get_num_kv_heads=lambda ranks: MODEL["num_key_value_heads"] // ranks,
                attention_arch=SimpleNamespace(name="MHA"),
            ),
        )

    def run(self, before: Callable[[int], None], step: Callable[[list[Any]], None]) -> None:
        """Make all calls.

        ``before`` gets the time of every pass that leads to a step, and ``step`` the recorded
        step after it.
        """

        steps = list(self.recording["steps"])
        for entry in self.recording["calls"]:
            is_pass = isinstance(entry, list) and entry[0] == PASS
            if is_pass and entry[3]:
                before(steps[0][0])
            self.play(entry)
            if is_pass and entry[3]:
                step(steps.pop(0))
        assert not steps

    def play(self, entry: Any) -> Any:
        if isinstance(entry, dict):
            return self.change(entry)
        owner, name = entry[0].split(".")
        self.coming = entry
        args, named = self.arguments(entry)
        result = getattr(getattr(self, owner), name)(*args, **named)
        assert self.coming is None, f"nobody made the call {entry[:2]}"
        return result

    def stand_in(self, title: str) -> Callable[..., Any]:
        def method(*args: Any, **named: Any) -> Any:
            entry, self.coming = self.coming, None
            assert entry is not None and entry[0] == title, f"{title} in the place of {entry}"
            assert (args, named) == self.arguments(entry), f"other arguments of {title}"
            for inside in entry[2]:
                self.play(inside)
            return self.result(entry)

        return method

    def arguments(self, entry: list[Any]) -> tuple[tuple, dict[str, Any]]:
        title, told = entry[0], entry[1]
        if title == "tree.match_prefix":
            return (SimpleNamespace(req=told and self.requests[told]),), {}
        if title in ("tree.cache_unfinished_req", "tree.cache_finished_req"):
            named = {key: value for key, value in told.items() if key not in ("req", "args")}
            return (self.requests[told["req"]], *told["args"]), named
        if title == "table.alloc":
            return ([self.requests[name] for name in told],), {}
        if title in ("allocator.free", "allocator.free_segment"):
            return (Slots.from_text(told),), {}
        return ((SimpleNamespace(),) if title == "tree.evict" else ()), {}

    def result(self, entry: list[Any]) -> Any:
        title, told = entry[0], entry[3]
        if title == PASS:
            reqs = told and [self.requests[name] for name in told]
            return SimpleNamespace(batch_to_run=reqs and SimpleNamespace(reqs=reqs))
        if title == "scheduler.get_new_batch_prefill":
            return SimpleNamespace(running_batch=SimpleNamespace(batch_is_full=told))
        return Slots.from_text(told) if isinstance(told, str) else told

    def change(self, states: dict[str, dict[str, Any]]) -> None:
        """Give requests and the pool the state that they had at this moment."""

        for name, state in states.items():
            if name == "pool":
                vars(self).update(state)
                continue
            req = self.requests.setdefault(name, SimpleNamespace(rid=name, slots=Slots()))
            for key, value in state.items():
                if key == "row":
                    req.req_pool_idx = value
                elif key == "slots":
                    req.slots = Slots.from_text(value)
                    req.kv = SimpleNamespace(kv_allocated_len=len(req.slots))
                elif key == "found":
                    req.prefix_indices = Slots.from_text(value)
                elif key == "committed":
                    req.kv_committed_len = value
                elif key == "finished":
                    req.finished_reason = "stop" if value else None
                elif key == "status":
                    req.to_finish = None if value is None else SimpleNamespace(status_code=value)


class Table:
    """The request pool's table of slots: the row of a request holds them in order."""

    def __init__(self, requests: dict[str, Any]) -> None:
        self.requests = requests

    def __getitem__(self, key: tuple[int, slice]) -> Slots:
        row, part = key
        (req,) = (req for req in self.requests.values() if req.req_pool_idx == row)
        return req.slots[part]


class DataType:
    """The type of the cache's elements, as the observer reads it off a torch type."""

    def __init__(self, name: str, itemsize: int) -> None:
        self.name, self.itemsize = name, itemsize

    def __str__(self) -> str:
        return self.name


def load(name: str) -> dict[str, Any]:
    """Return a tracked recording."""

    return json.loads((FIXTURES / f"kv_calls_{name}.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    write(record(sys.argv[1]), Path(sys.argv[2]))
