"""Offline Code Mode comparison: one scripted model, real tools, every mode pair."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator, Callable, Generator, Sequence
from dataclasses import dataclass
from itertools import product, takewhile
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from sake.agent.harness import AgentSession
from sake.agent.tools.types import ToolOutput
from sake.capability.codemode.catalog import McpDirectory
from sake.capability.integrations.mcp_client import McpToolSpec
from sake.capability.integrations.mcp_fs import make_fs_tools
from sake.eval.codemode_report import (
    CodeModeName,
    ContextModeName,
    ModeComparison,
    compare_modes,
    mode_case_id,
)
from sake.eval.models import (
    DeterministicCheck,
    EvalBudget,
    EvalCase,
    EvalReport,
    EvalSuite,
)
from sake.eval.runner import EvalRunner
from sake.provider.client import ProviderClient
from sake.provider.types import (
    ChatCompletionMessageToolCall,
    Choice,
    CompletionResponse,
    CompletionUsage,
    FinishReason,
    Function,
    Message,
    Role,
    StreamEvent,
)
from sake.provider.types.message import PromptTokensDetails
from sake.provider.types.provider_config import ProviderConfig

Call = tuple[str, dict[str, Any]]
Script = Generator[list[Call], list[str], str]

_CODEMODES: tuple[CodeModeName, ...] = ("off", "on", "only")
_CONTEXT_MODES: tuple[ContextModeName, ...] = ("off", "on")
_SHARDS = [f"data/shard-{i:02}.txt" for i in range(12)]
_KEPT_ROW = re.compile(r"order-\d+ status=paid amount=(\d+)")
_REGIONS = [f"region-{i}" for i in range(8)]
_MCP_SERVER = "metrics"
_MCP_LATENCY_S = 0.05


def _shard(index: int) -> str:
    return "\n".join(
        f"order-{index * 100 + row} status={'paid' if row % 4 == 0 else 'void'} "
        f"amount={index + row} memo={'-' * 40}"
        for row in range(40)
    )


_FIXTURES = {path: _shard(i) for i, path in enumerate(_SHARDS)}
_PAID_TOTAL = sum(
    int(amount) for text in _FIXTURES.values() for amount in _KEPT_ROW.findall(text)
)


def _run_code(code: str) -> list[Call]:
    return [("run_code", {"code": code})]


def _aggregate_direct() -> Script:
    (index,) = yield [("read", {"path": "data/index.txt"})]
    paths = re.findall(r"data/shard-\d+\.txt", index)
    shards = yield [("read", {"path": path}) for path in paths]
    total = sum(int(n) for text in shards for n in _KEPT_ROW.findall(text))
    yield [("write", {"path": "total.txt", "content": f"total={total}"})]
    return "done"


def _aggregate_code() -> Script:
    yield _run_code(
        "import asyncio, re\n"
        "index = await tools.read(path='data/index.txt')\n"
        "paths = re.findall(r'data/shard-\\d+\\.txt', index['content'])\n"
        "shards = await asyncio.gather(*(tools.read(path=p) for p in paths))\n"
        "total = 0\n"
        "for shard in shards:\n"
        "    for line in shard['content'].splitlines():\n"
        f"        hit = re.search(r'{_KEPT_ROW.pattern}', line)\n"
        "        if hit:\n"
        "            print(line)\n"
        "            total += int(hit.group(1))\n"
        "await tools.write(path='total.txt', content=f'total={total}')\n"
        "return total"
    )
    return "done"


def _fanout_direct() -> Script:
    bodies = yield [
        (
            "mcp__call",
            {
                "server": _MCP_SERVER,
                "tool": "region_latency",
                "arguments": {"region": region},
            },
        )
        for region in _REGIONS
    ]
    slowest = max((json.loads(body) for body in bodies), key=lambda r: r["p95_ms"])
    yield [("write", {"path": "slowest.txt", "content": slowest["region"]})]
    return "done"


def _fanout_code() -> Script:
    yield _run_code(
        "import asyncio, json\n"
        "hit = (await search_tools('region latency'))[0]\n"
        "calls = [tools.mcp__call(server=hit['server'], tool=hit['tool'],\n"
        f"         arguments={{'region': r}}) for r in {_REGIONS!r}]\n"
        "rows = [json.loads(r['content']) for r in await asyncio.gather(*calls)]\n"
        "slowest = max(rows, key=lambda r: r['p95_ms'])['region']\n"
        "await tools.write(path='slowest.txt', content=slowest)\n"
        "return slowest"
    )
    return "done"


def _single_direct() -> Script:
    yield [("write", {"path": "hello.txt", "content": "hello"})]
    return "done"


def _single_code() -> Script:
    yield _run_code(
        "return (await tools.write(path='hello.txt', content='hello'))['status']"
    )
    return "done"


_APPEND = "echo order-1 >> ledger.txt"


def _recovery_direct() -> Script:
    yield [("bash", {"cmd": _APPEND}), ("read", {"path": "missing.txt"})]
    yield [("write", {"path": "status.txt", "content": "posted"})]
    return "done"


def _recovery_code() -> Script:
    append = f"await tools.bash(cmd={_APPEND!r})\n"
    (failure,) = yield _run_code(
        f"{append}"
        "after = await tools.read(path='missing.txt')\n"
        "if after['status'] != 'ok':\n"
        "    raise RuntimeError('missing.txt is not there')"
    )
    proven = f"bash {_APPEND}: completed" in failure
    yield _run_code(
        f"{'' if proven else append}"
        "await tools.write(path='status.txt', content='posted')"
    )
    return "done"


@dataclass(frozen=True)
class _Scenario:
    prompt: str
    direct: Callable[[], Script]
    code: Callable[[], Script]
    checks: tuple[tuple[str, str], ...]
    fixtures: dict[str, str]


_SCENARIOS = {
    "aggregate": _Scenario(
        prompt="Sum the paid orders over every shard in data/index.txt to total.txt.",
        direct=_aggregate_direct,
        code=_aggregate_code,
        checks=(("total.txt", rf"^total={_PAID_TOTAL}$"),),
        fixtures={**_FIXTURES, "data/index.txt": "\n".join(_SHARDS)},
    ),
    "mcp-fanout": _Scenario(
        prompt="Write the region with the highest p95 latency to slowest.txt.",
        direct=_fanout_direct,
        code=_fanout_code,
        checks=(("slowest.txt", rf"^{_REGIONS[-1]}$"),),
        fixtures={},
    ),
    "single-step": _Scenario(
        prompt="Write hello to hello.txt.",
        direct=_single_direct,
        code=_single_code,
        checks=(("hello.txt", "^hello$"),),
        fixtures={},
    ),
    "recovery": _Scenario(
        prompt="Append order-1 to ledger.txt exactly once, then write status.txt.",
        direct=_recovery_direct,
        code=_recovery_code,
        checks=(("ledger.txt", r"\Aorder-1\n\Z"), ("status.txt", "^posted$")),
        fixtures={},
    ),
}


def codemode_suite() -> EvalSuite:
    """Return every scenario in every Code Mode and Context Mode pair."""
    return EvalSuite(
        name="codemode-comparison",
        cases=[
            EvalCase(
                id=mode_case_id(name, codemode, context_mode),
                prompt=scenario.prompt,
                fixture_files=scenario.fixtures,
                checks=[
                    DeterministicCheck(
                        name=path, kind="regex_match", target=path, expected=pattern
                    )
                    for path, pattern in scenario.checks
                ],
                budget=EvalBudget(max_steps=8, timeout_seconds=60.0),
                tags=[name],
                codemode=codemode,
                context_mode=context_mode,
            )
            for (name, scenario), codemode, context_mode in product(
                _SCENARIOS.items(), _CODEMODES, _CONTEXT_MODES
            )
        ],
    )


class ScriptedModel(ProviderClient):
    """Plays a script and bills about four bytes per token, caching the prefix."""

    def __init__(self, script: Script) -> None:
        super().__init__(ProviderConfig())
        self._script = script
        self._started = False
        self._calls = 0
        self._previous = ""

    async def create_chat_completion(
        self, messages: list[Any], model: str | None = None, **kwargs: Any
    ) -> CompletionResponse:
        """Answer the results of the last tool batch with the script's next step."""
        sent = [m if isinstance(m, dict) else m.model_dump() for m in messages]
        results: list[str] = []
        for message in reversed(sent):
            if message.get("role") != Role.TOOL:
                break
            results.insert(0, str(message.get("content") or ""))
        calls: list[Call] = []
        text: str | None = None
        try:
            calls = self._script.send(results) if self._started else next(self._script)
        except StopIteration as stop:
            text = str(stop.value)
        self._started = True
        prompt = json.dumps([kwargs.get("tools"), sent], default=str)
        shared = takewhile(
            lambda pair: pair[0] == pair[1],
            zip(self._previous, prompt, strict=False),
        )
        cached = sum(1 for _ in shared) // 4
        self._previous = prompt
        return self._response(text, calls, len(prompt) // 4, cached)

    def _response(
        self, text: str | None, calls: list[Call], prompt_tokens: int, cached: int
    ) -> CompletionResponse:
        tool_calls: list[ChatCompletionMessageToolCall] = []
        for name, arguments in calls:
            self._calls += 1
            tool_calls.append(
                ChatCompletionMessageToolCall(
                    id=f"call-{self._calls}",
                    type="function",
                    function=Function(name=name, arguments=json.dumps(arguments)),
                )
            )
        completion_tokens = len(text or json.dumps(calls)) // 4
        return CompletionResponse(
            choices=[
                Choice(
                    message=Message(
                        role=Role.ASSISTANT, content=text, tool_calls=tool_calls or None
                    ),
                    finish_reason=(
                        FinishReason.TOOL_CALLS if calls else FinishReason.STOP
                    ),
                )
            ],
            usage=CompletionUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                prompt_tokens_details=PromptTokensDetails(
                    cached_tokens=cached, cache_write_tokens=prompt_tokens - cached
                ),
            ),
        )

    async def stream_chat_completion(
        self, messages: list[Any], model: str | None = None, **kwargs: Any
    ) -> AsyncIterator[StreamEvent]:
        """Stream the next step as one terminal event."""
        response = await self.create_chat_completion(messages, model, **kwargs)
        yield StreamEvent(type="done", response=response)


class FakeMcpServer:
    """In-process MCP server that records how many calls overlapped."""

    def __init__(self) -> None:
        self.peak_calls = 0
        self._in_flight = 0
        self._specs = [
            McpToolSpec(
                server_name=_MCP_SERVER,
                raw_name=name,
                registered_name=f"mcp__{_MCP_SERVER}__{name}",
                description=description,
                parameters={
                    "type": "object",
                    "properties": {"region": {"type": "string"}},
                    "required": ["region"],
                },
            )
            for name, description in (
                ("region_latency", "Return the p95 latency samples of one region."),
                ("list_alerts", "List the open alerts of one region."),
            )
        ]

    async def _connect(self, _server: str) -> Sequence[McpToolSpec]:
        return self._specs

    async def _call(
        self, _server: str, tool: str, arguments: dict[str, Any]
    ) -> ToolOutput:
        self._in_flight += 1
        self.peak_calls = max(self.peak_calls, self._in_flight)
        try:
            await asyncio.sleep(_MCP_LATENCY_S)
        finally:
            self._in_flight -= 1
        position = _REGIONS.index(arguments["region"])
        body = {
            "tool": tool,
            "region": arguments["region"],
            "p95_ms": 100 + position,
            "samples": [position + n for n in range(300)],
        }
        return ToolOutput(content=json.dumps(body))

    def attach(self, session: AgentSession) -> None:
        """Register the MCP tools and the directory that ``search_tools`` reads."""
        for tool in make_fs_tools(
            prefix="mcp__",
            is_enabled=lambda server: server == _MCP_SERVER,
            connect_server=self._connect,
            call_server=self._call,
            get_projection=lambda: None,
        ):
            session.session.tools.register(tool)
        directory = McpDirectory(tuple(self._specs), (_MCP_SERVER,))
        session.codemode.set_mcp_directory_getter(lambda: directory)  # type: ignore[attr-defined]


class CodemodeComparison(BaseModel):
    """The full eval report of a comparison run and its per-mode rows."""

    model_config = ConfigDict(frozen=True)

    report: EvalReport
    rows: list[ModeComparison]


async def run_codemode_comparison(
    project_root: Path, *, worktrees_root: Path | None = None
) -> CodemodeComparison:
    """Run the suite in worktrees of the git repo at ``project_root``."""
    servers: dict[str, FakeMcpServer] = {}

    def provider_for(case: EvalCase, _trial: int) -> ProviderClient:
        scenario = _SCENARIOS[case.tags[0]]
        return ScriptedModel(
            (scenario.direct if case.codemode == "off" else scenario.code)()
        )

    def attach_server(session: AgentSession, case: EvalCase) -> None:
        servers[case.id] = FakeMcpServer()
        servers[case.id].attach(session)

    runner = EvalRunner(
        project_root=project_root,
        worktrees_root=worktrees_root,
        provider_factory=provider_for,
        session_setup=attach_server,
    )
    report = await runner.run_suite(codemode_suite())
    rows = [
        row.model_copy(update={"mcp_peak_calls": servers[case_id].peak_calls})
        for row in compare_modes(report.trials)
        if (case_id := mode_case_id(row.scenario, row.codemode, row.context_mode))
        in servers
    ]
    return CodemodeComparison(report=report, rows=rows)
