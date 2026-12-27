"""Goal activation, harness adapter activation, deliverables, and Ralph runner."""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner

from sake.agent.harness import Goal
from sake.agent.harness.goals import (
    _apply_goal_event,
    goal_from_tape,
    render_goal_wrapup_context,
)
from sake.agent.harness.run_state import GoalOutcome
from sake.agent.loop import LoopStatus
from sake.agent.runtime.tape import InMemoryTape
from sake.agent.runtime.types import ToolPolicyRequest
from sake.agent.tools.policy import PolicyDecision
from sake.capability.deliverables import (
    capture_workspace_snapshot,
    compute_workspace_changes,
    validate_presentable_file,
)
from sake.capability.harness_adapter import HarnessAgentError, extract_json_object
from sake.capability.ralph import (
    RalphConfig,
    RalphRoundReport,
    run_ralph,
)
from sake.cli import app
from sake.host.continuation import ContinuationDecision, decide
from sake.host.state import HostRunStatus
from sake.host.types import HostConfig
from sake.provider.exceptions import BadRequestError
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
from sake.provider.types.provider_config import ProviderConfig
from sake.session import FileTapeStore


def _goal_tape(*events: dict[str, Any]) -> InMemoryTape:
    tape = InMemoryTape()
    for event in events:
        tape.append_event("goal", event)
    return tape


def test_replayed_goal_is_disarmed_and_never_continues() -> None:
    tape = _goal_tape({"action": "set", "objective": "ship it", "gate_kind": "judge"})
    goal = goal_from_tape(tape.entries)

    assert goal is not None and goal.activation == "disarmed"
    assert goal.status == "active"
    result = SimpleNamespace(status=LoopStatus.MAX_STEPS)
    assert decide(result, goal, None, HostConfig()) is ContinuationDecision.COMPLETE


def test_explicit_set_and_resume_arm_goal_but_other_events_keep_it() -> None:
    live = _apply_goal_event(
        None, {"action": "set", "objective": "x", "gate_kind": "judge"}
    )
    assert live is not None and live.activation == "armed"
    replayed = goal_from_tape(
        _goal_tape(
            {"action": "set", "objective": "x", "gate_kind": "judge"},
            {"action": "pause"},
        ).entries
    )
    assert replayed is not None and replayed.activation == "disarmed"
    still_disarmed = _apply_goal_event(replayed, {"action": "react", "react": 1})
    assert still_disarmed is not None and still_disarmed.activation == "disarmed"
    resumed = _apply_goal_event(replayed, {"action": "resume"})
    assert resumed is not None and resumed.activation == "armed"
    running = type("Snap", (), {"status": HostRunStatus.RUNNING, "cycle": 1})()
    decision = decide(
        SimpleNamespace(status=LoopStatus.MAX_STEPS), resumed, running, HostConfig()
    )
    assert decision is ContinuationDecision.CONTINUE_GOAL


def test_goal_without_activation_attribute_defaults_to_armed() -> None:
    class LegacyGoal:
        status = "active"
        gate_kind = "judge"

    running = type("Snap", (), {"status": HostRunStatus.RUNNING, "cycle": 1})()
    assert (
        decide(
            SimpleNamespace(status=LoopStatus.MAX_STEPS),
            LegacyGoal(),
            running,
            HostConfig(),
        )
        is ContinuationDecision.CONTINUE_GOAL
    )
    assert Goal(objective="fresh").activation == "armed"


@pytest.mark.parametrize(
    ("outcome", "tag"),
    [
        (GoalOutcome.MET, "goal_complete"),
        (GoalOutcome.BLOCKED, "goal_blocked"),
        (GoalOutcome.UNVERIFIED, "goal_blocked"),
    ],
)
def test_render_goal_wrapup_context(outcome: GoalOutcome, tag: str) -> None:
    text = render_goal_wrapup_context(
        Goal(objective="pass tests"), outcome, "  pytest: 3 passed  "
    )
    assert text.startswith(f"<{tag}>") and text.endswith(f"</{tag}>")
    assert '"pass tests"' in text
    assert outcome.value in text
    assert "pytest: 3 passed" in text
    assert "Do not call any more tools" in text
    empty = render_goal_wrapup_context(Goal(objective="x"), outcome, "")
    assert "(none recorded)" in empty


class ScriptedProvider:
    def __init__(self, responses: list[CompletionResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[list[Message]] = []
        self.config = ProviderConfig()

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}

    async def create_chat_completion(
        self, messages: list[Message], **_kwargs: Any
    ) -> CompletionResponse:
        self.calls.append(messages)
        return self._responses.pop(0)

    async def stream_chat_completion(
        self, *_args: Any, **_kwargs: Any
    ) -> AsyncIterator[StreamEvent]:
        raise AssertionError("streaming disabled in scripted provider")
        yield  # pragma: no cover


def _resp(
    content: str | None = None, *, call: tuple[str, str] | None = None
) -> CompletionResponse:
    tool_calls = (
        [
            ChatCompletionMessageToolCall(
                id="call",
                type="function",
                function=Function(name=call[0], arguments=call[1]),
            )
        ]
        if call
        else None
    )
    return CompletionResponse(
        id="resp",
        model="fake-model",
        choices=[
            Choice(
                index=0,
                message=Message(
                    role=Role.ASSISTANT, content=content, tool_calls=tool_calls
                ),
                finish_reason=(
                    FinishReason.TOOL_CALLS if tool_calls else FinishReason.STOP
                ),
            )
        ],
        usage=CompletionUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )


def _write(path: str, content: str) -> tuple[str, str]:
    return "write", json.dumps({"path": path, "content": content})


def _init_repo(path: Path) -> None:
    for args in (
        ["init"],
        ["config", "user.email", "test@example.com"],
        ["config", "user.name", "Test"],
    ):
        subprocess.run(["git", *args], cwd=path, check=True, capture_output=True)
    (path / ".gitignore").write_text(".sake/\n__pycache__/\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=path, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "chore: initial"],
        cwd=path,
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "branch", "-M", "main"], cwd=path, check=True)


def _git(path: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=path, check=True, capture_output=True, text=True
    ).stdout.strip()


def _run_cli(
    args: list[str], home: Path, provider: ScriptedProvider, monkeypatch
) -> Any:
    monkeypatch.setenv("SAKE_HOME", str(home))
    monkeypatch.setattr("sake.cli_harness_run.current_client", lambda: provider)
    result = CliRunner().invoke(app, ["harness", *args])
    assert result.exit_code == 0, result.output
    return json.loads(result.output.strip().splitlines()[-1])


def test_harness_run_end_to_end_plan_edit_verify_commit(
    tmp_path: Path, monkeypatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    (repo / "check.py").write_text(
        "import calc\nassert calc.add(2, 3) == 5\n", encoding="utf-8"
    )
    _git(repo, "add", "check.py")
    _git(repo, "commit", "-m", "test: add check")
    plan = '{"summary": "add calc", "expected_paths": ["calc.py"], "verification": []}'
    provider = ScriptedProvider(
        [
            _resp(f"Plan:\n```json\n{plan}\n```"),
            _resp(call=_write("calc.py", "def add(a, b):\n    return a + b\n")),
            _resp("wrote calc.py"),
        ]
    )

    report = _run_cli(
        [
            "run",
            "Fix addition",
            "--verify",
            "python3 check.py",
            "--no-push",
            "--repo-root",
            str(repo),
        ],
        tmp_path / "home",
        provider,
        monkeypatch,
    )

    assert report["status"] == "committed"
    assert [check["passed"] for check in report["verification"]] == [True]
    assert report["commit_sha"] == _git(repo, "rev-parse", "HEAD")
    assert _git(repo, "show", "--name-only", "--pretty=format:", "HEAD") == "calc.py"
    assert "read-only" in provider.calls[0][-1].content
    assert "never run git commit" in provider.calls[1][-1].content
    assert not provider._responses


def test_harness_run_repairs_failing_verification_then_commits(
    tmp_path: Path, monkeypatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    (repo / "check.py").write_text(
        "import calc\nassert calc.add(2, 3) == 5\n", encoding="utf-8"
    )
    _git(repo, "add", "check.py")
    _git(repo, "commit", "-m", "test: add check")
    plan = '{"summary": "add calc", "expected_paths": ["calc.py"], "verification": []}'
    fix = (
        "edit",
        json.dumps(
            {"path": "calc.py", "old": "return a - b + 0", "new": "return a + b"}
        ),
    )
    provider = ScriptedProvider(
        [
            _resp(f"Plan:\n```json\n{plan}\n```"),
            _resp(call=_write("calc.py", "def add(a, b):\n    return a - b + 0\n")),
            _resp("wrote calc.py"),
            _resp(call=fix),
            _resp("flipped the sign"),
        ]
    )

    report = _run_cli(
        [
            "run",
            "Fix addition",
            "--verify",
            "python3 check.py",
            "--no-push",
            "--repo-root",
            str(repo),
        ],
        tmp_path / "home",
        provider,
        monkeypatch,
    )

    assert report["status"] == "committed"
    assert [check["passed"] for check in report["verification"]] == [False, True]
    assert "Failing verification command" in provider.calls[3][-1].content
    assert "return a + b" in (repo / "calc.py").read_text(encoding="utf-8")
    assert report["commit_sha"] == _git(repo, "rev-parse", "HEAD")
    assert _git(repo, "show", "--name-only", "--pretty=format:", "HEAD") == "calc.py"
    assert not provider._responses


async def test_adapter_routes_injected_policy_and_upgrades_fix_writes(
    tmp_path: Path, monkeypatch
) -> None:
    from sake.capability.harness_adapter import AgentSessionHarnessAdapter
    from sake.capability.policy import policy_for_phase
    from sake.capability.workflow import (
        HarnessPhase,
        HarnessRunConfig,
        HarnessRunState,
        VerificationResult,
    )

    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    config = HarnessRunConfig(goal="g", repo_root=tmp_path, verify_commands=["true"])
    state = HarnessRunState(
        run_id="r",
        phase=HarnessPhase.EXECUTION,
        branch="main",
        initial_status=[],
        protected_paths=set(),
    )
    failed = VerificationResult(
        command="true",
        exit_code=1,
        stdout_tail="",
        stderr_tail="boom",
        duration_ms=1,
        passed=False,
    )
    seen: list[str] = []

    def spy(request: ToolPolicyRequest) -> PolicyDecision:
        seen.append(request.tool_name)
        return PolicyDecision(allowed=True, reason="spy")

    read_only = policy_for_phase(HarnessPhase.VERIFICATION, repo_root=tmp_path)

    def verification_policy(request: ToolPolicyRequest) -> PolicyDecision:
        seen.append(request.tool_name)
        return read_only(request)

    await AgentSessionHarnessAdapter(
        provider=ScriptedProvider([_resp(call=_write("out.txt", "x")), _resp("done")])  # type: ignore[arg-type]
    ).execute(config, state, spy)
    await AgentSessionHarnessAdapter(
        provider=ScriptedProvider([_resp(call=_write("fixed.txt", "y")), _resp("done")])  # type: ignore[arg-type]
    ).fix(config, state, failed, verification_policy)

    assert seen == ["write", "write"]
    assert (tmp_path / "out.txt").read_text(encoding="utf-8") == "x"
    assert (tmp_path / "fixed.txt").read_text(encoding="utf-8") == "y"


def test_harness_run_without_provider_exits_with_clear_error(
    tmp_path: Path, monkeypatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))

    def _no_model() -> None:
        raise RuntimeError("No model selected; run /login then /switch first")

    monkeypatch.setattr("sake.cli_harness_run.current_client", _no_model)
    result = CliRunner().invoke(
        app, ["harness", "run", "do work", "--repo-root", str(repo)]
    )

    assert result.exit_code == 1
    assert "No model selected" in result.output


def test_harness_run_dry_run_needs_no_provider(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    result = CliRunner().invoke(
        app, ["harness", "run", "plan", "--dry-run", "--repo-root", str(repo)]
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["status"] == "dry_run"


async def test_adapter_plan_falls_back_to_text_and_raises_on_loop_failure(
    tmp_path: Path, monkeypatch
) -> None:
    from sake.capability.harness_adapter import AgentSessionHarnessAdapter
    from sake.capability.policy import policy_for_phase
    from sake.capability.workflow import HarnessPhase, HarnessRunConfig, HarnessRunState

    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    config = HarnessRunConfig(goal="g", repo_root=tmp_path)
    state = HarnessRunState(
        run_id="r",
        phase=HarnessPhase.PLANNING,
        branch="main",
        initial_status=[],
        protected_paths=set(),
    )
    policy = policy_for_phase(HarnessPhase.PLANNING, repo_root=tmp_path)
    plain = await AgentSessionHarnessAdapter(
        provider=ScriptedProvider([_resp("just prose")])  # type: ignore[arg-type]
    ).plan(config, state, policy)
    assert plain.summary == "just prose"
    bad = await AgentSessionHarnessAdapter(
        provider=ScriptedProvider([_resp('{"summary": 5}')])  # type: ignore[arg-type]
    ).plan(config, state, policy)
    assert bad.summary == '{"summary": 5}'
    failing = ScriptedProvider([])

    async def _explode(messages: list[Message], **_kwargs: Any) -> CompletionResponse:
        raise BadRequestError("bad request")

    failing.create_chat_completion = _explode  # type: ignore[method-assign]
    with pytest.raises(HarnessAgentError):
        await AgentSessionHarnessAdapter(
            provider=failing,  # type: ignore[arg-type]
        ).plan(config, state, policy)


def test_extract_json_object_returns_last_balanced_object() -> None:
    text = 'noise {"a": {"b": 1}} tail {"status": "complete"} end'
    assert extract_json_object(text) == {"status": "complete"}
    assert extract_json_object("no json here }") is None
    assert extract_json_object("[1, 2]") is None


def test_ralph_report_schema_and_size_limit() -> None:
    base = {"round_index": 1, "summary": "s"}
    assert (
        RalphRoundReport(**base, status="continue", next_steps=["x"]).status
        == "continue"
    )
    complete = {"status": "complete", "evidence": ["e"]}
    blocked = {"status": "blocked", "blocker": "no creds"}
    assert RalphRoundReport(**base, **complete).status == "complete"
    assert RalphRoundReport(**base, **blocked).blocker == "no creds"
    with pytest.raises(ValueError, match="next_steps"):
        RalphRoundReport(**base, status="continue")
    with pytest.raises(ValueError, match="evidence"):
        RalphRoundReport(**base, status="complete")
    with pytest.raises(ValueError, match="next_steps"):
        RalphRoundReport(**base, status="complete", evidence=["e"], next_steps=["x"])
    with pytest.raises(ValueError, match="blocker"):
        RalphRoundReport(**base, status="blocked")
    with pytest.raises(ValueError, match="characters"):
        RalphRoundReport(**base, status="blocked", blocker="b" * 16_384)
    with pytest.raises(ValueError):
        RalphRoundReport(**base, status="finished", blocker="b")


def _report(status: str, **extra: Any) -> str:
    return "worked\n" + json.dumps({"status": status, "summary": "round", **extra})


async def test_run_ralph_passes_only_bounded_reports_across_rounds(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / ".." / "ralph-home"))
    _init_repo(tmp_path)
    seen_tools: list[str] = []

    def policy(request: ToolPolicyRequest) -> PolicyDecision:
        seen_tools.append(request.tool_name)
        return PolicyDecision(allowed=True, reason="test")

    provider = ScriptedProvider(
        [
            _resp(call=_write("notes.md", "SECRET_ROUND_ONE_DETAIL\n")),
            _resp(_report("continue", next_steps=["append round two"])),
            _resp(call=_write("notes.md", "round one\nround two\n")),
            _resp(_report("complete", evidence=["notes.md has both rounds"])),
        ]
    )

    result = await run_ralph(
        RalphConfig(objective="write notes", workspace=tmp_path, max_rounds=5),
        provider=provider,  # type: ignore[arg-type]
        policy=policy,
    )

    assert result.status == "complete" and result.rounds_run == 2
    assert [report.status for report in result.reports] == ["continue", "complete"]
    assert result.final_report is result.reports[-1]
    assert seen_tools == ["write", "write"]
    round_two_prompt = provider.calls[2][-1].content
    assert len(provider.calls[2]) == 2
    assert "append round two" in round_two_prompt
    assert "SECRET_ROUND_ONE_DETAIL" not in json.dumps(
        [m.model_dump() for m in provider.calls[2]], default=str
    )
    changes = result.workspace_changes
    assert changes is not None
    assert changes.total_files == 1 and changes.files[0].path == "notes.md"
    assert changes.total_insertions >= 1


async def test_run_ralph_blocked_invalid_report_failing_verify_and_round_limit(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / ".." / "ralph-home-b"))
    _init_repo(tmp_path)
    common = {"objective": "o", "workspace": tmp_path, "max_rounds": 2}

    invalid = await run_ralph(
        RalphConfig(**common),  # type: ignore[arg-type]
        provider=ScriptedProvider([_resp("I could not produce a report")]),  # type: ignore[arg-type]
    )
    assert invalid.status == "blocked"
    assert invalid.final_report is not None
    assert invalid.final_report.blocker == "round ended without a valid round report"

    mismatch = await run_ralph(
        RalphConfig(**common, verify_commands=["false"]),  # type: ignore[arg-type]
        provider=ScriptedProvider([_resp("no json")]),  # type: ignore[arg-type]
    )
    assert any("exit=1 failed" in line for line in mismatch.final_report.evidence)

    downgrade = await run_ralph(
        RalphConfig(**common, verify_commands=["false"]),  # type: ignore[arg-type]
        provider=ScriptedProvider(
            [_resp(_report("complete", evidence=["claimed"])), _resp("no json")]
        ),  # type: ignore[arg-type]
    )
    assert downgrade.status == "blocked"
    assert downgrade.reports[0].status == "continue"
    assert downgrade.reports[0].next_steps[0].startswith("fix failing verification")

    limited = await run_ralph(
        RalphConfig(**{**common, "max_rounds": 1, "verify_commands": ["true"]}),  # type: ignore[arg-type]
        provider=ScriptedProvider([_resp(_report("continue", next_steps=["more"]))]),  # type: ignore[arg-type]
    )
    assert limited.status == "round_limit" and limited.rounds_run == 1
    assert any("exit=0 passed" in line for line in limited.final_report.evidence)

    outside_git = await run_ralph(
        RalphConfig(objective="o", workspace=tmp_path / "plain", max_rounds=0),
        provider=ScriptedProvider([]),  # type: ignore[arg-type]
    )
    assert outside_git.status == "round_limit"
    assert outside_git.final_report is None and outside_git.workspace_changes is None


async def test_run_round_closes_second_controller_when_first_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake.capability.ralph import _run_round

    closed: list[str] = []

    class _Bad:
        async def aclose(self) -> None:
            raise RuntimeError("codemode close failed")

    class _Good:
        async def aclose(self) -> None:
            closed.append("context_mode")

    async def _submit(_prompt: str) -> SimpleNamespace:
        return SimpleNamespace(assistant_text="round text")

    fake_session = SimpleNamespace(
        loop_config=SimpleNamespace(
            model_copy=lambda **_kw: SimpleNamespace(stream=False)
        ),
        submit_user=_submit,
        codemode=_Bad(),
        context_mode=_Good(),
    )
    monkeypatch.setattr(
        "sake.capability.ralph.build_coding_runtime",
        lambda _spec: fake_session,
    )
    config = RalphConfig(objective="o", workspace=tmp_path)
    text = await _run_round(config, None, None, None, "prompt")  # type: ignore[arg-type]
    assert text == "round text"
    assert closed == ["context_mode"]


async def test_compute_workspace_changes_summarizes_and_degrades(
    tmp_path: Path,
) -> None:
    _init_repo(tmp_path)
    base = await capture_workspace_snapshot(tmp_path)
    assert base and len(base) == 40
    (tmp_path / ".gitignore").write_text(
        ".sake/\n__pycache__/\nextra\n", encoding="utf-8"
    )
    (tmp_path / "new.txt").write_text("a\nb\n", encoding="utf-8")

    changes = await compute_workspace_changes(tmp_path, base_sha=base)
    by_path = {item.path: item for item in changes.files}
    assert changes.base_tree_sha == base
    assert changes.total_files == 2
    assert (
        by_path[".gitignore"].insertions == 1 and by_path[".gitignore"].deletions == 0
    )
    assert by_path["new.txt"].status == "??" and by_path["new.txt"].insertions == 2
    assert by_path["new.txt"].byte_size == 4
    assert changes.total_insertions == 3 and changes.total_deletions == 0
    assert changes.truncated is False and changes.timed_out is False

    dirty_snapshot = await capture_workspace_snapshot(tmp_path)
    assert dirty_snapshot != base

    tiny = await compute_workspace_changes(tmp_path, base_sha=base, max_diff_bytes=5)
    assert tiny.truncated is True and len(tiny.diff_preview) == 5

    timed_out = await compute_workspace_changes(tmp_path, timeout_seconds=0)
    assert timed_out.timed_out is True and timed_out.files == []


async def test_workspace_helpers_outside_git_return_safe_defaults(
    tmp_path: Path,
) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    assert await capture_workspace_snapshot(plain) is None
    changes = await compute_workspace_changes(plain)
    assert changes.total_files == 0 and changes.diff_preview == ""


async def test_validate_presentable_file_rejects_escapes_and_non_files(
    tmp_path: Path,
) -> None:
    (tmp_path / "doc.md").write_text("hello\n", encoding="utf-8")
    (tmp_path / "dir").mkdir()
    outside = tmp_path.parent / "outside.txt"
    outside.write_text("secret", encoding="utf-8")

    artifact = await validate_presentable_file(tmp_path, "dir/../doc.md")
    assert artifact.path == "doc.md"
    assert artifact.byte_size == 6 and artifact.title is None
    assert artifact.sha256_prefix == hashlib.sha256(b"hello\n").hexdigest()[:12]

    (tmp_path / "link").symlink_to(outside)
    for bad in ("../outside.txt", outside, "link", "dir", "missing.txt", "."):
        with pytest.raises(ValueError):
            await validate_presentable_file(tmp_path, bad)


def test_new_modules_stay_within_size_and_upward_import_free() -> None:
    import ast

    root = Path(__file__).resolve().parents[1] / "src" / "sake" / "capability"
    for filename, ceiling in (
        ("deliverables.py", 200),
        ("harness_adapter.py", 220),
        ("ralph.py", 250),
    ):
        text = (root / filename).read_text(encoding="utf-8")
        assert len(text.splitlines()) <= ceiling
        for node in ast.walk(ast.parse(text)):
            names = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else (
                    [node.module]
                    if isinstance(node, ast.ImportFrom) and node.module
                    else []
                )
            )
            for name in names:
                assert not name.startswith(
                    ("sake.host", "sake.swarm", "sake.app", "sake.server", "sake.eval")
                ), f"{filename} imports {name}"


def test_goal_survives_file_replay_as_disarmed(tmp_path: Path) -> None:
    store = FileTapeStore(tmp_path / "sessions")
    record = store.create(cwd=tmp_path)
    record.tape.append_event(
        "goal", {"action": "set", "objective": "x", "gate_kind": "judge"}
    )
    loaded = store.load(record.meta.id)
    goal = goal_from_tape(loaded.tape.entries)
    assert goal is not None and goal.activation == "disarmed"
