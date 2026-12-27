import subprocess
import threading
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

from sake.agent.harness.run_flow import submit_user
from sake.agent.harness.run_state import RunState
from sake.agent.loop.types import LoopResult, LoopStatus
from sake.agent.memory import MemoryEntry
from sake.agent.runtime.tape import InMemoryTape, TapeEntryKind
from sake.agent.runtime.types import ToolPolicyCallback, ToolPolicyRequest
from sake.agent.tools import ToolPermission, ToolSideEffect
from sake.capability import HarnessPlan, HarnessRunConfig, run_harness
from sake.capability.git import parse_status_paths
from sake.capability.policy import policy_for_phase
from sake.capability.pr import DraftPullRequest, GhPrAdapter
from sake.capability.tools import BashInput, WriteInput
from sake.capability.workflow import (
    HarnessPhase,
    HarnessRunState,
    UnsupportedExecutionError,
    VerificationResult,
)


class FakeHarnessAgent:
    def __init__(
        self,
        write_path: Path | None = None,
        write_files: dict[Path, str] | None = None,
    ) -> None:
        self.write_files = dict(write_files or {})
        if write_path is not None:
            self.write_files[write_path] = "changed"
        self.executed = False
        self.fix_attempts = 0

    async def plan(
        self,
        config: HarnessRunConfig,
        state: HarnessRunState,
        policy: ToolPolicyCallback,
    ) -> HarnessPlan:
        return HarnessPlan(summary="fake plan", verification=config.verify_commands)

    async def execute(
        self,
        config: HarnessRunConfig,
        state: HarnessRunState,
        policy: ToolPolicyCallback,
    ) -> None:
        self.executed = True
        for path, content in self.write_files.items():
            path.write_text(content, encoding="utf-8")

    async def fix(
        self,
        config: HarnessRunConfig,
        state: HarnessRunState,
        verification: VerificationResult,
        policy: ToolPolicyCallback,
    ) -> None:
        self.fix_attempts += 1


@pytest.mark.asyncio
async def test_dry_run_performs_no_writes(tmp_path) -> None:
    _init_repo(tmp_path)
    target = tmp_path / "created.txt"
    agent = FakeHarnessAgent(write_path=target)

    result = await run_harness(
        HarnessRunConfig(goal="Add a file", repo_root=tmp_path, dry_run=True),
        agent,
    )

    assert result.status == "dry_run"
    assert agent.executed is False
    assert not target.exists()
    assert not (tmp_path / ".sake").exists()


@pytest.mark.asyncio
async def test_dry_run_leaves_branch_and_run_log_untouched(tmp_path) -> None:
    _init_repo(tmp_path)

    result = await run_harness(
        HarnessRunConfig(
            goal="Plan only",
            repo_root=tmp_path,
            branch="task/dry-run",
            dry_run=True,
        )
    )

    assert result.status == "dry_run"
    assert result.branch == "task/dry-run"
    assert _git(tmp_path, "branch", "--show-current") == "main"
    assert _git(tmp_path, "branch", "--list", "task/dry-run") == ""
    assert not (tmp_path / ".sake" / "runs").exists()


@pytest.mark.asyncio
async def test_dry_run_without_execution_adapter_still_plans(tmp_path) -> None:
    _init_repo(tmp_path)

    result = await run_harness(
        HarnessRunConfig(
            goal="Inspect the repository", repo_root=tmp_path, dry_run=True
        )
    )

    assert result.status == "dry_run"
    assert result.verification == []


@pytest.mark.asyncio
async def test_git_status_runs_off_event_loop(tmp_path, monkeypatch) -> None:
    _init_repo(tmp_path)
    threads: list[int] = []
    real_run = subprocess.run

    def recording_run(*args, **kwargs):
        threads.append(threading.get_ident())
        return real_run(*args, **kwargs)

    monkeypatch.setattr("sake.capability.git.subprocess.run", recording_run)
    main_thread = threading.get_ident()

    await run_harness(
        HarnessRunConfig(goal="Plan only", repo_root=tmp_path, dry_run=True)
    )

    assert threads
    assert main_thread not in threads


@pytest.mark.asyncio
async def test_gh_pr_adapter_runs_gh_off_event_loop(tmp_path, monkeypatch) -> None:
    threads: list[int] = []

    def fake_run(*args, **kwargs):
        threads.append(threading.get_ident())
        return SimpleNamespace(
            returncode=0, stdout="https://example.test/pr/2\n", stderr=""
        )

    monkeypatch.setattr("sake.capability.pr.subprocess.run", fake_run)
    main_thread = threading.get_ident()

    result = await GhPrAdapter().create_draft_pr(
        repo_root=tmp_path,
        title="title",
        body="body",
        base="main",
        head="feature",
    )

    assert threads
    assert main_thread not in threads
    assert result.url == "https://example.test/pr/2"
    assert result.draft is True


@pytest.mark.asyncio
async def test_non_ascii_untracked_path_is_committed(tmp_path) -> None:
    _init_repo(tmp_path)
    target = tmp_path / "文档.md"
    agent = FakeHarnessAgent(write_path=target)

    result = await run_harness(
        HarnessRunConfig(
            goal="Add unicode documentation",
            repo_root=tmp_path,
            verify_commands=['python -c "print(1)"'],
            no_push=True,
        ),
        agent,
    )

    committed = _git(
        tmp_path,
        "-c",
        "core.quotePath=false",
        "show",
        "--name-only",
        "--pretty=format:",
        "HEAD",
    ).splitlines()

    assert result.status == "committed"
    assert committed == ["文档.md"]


@pytest.mark.asyncio
async def test_missing_execution_adapter_rejects_before_side_effects(tmp_path) -> None:
    _init_repo(tmp_path)
    initial_head = _git(tmp_path, "rev-parse", "HEAD")

    with pytest.raises(UnsupportedExecutionError, match="execution adapter"):
        await run_harness(
            HarnessRunConfig(
                goal="Create requested.txt",
                repo_root=tmp_path,
                branch="task/unsupported",
                verify_commands=[
                    'python -c "from pathlib import Path; '
                    "Path('verified.txt').write_text('ran')\""
                ],
            )
        )

    assert _git(tmp_path, "branch", "--show-current") == "main"
    assert _git(tmp_path, "branch", "--list", "task/unsupported") == ""
    assert _git(tmp_path, "rev-parse", "HEAD") == initial_head
    assert not (tmp_path / "requested.txt").exists()
    assert not (tmp_path / "verified.txt").exists()
    assert not (tmp_path / ".sake").exists()


@pytest.mark.asyncio
async def test_eval_single_file_bug_fix_passes_behavioral_regression(tmp_path) -> None:
    _init_repo(tmp_path)
    target = tmp_path / "calc.py"
    target.write_text(
        "def add(left, right):\n    return left - right\n", encoding="utf-8"
    )
    _git(tmp_path, "add", "calc.py")
    _git(tmp_path, "commit", "-m", "test: add buggy calculator")
    agent = FakeHarnessAgent(
        write_files={
            target: "def add(left, right):\n    return left + right\n",
        }
    )

    result = await run_harness(
        HarnessRunConfig(
            goal="Fix addition",
            repo_root=tmp_path,
            verify_commands=['python -B -c "import calc; assert calc.add(2, 3) == 5"'],
            no_push=True,
        ),
        agent,
    )

    assert result.status == "committed"
    assert all(check.passed for check in result.verification)
    assert _git(tmp_path, "show", "--name-only", "--pretty=format:", "HEAD") == (
        "calc.py"
    )


@pytest.mark.asyncio
async def test_eval_multi_file_change_passes_contract_and_regression(tmp_path) -> None:
    _init_repo(tmp_path)
    agent = FakeHarnessAgent(
        write_files={
            tmp_path / "api.py": 'def contract():\n    return "v2"\n',
            tmp_path / "consumer.py": (
                "from api import contract\n\ndef run():\n    return contract()\n"
            ),
        }
    )

    result = await run_harness(
        HarnessRunConfig(
            goal="Update API contract and consumer",
            repo_root=tmp_path,
            verify_commands=[
                "python -B -c \"import api; assert api.contract() == 'v2'\"",
                "python -B -c \"import consumer; assert consumer.run() == 'v2'\"",
            ],
            no_push=True,
        ),
        agent,
    )

    committed = _git(
        tmp_path, "show", "--name-only", "--pretty=format:", "HEAD"
    ).splitlines()
    assert result.status == "committed"
    assert all(check.passed for check in result.verification)
    assert committed == ["api.py", "consumer.py"]


@pytest.mark.asyncio
async def test_missing_verification_stops_before_commit(tmp_path) -> None:
    _init_repo(tmp_path)
    agent = FakeHarnessAgent(write_path=tmp_path / "created.txt")

    result = await run_harness(
        HarnessRunConfig(goal="Add a file", repo_root=tmp_path),
        agent,
    )

    assert result.status == "unverified"
    assert result.commit_sha is None
    assert agent.executed is True


@pytest.mark.asyncio
async def test_failing_verification_uses_bounded_fix_attempts(tmp_path) -> None:
    _init_repo(tmp_path)
    agent = FakeHarnessAgent()

    result = await run_harness(
        HarnessRunConfig(
            goal="Run failing verification",
            repo_root=tmp_path,
            verify_commands=['python -c "import sys; sys.exit(1)"'],
            max_fix_attempts=2,
        ),
        agent,
    )

    assert result.status == "verification_failed"
    assert agent.fix_attempts == 2
    assert result.commit_sha is None


def test_policy_denies_writes_during_planning(tmp_path) -> None:
    decision = policy_for_phase(
        HarnessPhase.PLANNING,
        repo_root=tmp_path,
    )(
        ToolPolicyRequest(
            tool_name="write",
            permission=ToolPermission.WRITE_WORKSPACE,
            side_effect=ToolSideEffect.WRITE,
            arguments=WriteInput(path="x.txt", content="x"),
            workspace=tmp_path,
        ),
    )

    assert decision.allowed is False
    assert "read-only" in decision.reason


def test_dirty_status_paths_are_protected_during_execution(tmp_path) -> None:
    protected = parse_status_paths([" M existing.txt"])

    decision = policy_for_phase(
        HarnessPhase.EXECUTION,
        repo_root=tmp_path,
        protected_paths=protected,
    )(
        ToolPolicyRequest(
            tool_name="write",
            permission=ToolPermission.WRITE_WORKSPACE,
            side_effect=ToolSideEffect.WRITE,
            arguments=WriteInput(path="existing.txt", content="new"),
            workspace=tmp_path,
        ),
    )

    assert decision.allowed is False
    assert decision.fatal is True


@pytest.mark.asyncio
async def test_commit_includes_only_task_files(tmp_path) -> None:
    _init_repo(tmp_path)
    unrelated = tmp_path / "unrelated.txt"
    unrelated.write_text("pre-existing", encoding="utf-8")
    agent = FakeHarnessAgent(write_path=tmp_path / "task.txt")

    result = await run_harness(
        HarnessRunConfig(
            goal="Add task file",
            repo_root=tmp_path,
            verify_commands=['python -c "print(1)"'],
            no_push=True,
        ),
        agent,
    )

    committed_files = _git(
        tmp_path,
        "show",
        "--name-only",
        "--pretty=format:",
        "HEAD",
    ).splitlines()
    status = _git(tmp_path, "status", "--short")

    assert result.status == "committed"
    assert result.commit_sha is not None
    assert "task.txt" in committed_files
    assert "unrelated.txt" not in committed_files
    assert "?? unrelated.txt" in status


@pytest.mark.asyncio
async def test_allow_unverified_commits_without_verification(tmp_path) -> None:
    _init_repo(tmp_path)
    agent = FakeHarnessAgent(write_path=tmp_path / "task.txt")

    result = await run_harness(
        HarnessRunConfig(
            goal="Add task file",
            repo_root=tmp_path,
            allow_unverified=True,
            no_push=True,
        ),
        agent,
    )

    assert result.status == "committed"
    assert result.commit_sha == _git(tmp_path, "rev-parse", "HEAD")


@pytest.mark.asyncio
async def test_push_and_pr_adapter_receives_expected_payload(tmp_path) -> None:
    _init_repo(tmp_path)
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", remote], check=True, capture_output=True)
    subprocess.run(
        ["git", "remote", "add", "origin", str(remote)],
        cwd=tmp_path,
        check=True,
    )
    agent = FakeHarnessAgent(write_path=tmp_path / "task.txt")
    adapter = FakePrAdapter()

    result = await run_harness(
        HarnessRunConfig(
            goal="Add task file",
            repo_root=tmp_path,
            base_branch="main",
            branch="task/harness",
            verify_commands=['python -c "print(1)"'],
        ),
        agent,
        pr_adapter=adapter,
    )

    assert result.status == "pr_created"
    assert result.pushed is True
    assert result.pr_url == "https://example.test/pr/1"
    assert adapter.calls[0]["base"] == "main"
    assert adapter.calls[0]["head"] == "task/harness"
    assert "Add task file" in adapter.calls[0]["body"]
    assert _git(tmp_path, "ls-remote", "--heads", "origin", "task/harness")


@pytest.mark.asyncio
async def test_policy_passed_to_execute_denies_write_during_planning(tmp_path) -> None:
    """Agent receives a PLANNING policy; a write request must be DENIED."""
    received_decision: list[object] = []

    class PolicyCheckAgent:
        async def plan(
            self,
            config: HarnessRunConfig,
            state: HarnessRunState,
            policy: ToolPolicyCallback,
        ) -> HarnessPlan:
            # Simulate agent probing policy before touching a file.
            decision = policy(
                ToolPolicyRequest(
                    tool_name="write",
                    permission=ToolPermission.WRITE_WORKSPACE,
                    side_effect=ToolSideEffect.WRITE,
                    arguments=WriteInput(path="output.txt", content="hi"),
                    workspace=tmp_path,
                )
            )
            received_decision.append(decision)
            return HarnessPlan(summary="policy-check plan", verification=[])

        async def execute(
            self,
            config: HarnessRunConfig,
            state: HarnessRunState,
            policy: ToolPolicyCallback,
        ) -> None:
            return None

        async def fix(
            self,
            config: HarnessRunConfig,
            state: HarnessRunState,
            verification: VerificationResult,
            policy: ToolPolicyCallback,
        ) -> None:
            return None

    _init_repo(tmp_path)
    await run_harness(
        HarnessRunConfig(goal="test policy", repo_root=tmp_path, dry_run=True),
        PolicyCheckAgent(),  # type: ignore[arg-type]
    )

    assert len(received_decision) == 1
    decision = received_decision[0]
    assert decision.allowed is False  # type: ignore[union-attr]
    assert "read-only" in decision.reason  # type: ignore[union-attr]


def test_shell_policy_regression_chaining_vs_backgrounding(tmp_path) -> None:
    """Regression: && chaining is allowed; lone & backgrounding is denied."""
    policy = policy_for_phase(HarnessPhase.VERIFICATION, repo_root=tmp_path)

    allow_decision = policy(
        ToolPolicyRequest(
            tool_name="bash",
            permission=ToolPermission.RUN_SHELL,
            side_effect=ToolSideEffect.WRITE,
            arguments=BashInput(cmd="pytest && ruff check"),
            workspace=tmp_path,
        )
    )
    deny_decision = policy(
        ToolPolicyRequest(
            tool_name="bash",
            permission=ToolPermission.RUN_SHELL,
            side_effect=ToolSideEffect.WRITE,
            arguments=BashInput(cmd="sleep 1 &"),
            workspace=tmp_path,
        )
    )

    assert allow_decision.allowed is True
    assert deny_decision.allowed is False
    assert "backgrounding" in deny_decision.reason


class FakePrAdapter:
    def __init__(self) -> None:
        self.calls: list[dict[str, str | Path]] = []

    async def create_draft_pr(
        self,
        *,
        repo_root: Path,
        title: str,
        body: str,
        base: str,
        head: str,
    ) -> DraftPullRequest:
        self.calls.append(
            {
                "repo_root": repo_root,
                "title": title,
                "body": body,
                "base": base,
                "head": head,
            },
        )
        return DraftPullRequest(
            url="https://example.test/pr/1",
            title=title,
            body=body,
            base=base,
            head=head,
        )


def _init_repo(path: Path) -> None:
    subprocess.run(["git", "init"], cwd=path, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=path,
        check=True,
    )
    subprocess.run(["git", "config", "user.name", "Test"], cwd=path, check=True)
    (path / ".gitignore").write_text(".sake/\n", encoding="utf-8")
    (path / "README.md").write_text("initial\n", encoding="utf-8")
    subprocess.run(["git", "add", ".gitignore", "README.md"], cwd=path, check=True)
    subprocess.run(["git", "commit", "-m", "chore: initial"], cwd=path, check=True)
    subprocess.run(["git", "branch", "-M", "main"], cwd=path, check=True)


def _git(path: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=path,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


# ---------------------------------------------------------------------------
# submit_user retryable stream-error retry (Task E)
# ---------------------------------------------------------------------------


class _FakeMemoryStore:
    """Memory store fake that records entries it was asked to persist."""

    def __init__(self) -> None:
        self.entries: list[MemoryEntry] = []

    async def record(self, entry: MemoryEntry) -> None:
        self.entries.append(entry)


class _FakeRunFlowHost:
    """Minimal host satisfying the slice of RunFlowHost that submit_user touches."""

    def __init__(
        self,
        results: list[LoopResult],
        *,
        on_run: Callable[[int, InMemoryTape], None] | None = None,
    ) -> None:
        self._results = list(results)
        self._call_count = 0
        self._on_run = on_run
        self.provider = "fake"
        self.session = SimpleNamespace(tape=InMemoryTape())
        self.record = None
        self.memory_store = None
        self.memory_provider = None
        self.run_state = RunState()
        self._rebuild_judge = None
        self._judge = None
        self.rebuild_prompt = None
        self.idle_compactions = 0
        self.threshold_checks = 0

    async def _run_agent_once(self) -> LoopResult:
        index = self._call_count
        self._call_count += 1
        if self._on_run is not None:
            self._on_run(index, self.session.tape)
        return self._results[index]

    async def _retry_after_context_overflow(self, result: LoopResult) -> LoopResult:
        return result

    async def _maybe_preflight_compact(self) -> None:
        pass

    async def _maybe_idle_compact(self) -> None:
        self.idle_compactions += 1

    def _maybe_threshold_checkpoints(self) -> None:
        self.threshold_checks += 1


def _provider_error(error_type: str) -> LoopResult:
    return LoopResult(
        status=LoopStatus.PROVIDER_ERROR,
        steps=[],
        assistant_text="",
        stop_reason="provider_error",
        error=f"fake {error_type}",
        error_type=error_type,
    )


def _success() -> LoopResult:
    return LoopResult(
        status=LoopStatus.COMPLETED,
        steps=[],
        assistant_text="done",
        stop_reason="end_turn",
    )


def _stream_retry_events(tape: InMemoryTape) -> list[dict]:
    return [
        e.payload["data"]
        for e in tape.entries
        if e.kind == "event" and e.payload.get("type") == "run.stream_retry"
    ]


@pytest.mark.asyncio
async def test_submit_user_does_not_rerun_on_retryable_provider_error() -> None:
    host = _FakeRunFlowHost([_provider_error("APIConnectionError")])

    result = await submit_user(host, "hello")  # type: ignore[arg-type]

    assert result.status is LoopStatus.PROVIDER_ERROR
    assert result.error_type == "APIConnectionError"
    assert host._call_count == 1
    assert _stream_retry_events(host.session.tape) == []


@pytest.mark.asyncio
async def test_submit_user_no_retry_for_non_retryable_error() -> None:
    host = _FakeRunFlowHost([_provider_error("AuthError")])

    result = await submit_user(host, "hello")  # type: ignore[arg-type]

    assert result.status is LoopStatus.PROVIDER_ERROR
    assert result.error_type == "AuthError"
    assert host._call_count == 1
    assert _stream_retry_events(host.session.tape) == []


@pytest.mark.asyncio
async def test_submit_user_does_not_rerun_after_context_entries() -> None:
    def append_context(index: int, tape: InMemoryTape) -> None:
        if index == 0:
            tape.append(TapeEntryKind.ASSISTANT, {"content": "partial run"})

    host = _FakeRunFlowHost(
        [_provider_error("RateLimitError"), _success()],
        on_run=append_context,
    )

    result = await submit_user(host, "hello")  # type: ignore[arg-type]

    assert result.status is LoopStatus.PROVIDER_ERROR
    assert result.error_type == "RateLimitError"
    assert host._call_count == 1
    assert _stream_retry_events(host.session.tape) == []


@pytest.mark.asyncio
async def test_submit_user_cancelled_run_skips_post_run_side_effects() -> None:
    """An aborted turn writes no memory and triggers no compaction."""
    cancelled = LoopResult(
        status=LoopStatus.CANCELLED,
        steps=[],
        assistant_text="partial answer",
        stop_reason="cancelled",
        error="cancelled",
        error_type="CancelledError",
    )
    host = _FakeRunFlowHost([cancelled])
    store = _FakeMemoryStore()
    host.memory_store = store

    result = await submit_user(host, "hello")  # type: ignore[arg-type]

    assert result.status is LoopStatus.CANCELLED
    assert store.entries == []
    assert host.idle_compactions == 0
    assert host.threshold_checks == 0


@pytest.mark.asyncio
async def test_submit_user_skips_post_run_when_overflow_is_cancelled() -> None:
    from sake.agent.harness.run_state import GoalOutcome

    cancelled = LoopResult(
        status=LoopStatus.CANCELLED,
        steps=[],
        assistant_text="partial",
        stop_reason="cancelled",
        error="cancelled",
        error_type="CancelledError",
    )
    host = _FakeRunFlowHost([_provider_error("ContextLengthError")])
    host.goal = SimpleNamespace(objective="finish")  # type: ignore[attr-defined]
    store = _FakeMemoryStore()
    host.memory_store = store

    def mark_goal(index: int, tape: InMemoryTape) -> None:
        host.run_state.goal_outcome = GoalOutcome.MET

    host._on_run = mark_goal

    async def overflow(result: LoopResult) -> LoopResult:
        return cancelled

    host._retry_after_context_overflow = overflow  # type: ignore[method-assign]

    result = await submit_user(host, "hello")  # type: ignore[arg-type]

    assert result.status is LoopStatus.CANCELLED
    assert store.entries == []
    assert host.idle_compactions == 0
    assert host.threshold_checks == 0
    assert not any(
        entry.kind == TapeEntryKind.EVENT and entry.payload.get("type") == "goal.wrapup"
        for entry in host.session.tape.entries
    )


@pytest.mark.asyncio
async def test_submit_user_exhausts_stream_retries_without_replaying_partial_text(
    tmp_path: Path,
) -> None:
    from collections.abc import AsyncIterator
    from typing import Any

    from sake.agent.harness.session import AgentSession
    from sake.agent.loop import LoopConfig, RetryConfig
    from sake.agent.runtime.engine import RuntimeSession
    from sake.provider.exceptions import APIConnectionError
    from sake.provider.types import StreamEvent
    from sake.provider.types.provider_config import ProviderConfig
    from sake.session import FileTapeStore

    class DisconnectingProvider:
        def __init__(self) -> None:
            self.calls = 0
            self.config = ProviderConfig()

        async def create_chat_completion(
            self,
            messages: list[Any],
            model: str | None = None,
            **kwargs: Any,
        ) -> Any:
            raise AssertionError("streaming was requested")

        async def stream_chat_completion(
            self,
            messages: list[Any],
            model: str | None = None,
            **kwargs: Any,
        ) -> AsyncIterator[StreamEvent]:
            self.calls += 1
            yield StreamEvent(type="stream_start")
            yield StreamEvent(type="text", delta="abc")
            raise APIConnectionError("connection lost")

        def request_options(self, **kwargs: Any) -> dict[str, Any]:
            return {}

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    store = FileTapeStore(tmp_path / "sessions")
    record = store.create(cwd=workspace, profile="fake", model="fake-model")
    seen: list[StreamEvent] = []
    runtime = RuntimeSession.create(workspace, stream_sinks=[seen.append])
    provider = DisconnectingProvider()
    session = AgentSession(
        workspace=workspace,
        store=store,
        record=record,
        session=runtime,
        provider=provider,  # type: ignore[arg-type]
        model="fake-model",
        loop_config=LoopConfig(
            stream=True,
            provider_retry=RetryConfig(
                max_attempts=3,
                base_delay_seconds=0,
                jitter_seconds=0,
            ),
        ),
    )

    result = await session.submit_user("hello")

    assert result.status is LoopStatus.PROVIDER_ERROR
    assert result.error_class == "transient"
    assert provider.calls == 3
    assert [event.delta for event in seen if event.type == "text"] == ["abc"] * 3
    assert [(m.role, m.content) for m in runtime.tape.provider_messages()] == [
        ("user", "hello"),
    ]


@pytest.mark.asyncio
async def test_submit_user_context_length_error_path_unchanged() -> None:
    """ContextLengthError still routes to _retry_after_context_overflow."""
    host = _FakeRunFlowHost([_provider_error("ContextLengthError"), _success()])
    overflow_called = False

    async def spy(result: LoopResult) -> LoopResult:
        nonlocal overflow_called
        overflow_called = True
        return _success()

    host._retry_after_context_overflow = spy  # type: ignore[method-assign]

    result = await submit_user(host, "hello")  # type: ignore[arg-type]

    assert overflow_called is True
    assert _stream_retry_events(host.session.tape) == []
    assert result.status is LoopStatus.COMPLETED


def test_run_state_not_shared_between_instances() -> None:
    """Each AgentSession gets its own RunState - no shared mutable default."""
    from sake.agent.harness.session import AgentSession

    s1 = AgentSession(
        workspace=Path("/tmp"),
        store=None,
        record=None,
        session=SimpleNamespace(),
    )
    s2 = AgentSession(
        workspace=Path("/tmp"),
        store=None,
        record=None,
        session=SimpleNamespace(),
    )
    s1.run_state.fired_thresholds.add(0.5)
    assert 0.5 not in s2.run_state.fired_thresholds
    assert s1.run_state is not s2.run_state
