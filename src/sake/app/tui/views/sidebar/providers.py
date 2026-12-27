"""Read-only sidebar data providers: tasks, agents, git, files, shell."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from sake.agent.runtime.compaction.extract import extract_files
from sake.agent.tools.types import PathAction
from sake.app.tui.views.sidebar.security import (
    _dec,
    _disambiguate,
    _normalize_rel,
    _numstats,
    _run_git,
    _status_letter,
    read_safe_preview,
    redact_shell_output,
    validate_preview_path,
)
from sake.redact import redact_text

_MENTION_RE = re.compile(r"(^|(?<=\s))@([^\s\"'`()\[\]{}<>]+)", re.MULTILINE)


@dataclass(frozen=True)
class TaskSummary:
    done: int
    total: int
    abandoned: int
    heading: str

    @property
    def label(self) -> str:
        text = f"{self.done}/{self.total} 完成"
        return text + (f" · {self.abandoned} 放弃" if self.abandoned else "")


@dataclass(frozen=True)
class AgentEntry:
    agent_id: str
    name: str
    role: str | None
    status: str
    elapsed_s: float | None
    detail: str = ""


@dataclass(frozen=True)
class ChangeEntry:
    rel_path: str
    status: str
    added: int | None = None
    removed: int | None = None
    orig_path: str | None = None

    @property
    def name(self) -> str:
        return self.rel_path.rsplit("/", 1)[-1]

    @property
    def parent_dir(self) -> str:
        return self.rel_path.rsplit("/", 1)[0] if "/" in self.rel_path else ""


@dataclass(frozen=True)
class GitChanges:
    is_git: bool
    items: tuple[ChangeEntry, ...] = ()
    error: str | None = None


@dataclass(frozen=True)
class DiffResult:
    ok: bool
    content: str = ""
    error: str | None = None


@dataclass(frozen=True)
class FileEntry:
    rel_path: str
    name: str
    parent_dir: str
    disambiguated_label: str


@dataclass(frozen=True)
class ShellEntry:
    shell_id: str
    command: str
    status: str
    exit_code: int | None
    duration_s: float | None
    output: str


@dataclass
class SidebarData:
    tasks: tuple[Any, ...] = ()
    agents: tuple[AgentEntry, ...] = ()
    changes: GitChanges | None = None
    files: tuple[FileEntry, ...] = ()
    shells: tuple[ShellEntry, ...] = ()
    errors: tuple[str, ...] = ()


def summarize_tasks(
    tasks: Any, *, has_prior_turns: bool = False, touched_this_turn: bool = False
) -> TaskSummary:
    unique: dict[str, Any] = {}
    for task in tasks or []:
        task_id = str(getattr(task, "id", ""))
        if task_id:
            unique[task_id] = task
    items = list(unique.values())
    done = sum(1 for t in items if str(getattr(t, "status", "")) == "done")
    abandoned = sum(1 for t in items if str(getattr(t, "status", "")) == "abandoned")
    heading = (
        "Session Tasks"
        if has_prior_turns and not touched_this_turn and items
        else "Tasks"
    )
    return TaskSummary(done, len(items), abandoned, heading)


def _elapsed(started: float | None, finished: float | None) -> float | None:
    if started is None:
        return None
    return max(0.0, (finished if finished is not None else time.monotonic()) - started)


def collect_agents(
    runtime: Any, *, swarm_service: Any = None, session_id: str | None = None
) -> tuple[AgentEntry, ...]:
    entries: dict[str, AgentEntry] = {}
    if runtime is not None:
        for holder in (runtime, getattr(runtime, "session", None)):
            tracker = getattr(holder, "subagent_tree", None)
            snapshots = getattr(tracker, "snapshots", None)
            if callable(snapshots):
                snaps: Any = snapshots()
                for snap in snaps:
                    cid = str(getattr(snap, "child_id", ""))
                    if cid:
                        nm = str(getattr(snap, "name", None) or cid)
                        el = _elapsed(
                            getattr(snap, "started_at", None),
                            getattr(snap, "finished_at", None),
                        )
                        dt = str(getattr(snap, "task", "") or "")[:200]
                        rl, sc = (
                            getattr(snap, "role", None),
                            str(getattr(snap, "status", "running")),
                        )
                        entries[cid] = AgentEntry(cid, nm, rl, sc, el, dt)
                break
    roster = getattr(swarm_service, "roster", None)
    members = getattr(roster, "members", None)
    if callable(members):
        member_list: Any = members()
        for member in member_list:
            name = str(getattr(member, "name", ""))
            owner = str(getattr(member, "owner_session_id", ""))
            if (
                not name
                or name in entries
                or (session_id is not None and owner not in ("", session_id))
            ):
                continue
            changed = getattr(member, "state_changed_at", None)
            # Wall-clock values survive restarts; legacy monotonic values do not.
            el = (
                _elapsed(changed, time.time())
                if isinstance(changed, (int, float)) and changed > 1_000_000_000
                else None
            )
            rl = getattr(member, "role", None)
            entries[name] = AgentEntry(
                name,
                name,
                rl,
                str(getattr(member, "state", "")),
                el,
                str(getattr(member, "stop_reason", "") or ""),
            )
    return tuple(entries.values())


def _strip_prefix(path: str, prefix: str) -> str | None:
    if not prefix:
        return path
    return path[len(prefix) :] if path.startswith(prefix) else None


async def _git_prefix(workspace: Path) -> tuple[str, str | None]:
    try:
        code, out, err = await _run_git(workspace, ("rev-parse", "--show-prefix"))
    except TimeoutError:
        return "", "git timed out"
    except OSError as exc:
        return "", f"git unavailable: {exc}"
    if code != 0:
        return "", _dec(err).strip() or "git prefix unavailable"
    return _dec(out).strip(), None


async def fetch_git_changes(workspace: Path) -> GitChanges:
    workspace = Path(workspace)
    try:
        code, out, err = await _run_git(
            workspace, ("rev-parse", "--is-inside-work-tree")
        )
    except TimeoutError:
        return GitChanges(False, error="git timed out")
    except OSError as exc:
        return GitChanges(False, error=f"git unavailable: {exc}")
    if code != 0 or out.decode().strip() != "true":
        if (workspace / ".git").exists():
            return GitChanges(
                False, error=_dec(err).strip() or "git repository is unavailable"
            )
        return GitChanges(False)
    prefix, prefix_error = await _git_prefix(workspace)
    if prefix_error is not None:
        return GitChanges(True, error=prefix_error)
    try:
        code, out, err = await _run_git(
            workspace, ("status", "--porcelain=v1", "-z", "-uall", "--", ".")
        )
        if code != 0:
            return GitChanges(True, error=_dec(err).strip() or "git status failed")
        flags = ("--no-ext-diff", "--no-textconv", "--no-color")
        _, cached, _ = await _run_git(
            workspace, ("diff", "--cached", "--numstat", "-z", *flags, "--", ".")
        )
        _, plain, _ = await _run_git(
            workspace, ("diff", "--numstat", "-z", *flags, "--", ".")
        )
    except TimeoutError:
        return GitChanges(True, error="git timed out")
    except OSError as exc:
        return GitChanges(True, error=f"git unavailable: {exc}")
    raw_stats = _numstats(cached, plain)
    stats: dict[str, tuple[int | None, int | None]] = {}
    for root_path, counts in raw_stats.items():
        rel = _strip_prefix(root_path, prefix)
        if rel:
            stats[rel] = counts
    raw = [e for e in _dec(out).split("\x00") if e]
    items: list[ChangeEntry] = []
    index = 0
    while index < len(raw):
        entry = raw[index]
        index += 1
        if len(entry) < 4:
            continue
        pair = entry[:2]
        status = _status_letter(entry[0], entry[1])
        path = entry[3:]
        orig = None
        if ("R" in pair or "C" in pair) and index < len(raw):
            orig = raw[index]
            index += 1
        rel = _strip_prefix(path, prefix)
        if not rel:
            continue
        rel_orig = _strip_prefix(orig, prefix) if orig else None
        added, removed = stats.get(rel, (None, None))
        if status == "?":
            added = removed = None
        items.append(ChangeEntry(rel, status, added, removed, rel_orig))
    return GitChanges(True, tuple(items))


async def load_git_diff(
    workspace: Path, rel_path: str, status: str, *, access_roots: Any = None
) -> DiffResult:
    workspace = Path(workspace)
    _, denial = validate_preview_path(workspace, rel_path, access_roots=access_roots)
    if denial is not None:
        return DiffResult(False, error=denial)
    if status == "?":
        result = read_safe_preview(workspace, rel_path, access_roots=access_roots)
        if not result.ok:
            return DiffResult(False, error=result.error)
        return DiffResult(
            True, content="".join(f"+{line}\n" for line in result.content.splitlines())
        )
    prefix, prefix_error = await _git_prefix(workspace)
    if prefix_error is not None:
        return DiffResult(False, error=prefix_error)
    root_path = prefix + rel_path
    spec = f":(literal){rel_path}"
    try:
        flags = ("--no-ext-diff", "--no-textconv", "--no-color")
        code, out, err = await _run_git(workspace, ("diff", "HEAD", *flags, "--", spec))
        if code == 0 and out.strip():
            return DiffResult(True, content=redact_text(_dec(out)))
        if code == 0 and status == "D":
            show_code, show_out, _ = await _run_git(
                workspace, ("show", f"HEAD:{root_path}")
            )
            if show_code == 0:
                text = redact_text(_dec(show_out))
                return DiffResult(
                    True, content="".join(f"-{line}\n" for line in text.splitlines())
                )
        parts = []
        diff_flags = flags
        for args in (
            ("diff", "--cached", *diff_flags, "--", spec),
            ("diff", *diff_flags, "--", spec),
        ):
            extra_code, extra_out, _ = await _run_git(workspace, args)
            if extra_code == 0 and extra_out:
                parts.append(_dec(extra_out))
        if parts:
            return DiffResult(True, content=redact_text("".join(parts)))
        if code != 0:
            return DiffResult(False, error=_dec(err).strip() or "git diff failed")
        return DiffResult(False, error="no diff available")
    except TimeoutError:
        return DiffResult(False, error="git timed out")
    except OSError as exc:
        return DiffResult(False, error=f"git unavailable: {exc}")


def collect_session_files(
    runtime: Any, extra_paths: Any = (), *, workspace: Path | None = None
) -> tuple[FileEntry, ...]:
    root = Path(workspace) if workspace is not None else Path.cwd()
    ordered: list[str] = []

    def add(raw: Any) -> None:
        rel = _normalize_rel(root, raw)
        if rel is not None and rel not in ordered:
            ordered.append(rel)

    tape = None
    for holder in (
        getattr(runtime, "session", None),
        getattr(runtime, "record", None),
        runtime,
    ):
        candidate = getattr(holder, "tape", None)
        if candidate is not None and hasattr(candidate, "lineage"):
            tape = candidate
            break
    if tape is not None:
        entries = tape.lineage()
        modified, created, read = extract_files(entries)
        for path in [*modified, *created, *read]:
            add(path)
        for entry in entries:
            if entry.kind_value != "user":
                continue
            content = str(entry.payload.get("content", "") or "")
            for _prefix, mention in _MENTION_RE.findall(content):
                add(mention.strip("\"'").rstrip(",;:"))
    for path in extra_paths or ():
        add(path)
    labels = _disambiguate(ordered)
    return tuple(
        FileEntry(
            p,
            p.rsplit("/", 1)[-1],
            p.rsplit("/", 1)[0] if "/" in p else "",
            labels.get(p, p.rsplit("/", 1)[-1]),
        )
        for p in ordered
    )


def _job_duration(summary: Any) -> float | None:
    started, ended = (
        getattr(summary, "started_at", None),
        getattr(summary, "ended_at", None),
    )
    if isinstance(started, datetime) and isinstance(ended, datetime):
        return max(0.0, (ended - started).total_seconds())
    return None


def _job_output(manager: Any, job_id: str) -> str:
    jobs = getattr(manager, "_jobs", None)
    ring = getattr(jobs.get(job_id), "ring", None) if isinstance(jobs, dict) else None
    read = getattr(ring, "read", None)
    if callable(read):
        result = read(advance_cursor=False)
        if isinstance(result, tuple) and len(result) >= 4:
            return str(result[3])
    return ""


def collect_shell_records(app: Any, runtime: Any) -> tuple[ShellEntry, ...]:
    entries: dict[str, ShellEntry] = {}
    state_machine = None
    for holder in (app, getattr(app, "app", None)):
        state_machine = getattr(
            getattr(holder, "_transcript", None), "state_machine", None
        )
        state_machine = state_machine or getattr(holder, "_state_machine", None)
        if state_machine is not None:
            break
    if state_machine is not None:
        turns = [
            *getattr(state_machine, "history", []),
            getattr(state_machine, "current_turn", None),
        ]
        for turn in turns:
            for step in getattr(turn, "steps", []) or []:
                if (
                    turn is None
                    or str(getattr(step, "tool_name", "")).lower() != "bash"
                ):
                    continue
                output = str(
                    getattr(step, "full_output", "")
                    or "\n".join(getattr(step, "output_lines", []) or [])
                )
                sid = str(step.call_id)
                cmd = redact_shell_output(str(step.args_summary))
                entries[sid] = ShellEntry(
                    sid,
                    cmd,
                    str(step.state),
                    step.exit_code,
                    step.duration_s,
                    redact_shell_output(output),
                )
    manager = getattr(runtime, "job_manager", None)
    list_jobs = getattr(manager, "list_jobs", None)
    if callable(list_jobs):
        summaries: Any = list_jobs()
        for summary in summaries:
            job_id = str(getattr(summary, "job_id", ""))
            if job_id and job_id not in entries:
                cmd = redact_shell_output(str(summary.command))
                entries[job_id] = ShellEntry(
                    job_id,
                    cmd,
                    str(summary.status),
                    summary.exit_code,
                    _job_duration(summary),
                    redact_shell_output(_job_output(manager, job_id)),
                )
    return tuple(entries.values())


def access_roots_for(runtime: Any) -> Any:
    roots = getattr(
        getattr(getattr(runtime, "session", None), "config", None), "roots", None
    )
    return roots if roots is not None else getattr(runtime, "access_roots", None)


__all__ = [
    "AgentEntry",
    "ChangeEntry",
    "DiffResult",
    "FileEntry",
    "GitChanges",
    "PathAction",
    "ShellEntry",
    "SidebarData",
    "TaskSummary",
    "access_roots_for",
    "collect_agents",
    "collect_session_files",
    "collect_shell_records",
    "fetch_git_changes",
    "load_git_diff",
    "summarize_tasks",
]
