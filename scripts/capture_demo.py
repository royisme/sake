#!/usr/bin/env python3
"""Capture reproducible README demo assets from the real sake Textual TUI.

Generates:
- docs/assets/sake-hero.gif      (110x32, ~11s animated Hero demo)
- docs/assets/sake-roles.png     (104x22, 2x PNG of /roles cross-provider picker)
- docs/assets/sake-memory.png    (104x30, 2x PNG of /memory review + /memory dream)
- docs/assets/demo-session.jsonl (sanitized session tape replayed for the Hero)

Requires local `rsvg-convert` and `ffmpeg`.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sake import config
from sake.agent.memory import (
    CandidateStore,
    FileMemoryStore,
    format_dream_preview,
    plan_dream,
)
from sake.agent.runtime.events import PromptSuggestion
from sake.agent.runtime.tape import InMemoryTape, TapeEntryKind
from sake.agent.runtime.tool_events import ToolEvent
from sake.agent.tools import ToolResult
from sake.app.tui import (
    SakeApp,
    command_flow,
    streaming,
    suggestion,
    tool_events,
    turns,
    ui_sync,
)
from sake.app.tui.blocks import WelcomeBox
from sake.app.tui.motion import WaitLineData
from sake.app.tui.motion.welcome import sake_frames
from sake.app.tui.turn_view import ActivityGroupView
from sake.app.tui.widgets import Composer
from sake.provider.types import (
    ChatCompletionMessageToolCall,
    Choice,
    CompletionResponse,
    CompletionUsage,
    FinishReason,
    Function,
    Message,
    PromptTokensDetails,
    Role,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "docs" / "assets"
HERO_SIZE = (110, 32)
STATIC_ROLES_SIZE = (104, 22)
STATIC_MEMORY_SIZE = (104, 30)

_TEXT_EL_RE = re.compile(
    r'(<text\b[^>]*?\bx=")([0-9.]+)("[^>]*>)((?:&#160;| )+)([^<]*)(</text>)'
)
_MATRIX_FONT_RE = re.compile(
    r"(font-family:\s*)Fira Code,\s*monospace;\s*font-size:\s*20px;"
)
_CELL_WIDTH = 12.2


def _check_prereqs() -> None:
    for binary in ("rsvg-convert", "ffmpeg"):
        if shutil.which(binary) is None:
            raise SystemExit(f"Missing required tool on PATH: {binary}")


def _patch_svg_for_rsvg(svg: str) -> str:
    """Shift x for leading NBSPs (librsvg strips them) and match 12.2px advance."""

    def _shift_leading_nbsp(match: re.Match[str]) -> str:
        prefix, raw_x, mid, spaces, rest, suffix = match.groups()
        count = len(spaces.replace("&#160;", " "))
        new_x = float(raw_x) + count * _CELL_WIDTH
        return f"{prefix}{new_x:g}{mid}{rest}{suffix}"

    patched = _TEXT_EL_RE.sub(_shift_leading_nbsp, svg)
    # Menlo advance ratio is 0.60205: 20.2px * 0.60205 = 12.16px vs 12.2px cell.
    return _MATRIX_FONT_RE.sub(
        r"\1Menlo, Monaco, monospace;\n        font-size: 20.2px;",
        patched,
    )


def _svg_to_png(svg: str, png_path: Path, *, zoom: int) -> None:
    svg_path = png_path.with_suffix(".svg")
    svg_path.write_text(_patch_svg_for_rsvg(svg), encoding="utf-8")
    try:
        subprocess.run(
            ["rsvg-convert", "-z", str(zoom), str(svg_path), "-o", str(png_path)],
            check=True,
        )
    finally:
        svg_path.unlink(missing_ok=True)


def _init_demo_workspace(home: Path) -> Path:
    ws = home / "code" / "todo-api"
    (ws / "tests").mkdir(parents=True)
    (ws / "app.py").write_text(
        "from fastapi import FastAPI\n\napp = FastAPI()\n\n\n"
        '@app.get("/todos")\ndef list_todos() -> list[dict[str, str]]:\n'
        '    return [{"id": "1", "title": "Ship sake v0.1.0"}]\n',
        encoding="utf-8",
    )
    (ws / "tests" / "test_todos.py").write_text(
        "from app import list_todos\n\n\ndef test_list_todos() -> None:\n"
        "    assert len(list_todos()) == 1\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=ws, check=True)
    subprocess.run(["git", "config", "user.name", "Demo Developer"], cwd=ws, check=True)
    subprocess.run(
        ["git", "config", "user.email", "dev@example.com"], cwd=ws, check=True
    )
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(
        ["git", "commit", "-q", "-m", "feat: initial todo-api"], cwd=ws, check=True
    )
    return ws


def _response(
    content: str,
    *,
    prompt: int,
    completion: int,
    cached: int = 0,
    tool_calls: list[ChatCompletionMessageToolCall] | None = None,
) -> CompletionResponse:
    return CompletionResponse(
        id="demo",
        model="claude-sonnet-4-6",
        choices=[
            Choice(
                index=0,
                message=Message(
                    role=Role.ASSISTANT,
                    content=content,
                    tool_calls=tool_calls,
                ),
                finish_reason=(
                    FinishReason.TOOL_CALLS if tool_calls else FinishReason.STOP
                ),
            )
        ],
        usage=CompletionUsage(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion,
            prompt_tokens_details=(
                PromptTokensDetails(cached_tokens=cached) if cached else None
            ),
        ),
    )


def _tool_call(
    call_id: str, name: str, arguments: dict[str, Any]
) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        id=call_id,
        type="function",
        function=Function(name=name, arguments=json.dumps(arguments)),
    )


def _build_demo_tape() -> tuple[
    InMemoryTape, list[tuple[int, float, bool, str | None]], int
]:
    """Build a realistic two-turn session tape for todo-api with exact stage marks."""
    tape = InMemoryTape()

    # Turn 1 (warms the prompt cache)
    tape.append_user("check the existing todo-api routes and tests")
    tape.append_assistant_response(
        _response(
            "Found `GET /todos` in `app.py` and 1 passing test in "
            "`tests/test_todos.py`.",
            prompt=16_200,
            completion=42,
            cached=0,
        ),
        model="claude-sonnet-4-6",
    )

    # Turn 2 (featured in Hero GIF: prompt cache warm + tool steps + summary)
    user2 = tape.append_user("add a /health endpoint and a test for it")
    stage_user = len(tape.entries)

    tape.append_assistant_response(
        _response(
            "I'll inspect `app.py`, add `GET /health`, and cover it with a "
            "pytest test.",
            prompt=17_850,
            completion=64,
            cached=15_350,
            tool_calls=[_tool_call("call_read_app", "read", {"path": "app.py"})],
        ),
        model="claude-sonnet-4-6",
    )
    tape.append_tool_result(
        ToolResult(
            tool_call_id="call_read_app",
            tool_name="read",
            status="ok",
            content=(
                "1: from fastapi import FastAPI\n"
                "3: app = FastAPI()\n"
                '6: @app.get("/todos")\n'
            ),
        )
    )
    stage_read = len(tape.entries)

    tape.append_assistant_response(
        _response(
            "",
            prompt=18_120,
            completion=118,
            cached=15_580,
            tool_calls=[
                _tool_call(
                    "call_edit_app",
                    "edit",
                    {"path": "app.py", "old": "list_todos", "new": "health"},
                ),
                _tool_call(
                    "call_write_test",
                    "write",
                    {"path": "tests/test_health.py"},
                ),
            ],
        ),
        model="claude-sonnet-4-6",
    )
    tape.append_tool_result(
        ToolResult(
            tool_call_id="call_edit_app",
            tool_name="edit",
            status="ok",
            content="Updated app.py (+5 lines)",
        )
    )
    tape.append_tool_result(
        ToolResult(
            tool_call_id="call_write_test",
            tool_name="write",
            status="ok",
            content="Created tests/test_health.py (8 lines)",
        )
    )
    stage_edit = len(tape.entries)

    tape.append_assistant_response(
        _response(
            "",
            prompt=18_310,
            completion=36,
            cached=15_750,
            tool_calls=[
                _tool_call("call_pytest", "bash", {"command": "uv run pytest -q"})
            ],
        ),
        model="claude-sonnet-4-6",
    )
    tape.append_tool_result(
        ToolResult(
            tool_call_id="call_pytest",
            tool_name="bash",
            status="ok",
            content="..\n2 passed in 0.14s",
        )
    )
    stage_test = len(tape.entries)

    tape.append_assistant_response(
        _response(
            'Added `GET /health` returning `{"status": "ok"}` in `app.py` '
            "and verified it in `tests/test_health.py` (2 passed in 0.14s).",
            prompt=18_420,
            completion=48,
            cached=15_840,
        ),
        model="claude-sonnet-4-6",
    )
    stage_done = len(tape.entries)

    stages: list[tuple[int, float, bool, str | None]] = [
        (stage_user, 0.55, False, "Thinking…"),
        (stage_read, 0.70, True, "Running tools…"),
        (stage_edit, 0.85, True, "Running tools…"),
        (stage_test, 1.15, True, "Running tools…"),
        (stage_done, 1.50, False, None),
    ]
    return tape, stages, user2.id


def _save_demo_tape_fixture(tape: InMemoryTape, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(
            {
                "id": entry.id,
                "parent_id": entry.parent_id,
                "kind": entry.kind.value,
                "payload": entry.payload,
                "created_at": datetime(2026, 12, 11, 14, 20, 0, tzinfo=UTC).isoformat(),
            },
            ensure_ascii=False,
        )
        for entry in tape.entries
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _configure_demo_env(home: Path, ws: Path) -> None:
    os.environ["HOME"] = str(home)
    os.environ["SAKE_HOME"] = str(home / ".sake")
    os.environ["XDG_CONFIG_HOME"] = str(home / ".config")
    os.environ["SAKE_NO_MOTION"] = "1"
    config.record_trust(ws, trusted=True)
    prefs = config.Prefs(
        profile="anthropic",
        model="claude-sonnet-4-6",
        role_models={
            "default": "anthropic@claude-sonnet-4-6",
            "fast": "google@gemini-2.5-flash",
            "thinking": "openai@o3",
        },
        memory_selector=True,
        memory_extractor=True,
    )
    config.save_prefs(prefs)


async def _replay_prefix_live(
    app: SakeApp,
    tape: InMemoryTape,
    count: int,
    *,
    expand_activity: bool = False,
    spinner_label: str | None = None,
) -> None:
    """Replay the first ``count`` tape entries using real TUI widgets."""
    await app._clear_transcript()
    sub_tape = InMemoryTape(list(tape.entries[:count]))
    assert app.runtime is not None
    app.runtime.replace_record(replace(app.runtime.record, tape=sub_tape))

    sm = app._transcript.state_machine
    pending_args: dict[str, dict[str, Any]] = {}
    turn_has_assistant = False
    last_text = ""

    def _finalize() -> None:
        if sm.current_turn is not None and turn_has_assistant:
            sm.complete_turn(answer_text=last_text)
            header = getattr(app._transcript, "active_turn_header", None)
            if header is not None:
                header.update_turn(sm.current_turn)

    for entry in sub_tape.lineage():
        kind = entry.kind_value
        if kind == TapeEntryKind.USER:
            _finalize()
            text = str(entry.payload.get("content") or "")
            await turns.mount_user_turn(app, text, [], wall_time="14:20")
            turn_has_assistant = False
            last_text = ""
        elif kind == TapeEntryKind.ASSISTANT:
            msg = entry.payload.get("message") or {}
            content = str(msg.get("content") or "")
            calls = msg.get("tool_calls") or []
            if not turn_has_assistant:
                await streaming.ensure_turn_header(app)
            turn_has_assistant = True
            if content:
                app._transcript.active_activity_group = None
                await streaming.show_assistant_text(app, content)
                last_text = content
            for tc in calls:
                cid = str(tc.get("id") or "")
                fn = tc.get("function") or {}
                name = str(fn.get("name") or "tool")
                raw_args = fn.get("arguments")
                args = json.loads(raw_args) if isinstance(raw_args, str) else {}
                pending_args[cid] = args
                await tool_events.on_tool_event(
                    app,
                    ToolEvent(
                        phase="start",
                        tool_call_id=cid,
                        tool_name=name,
                        arguments=args,
                    ),
                    sync=False,
                )
        elif kind == TapeEntryKind.TOOL_RESULT:
            cid = str(entry.payload.get("tool_call_id") or "")
            name = str(entry.payload.get("tool_name") or "tool")
            args = pending_args.pop(cid, {})
            result = ToolResult(
                tool_call_id=cid,
                tool_name=name,
                status="ok",
                content=str(entry.payload.get("content") or ""),
            )
            await tool_events.on_tool_event(
                app,
                ToolEvent(
                    phase="finish",
                    tool_call_id=cid,
                    tool_name=name,
                    arguments=args,
                    result=result,
                ),
                sync=False,
            )

    if spinner_label is not None:
        await streaming.mount_spinner(app)
        if app._active_spinner is not None:
            app._active_spinner.update_data(
                WaitLineData(primary=spinner_label, kind="tool_wait")
            )
    else:
        _finalize()

    if expand_activity:
        for group in list(app.query(ActivityGroupView)):
            if not group.expanded:
                group.toggle_expand()

    ui_sync.sync_chrome(app)


async def _capture_hero(
    ws: Path,
    tape: InMemoryTape,
    stages: list[tuple[int, float, bool, str | None]],
    user_anchor: int,
    workdir: Path,
) -> Path:
    frames_dir = workdir / "hero_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    frame_plan: list[tuple[Path, float]] = []

    def _record(svg: str, duration_s: float) -> None:
        idx = len(frame_plan) + 1
        png = frames_dir / f"f{idx:03d}.png"
        _svg_to_png(svg, png, zoom=1)
        frame_plan.append((png, duration_s))

    app = SakeApp(workspace=ws)
    async with app.run_test(size=HERO_SIZE) as pilot:
        await pilot.pause(0.1)
        assert app.runtime is not None
        app.runtime.profile = "anthropic"
        app.runtime.model = "claude-sonnet-4-6"
        ui_sync.sync_chrome(app)
        await pilot.pause(0.05)

        # Scene 1: Welcome pixel sake pour frames (4 frames, ~1.25s)
        box = app.query_one("#welcome", WelcomeBox)
        pour = sake_frames("pour", accent="#e8b86d", version="0.1.0")
        pick = [0, len(pour) // 3, (2 * len(pour)) // 3, len(pour) - 1]
        for pos, frame_idx in enumerate(pick):
            box.update(pour[frame_idx])
            await pilot.pause(0.02)
            _record(
                app.export_screenshot(title="sake"),
                0.28 if pos < len(pick) - 1 else 0.45,
            )

        # Scene 2: Typing prompt into Composer (~1.1s)
        composer = app.query_one(Composer)
        prompt_text = "add a /health endpoint and a test for it"
        for end in range(7, len(prompt_text), 7):
            composer.load_text(prompt_text[:end])
            await pilot.pause(0.02)
            _record(app.export_screenshot(title="sake"), 0.11)
        composer.load_text(prompt_text)
        await pilot.pause(0.02)
        _record(app.export_screenshot(title="sake"), 0.38)
        composer.load_text("")
        await pilot.pause(0.02)

        # Scene 3 & 4: Replay tape stages with live tool steps + summary
        for count, duration, expand_activity, spinner_label in stages:
            await _replay_prefix_live(
                app,
                tape,
                count,
                expand_activity=expand_activity,
                spinner_label=spinner_label,
            )
            await pilot.pause(0.10)
            _record(app.export_screenshot(title="sake"), duration)

        # Scene 5: Ghost next-prompt suggestion + Tab accept (~3.6s)
        sid = app.runtime.record.meta.id
        ghost = PromptSuggestion(
            session_id=sid,
            anchor=user_anchor,
            text="commit this with a conventional message",
        )
        await suggestion.on_prompt_suggestion(app, ghost)
        ui_sync.sync_chrome(app)
        await pilot.pause(0.08)
        _record(app.export_screenshot(title="sake"), 1.50)

        await pilot.press("tab")
        ui_sync.sync_chrome(app)
        await pilot.pause(0.08)
        _record(app.export_screenshot(title="sake"), 2.10)

    # Assemble GIF with variable frame durations and crisp non-dithered palette
    concat_file = frames_dir / "frames.txt"
    lines: list[str] = []
    for png, dur in frame_plan:
        lines.append(f"file '{png.name}'")
        lines.append(f"duration {dur:.3f}")
    lines.append(f"file '{frame_plan[-1][0].name}'")
    concat_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    out_gif = ASSETS_DIR / "sake-hero.gif"
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    vf = (
        "split[a][b];"
        "[a]palettegen=stats_mode=diff:max_colors=64[p];"
        "[b][p]paletteuse=dither=none:diff_mode=rectangle"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
            "-fps_mode",
            "vfr",
            "-vf",
            vf,
            "-loop",
            "0",
            str(out_gif),
        ],
        check=True,
    )

    if os.environ.get("SAKE_DEMO_INSPECT"):
        inspect_dir = Path(os.environ["SAKE_DEMO_INSPECT"])
        inspect_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(frame_plan[3][0], inspect_dir / "hero_welcome.png")
        shutil.copy2(frame_plan[-4][0], inspect_dir / "hero_tools.png")
        shutil.copy2(frame_plan[-2][0], inspect_dir / "hero_ghost.png")
        shutil.copy2(frame_plan[-1][0], inspect_dir / "hero_final.png")

    return out_gif


async def _capture_roles_png(ws: Path) -> Path:
    app = SakeApp(workspace=ws)
    async with app.run_test(size=STATIC_ROLES_SIZE) as pilot:
        await pilot.pause(0.1)
        assert app.runtime is not None
        app.runtime.profile = "anthropic"
        app.runtime.model = "claude-sonnet-4-6"
        ui_sync.sync_chrome(app)
        await app._clear_transcript()
        await app._append_message("user", "/roles")
        task = asyncio.create_task(command_flow.run_command(app, "/roles"))
        await pilot.pause(0.15)
        await pilot.press("down", "down")
        await pilot.pause(0.05)
        out_png = ASSETS_DIR / "sake-roles.png"
        _svg_to_png(app.export_screenshot(title="sake — /roles"), out_png, zoom=2)
        await pilot.press("escape")
        await pilot.pause(0.05)
        if not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
    return out_png


async def _capture_memory_png(ws: Path) -> Path:
    mem_root = config.project_dir(ws) / "memory"
    store = FileMemoryStore(mem_root)
    await store.upsert(
        "pytest-runner",
        "how to run project tests",
        "Always run tests with `uv run pytest -q` inside the repo root.",
        ["testing"],
    )
    await store.upsert(
        "pytest-cli-flag",
        "quiet pytest invocation",
        "Use `uv run pytest -q` for fast local test feedback.",
        ["testing", "ci"],
    )
    candidates = CandidateStore(mem_root)
    await candidates.stage(
        "health-endpoint-contract",
        "health check JSON shape",
        'GET /health returns HTTP 200 with {"status": "ok"}.',
        ["api", "health"],
        source_session="20261211-142000-demo",
        source_entry_id=3,
    )
    await candidates.stage(
        "fastapi-sync-handlers",
        "sync FastAPI route convention",
        "Keep simple read-only FastAPI endpoints synchronous unless awaiting I/O.",
        ["api", "fastapi"],
        source_session="20261211-142000-demo",
        source_entry_id=7,
    )

    async def _fake_dream_ask(_prompt: str) -> str:
        return json.dumps(
            {
                "operations": [
                    {
                        "action": "merge",
                        "target_slug": "pytest-runner",
                        "source_slugs": ["pytest-runner", "pytest-cli-flag"],
                        "objective": "how to run project tests",
                        "tags": ["testing", "ci"],
                        "fact": (
                            "Run tests via `uv run pytest -q` from the repository root."
                        ),
                        "reason": "Deduplicate two overlapping pytest lessons.",
                    }
                ]
            }
        )

    plan = await plan_dream(store, _fake_dream_ask, force=True)

    app = SakeApp(workspace=ws)
    async with app.run_test(size=STATIC_MEMORY_SIZE) as pilot:
        await pilot.pause(0.1)
        assert app.runtime is not None
        app.runtime.profile = "anthropic"
        app.runtime.model = "claude-sonnet-4-6"
        ui_sync.sync_chrome(app)
        await app._clear_transcript()
        await app._append_message("user", "/memory review")
        await command_flow.run_command(app, "/memory review")
        await pilot.pause(0.05)

        preview = format_dream_preview(plan)
        await app._append_message("user", "/memory dream")
        await app._append_message("system", preview)
        await pilot.pause(0.10)
        out_png = ASSETS_DIR / "sake-memory.png"
        _svg_to_png(
            app.export_screenshot(title="sake — /memory review & dream"),
            out_png,
            zoom=2,
        )
    return out_png


async def _main() -> None:
    _check_prereqs()
    with tempfile.TemporaryDirectory(prefix="sake-demo-") as tmp:
        tmp_path = Path(tmp)
        home = tmp_path / "home"
        ws = _init_demo_workspace(home)
        _configure_demo_env(home, ws)

        tape, stages, user_anchor = _build_demo_tape()
        _save_demo_tape_fixture(tape, ASSETS_DIR / "demo-session.jsonl")
        hero = await _capture_hero(ws, tape, stages, user_anchor, tmp_path)
        roles = await _capture_roles_png(ws)
        memory = await _capture_memory_png(ws)

        for asset in (hero, roles, memory):
            size_kb = asset.stat().st_size / 1024
            print(f"generated {asset.relative_to(REPO_ROOT)} ({size_kb:.1f} KiB)")


if __name__ == "__main__":
    asyncio.run(_main())
