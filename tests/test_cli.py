import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from rich.text import Text
from typer.testing import CliRunner

from sake import auth
from sake.cli import app

runner = CliRunner()


def _git(path: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=path,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def test_help_shows_interactive_options_and_commands() -> None:
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    # Typer forces ANSI styling on GitHub Actions, which splits option names.
    help_text = Text.from_ansi(result.stdout).plain
    assert "--continue" in help_text
    assert "--resume" in help_text
    assert "login" in help_text
    assert "harness" in help_text


def test_harness_run_without_provider_exits_before_side_effects(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    _git(tmp_path, "init")
    (tmp_path / "README.md").write_text("initial\n", encoding="utf-8")
    _git(tmp_path, "add", "README.md")
    _git(
        tmp_path,
        "-c",
        "user.email=test@example.com",
        "-c",
        "user.name=Test",
        "commit",
        "-m",
        "chore: initial",
    )
    _git(tmp_path, "branch", "-M", "main")

    result = runner.invoke(
        app,
        [
            "harness",
            "run",
            "Create requested.txt",
            "--repo-root",
            str(tmp_path),
            "--branch",
            "task/unsupported",
            "--verify",
            'python -c "from pathlib import Path; '
            "Path('verified.txt').write_text('ran')\"",
        ],
    )

    assert result.exit_code == 1
    assert "no model selected" in result.output.lower()
    assert not (tmp_path / "requested.txt").exists()
    assert not (tmp_path / "verified.txt").exists()
    assert not (tmp_path / ".sake").exists()
    assert _git(tmp_path, "branch", "--list", "task/unsupported") == ""
    assert _git(tmp_path, "branch", "--show-current") == "main"


def test_no_args_launches_tui_by_default(monkeypatch) -> None:
    launched = {}

    def fake_run(self) -> None:
        launched["continue_latest"] = self.continue_latest
        launched["session_id"] = self.session_id

    monkeypatch.delenv("SAKE_UI", raising=False)
    monkeypatch.setattr("sake.cli.SakeApp.run", fake_run)

    result = runner.invoke(app, [])

    assert result.exit_code == 0
    assert launched == {"continue_latest": False, "session_id": None}


def test_inline_option_launches_inline_ui(monkeypatch) -> None:
    launched: dict[str, object] = {}

    def fake_inline(**kwargs: object) -> None:
        launched.update(kwargs)

    monkeypatch.delenv("SAKE_UI", raising=False)
    monkeypatch.setattr("sake.app.inline.run_inline_app", fake_inline)

    result = runner.invoke(app, ["--inline"])

    assert result.exit_code == 0
    assert launched["continue_latest"] is False
    assert launched["session_id"] is None


def test_resume_option_launches_specific_session(monkeypatch) -> None:
    launched = {}

    def fake_run(self) -> None:
        launched["session_id"] = self.session_id

    monkeypatch.delenv("SAKE_UI", raising=False)
    monkeypatch.setattr("sake.cli.SakeApp.run", fake_run)

    result = runner.invoke(app, ["--resume", "20260616-120000-abcd"])

    assert result.exit_code == 0
    assert launched == {"session_id": "20260616-120000-abcd"}


@pytest.mark.parametrize("with_history", [True, False])
def test_tui_exit_prints_resume_command_only_for_a_used_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_history: bool
) -> None:
    from sake.agent.runtime import TapeEntryKind
    from sake.session import FileTapeStore

    record = FileTapeStore(tmp_path / "sessions").create(cwd=tmp_path)
    if with_history:
        record.tape.append(TapeEntryKind.USER, {"content": "fix the parser"})

    def fake_run(self) -> None:
        self.runtime = SimpleNamespace(record=record)

    monkeypatch.delenv("SAKE_UI", raising=False)
    monkeypatch.setattr("sake.cli.SakeApp.run", fake_run)

    result = runner.invoke(app, [])

    assert result.exit_code == 0
    if with_history:
        assert "fix the parser" in result.output
        assert f"sake --resume {record.meta.id}\n" in result.output
    else:
        assert result.output == ""


def test_inline_resume_option_launches_specific_session(monkeypatch) -> None:
    launched: dict[str, object] = {}

    def fake_inline(**kwargs: object) -> None:
        launched.update(kwargs)

    monkeypatch.setattr("sake.app.inline.run_inline_app", fake_inline)

    result = runner.invoke(app, ["--inline", "--resume", "20260616-120000-abcd"])

    assert result.exit_code == 0
    assert launched["session_id"] == "20260616-120000-abcd"


def test_login_saves_profile_and_model(monkeypatch) -> None:
    calls = {}

    async def fake_login(
        name: str,
        provider: str,
        *,
        base_url: str | None,
        api_key: str | None,
    ) -> list[str]:
        calls["login"] = (name, provider, base_url, api_key)
        return ["model-a", "model-b"]

    def fake_select_model(name: str, model: str) -> None:
        calls["model"] = (name, model)

    monkeypatch.setattr(auth, "login", fake_login)
    monkeypatch.setattr(auth, "select_model", fake_select_model)

    result = runner.invoke(
        app,
        ["login", "local", "--provider", "openai", "--model", "model-b"],
        input="secret\n",
    )

    assert result.exit_code == 0
    assert calls["login"] == ("local", "openai", None, "secret")
    assert calls["model"] == ("local", "model-b")
    assert "Saved local@model-b" in result.stdout


def test_serve_acp_runs_stdio(monkeypatch, tmp_path) -> None:
    """C-H6: serve composes one AgentHost + a ServerHost coordinator that runs
    channels. We monkeypatch the coordinator's ``serve`` so the test exercises
    the cli wiring without spinning up real stdio."""
    served = {"called": False}

    async def fake_serve(self) -> None:  # type: ignore[no-untyped-def]
        served["called"] = True
        served["host_workspace"] = self.host.workspace
        served["channel_count"] = len(self.channels)

    monkeypatch.setattr("sake.server.host.ServerHost.serve", fake_serve)

    result = runner.invoke(app, ["serve", "--workspace", str(tmp_path)])

    assert result.exit_code == 0
    assert served["called"] is True
    assert served["host_workspace"] == tmp_path.resolve()
    # ACP is registered as a lifecycle channel.
    assert served["channel_count"] == 1


def test_serve_telegram_without_token_fails(monkeypatch, tmp_path) -> None:
    """serve --channel telegram fails cleanly when no token is configured."""
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    result = runner.invoke(app, ["serve", "--channel", "telegram"])

    assert result.exit_code != 0
    assert "telegram setup" in result.output


def test_add_dir_does_not_leak_to_later_non_interactive_build(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    file = tmp_path / "outside.txt"
    file.write_text("outside\n", encoding="utf-8")
    from sake.app.build import build_app_runtime
    from sake.session import FileTapeStore

    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        trusted=True,
        interactive=True,
        add_dirs=[file],
    )
    assert str(file.resolve()) in runtime.session.config.roots.describe()["read_only"]

    headless = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        trusted=True,
        interactive=False,
    )
    assert headless.session.config.roots.read_grants == ()


def test_inline_add_dir_options_are_forwarded(tmp_path, monkeypatch) -> None:
    launched: dict[str, object] = {}

    def fake_inline(**kwargs: object) -> None:
        launched.update(kwargs)

    monkeypatch.delenv("SAKE_UI", raising=False)
    monkeypatch.setattr("sake.app.inline.run_inline_app", fake_inline)
    p1, p2 = tmp_path / "one.txt", tmp_path / "two.txt"

    result = runner.invoke(
        app,
        ["--inline", "--add-dir", str(p1), "--add-dir", str(p2)],
    )

    assert result.exit_code == 0
    assert launched["add_dirs"] == (p1, p2)


def test_tui_add_dir_option_is_forwarded(tmp_path, monkeypatch) -> None:
    launched: dict[str, object] = {}

    def fake_run(self) -> None:
        launched["add_dirs"] = self._add_dirs

    monkeypatch.delenv("SAKE_UI", raising=False)
    monkeypatch.setattr("sake.cli.SakeApp.run", fake_run)
    p1 = tmp_path / "one.txt"

    result = runner.invoke(app, ["--add-dir", str(p1)])

    assert result.exit_code == 0
    assert launched["add_dirs"] == (p1,)
