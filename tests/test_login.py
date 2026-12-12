from pathlib import Path

import pytest
from textual.widgets import Label, OptionList

from sake.app.build import build_app_runtime
from sake.app.tui import SakeApp
from sake.app.tui.screens.modals.login import LoginScreen
from sake.session import FileTapeStore


@pytest.mark.asyncio
async def test_login_wizard_advances_to_model_pick(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Regression: step 1 and step 2 both mount id="login-title". remove_children()
    # is deferred, so without awaiting it the re-mount raised DuplicateIds.
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        screen = LoginScreen()
        await pilot.app.push_screen(screen)
        await pilot.pause()

        await screen._show_models(["glm-4.6", "glm-5"])

        # 2 real models + 1 "Custom model…" sentinel
        assert screen.query_one("#login-models", OptionList).option_count == 3
        # exactly one login-title survives the transition (no DuplicateIds)
        assert len(screen.query("#login-title")) == 1
        assert isinstance(screen.query_one("#login-title"), Label)
