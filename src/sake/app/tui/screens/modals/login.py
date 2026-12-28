"""Interactive login wizard — guided profile setup for the TUI.

The slash-command arg form (``/login work openai KEY model``) stays for scripting
and tests, but the TUI's bare ``/login`` opens this screen instead: a guided flow
that collects credentials, validates them, exposes the provider's model list, and
only then saves a real, global profile. See ``docs/design/app-interface.md``.
"""

import logging
import os
from typing import ClassVar

from textual import work
from textual.app import ComposeResult
from textual.binding import BindingType
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, OptionList, RadioButton, RadioSet
from textual.widgets.option_list import Option

from sake import auth
from sake import log as sake_log
from sake.app.tui.menu_list import MenuList
from sake.provider.exceptions import LlmError

_log = logging.getLogger(__name__)

# Provider types the client factory understands; a profile picks exactly one.
PROVIDERS = ["anthropic", "openai", "google"]


class LoginScreen(ModalScreen[dict[str, str] | None]):
    """Multi-step login: credentials → validate → pick model → save.

    Resolves to ``{"profile": name, "model": model}`` once everything is saved,
    or ``None`` when cancelled. The profile is persisted only after validation
    succeeds — ``auth.login`` lists models with the key before writing it, so a
    bad key never leaves a half-formed profile behind.
    """

    CSS = """
    LoginScreen { align: center middle; }
    #login-box {
        width: 90%;
        max-width: 64;
        min-width: 32;
        height: auto;
        padding: 1 2;
        background: $surface;
        border: round $primary;
    }
    #login-box Label { margin-top: 1; }
    #login-error { color: $error; }
    #login-models { height: 8; margin-top: 1; }
    #login-custom-model { margin-top: 1; }
    """

    BINDINGS: ClassVar[list[BindingType]] = [("escape", "cancel", "Cancel")]

    # Sentinel id used for the "type a custom model" entry in the model list.
    _CUSTOM_OPT_ID = "__custom__"

    def __init__(self) -> None:
        super().__init__()
        self._models: list[str] = []
        self._name = ""

    def compose(self) -> ComposeResult:
        """Step 1: provider + name + credentials."""
        with Vertical(id="login-box"):
            yield Label("Add a profile", id="login-title")
            yield Label("Provider")
            with RadioSet(id="login-provider"):
                for index, provider in enumerate(PROVIDERS):
                    yield RadioButton(provider, value=index == 0)
            yield Label("Profile name")
            yield Input(placeholder="e.g. work", id="login-name")
            yield Label("API key")
            yield Input(password=True, id="login-key")
            yield Label("Base URL (optional)")
            yield Input(
                placeholder="leave blank for the provider default", id="login-base"
            )
            yield Label("", id="login-error")
            yield Button("Connect", variant="primary", id="login-connect")

    def action_cancel(self) -> None:
        """Escape dismisses the wizard without saving."""
        self.dismiss(None)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Route the step's primary button."""
        if event.button.id == "login-connect":
            self._connect()
        elif event.button.id == "login-save-custom":
            self._save(self.query_one("#login-custom-model", Input).value.strip())

    @work
    async def _connect(self) -> None:
        """Validate the credentials, then advance to model selection."""
        name = self.query_one("#login-name", Input).value.strip()
        key = self.query_one("#login-key", Input).value.strip()
        base = self.query_one("#login-base", Input).value.strip() or None
        provider = PROVIDERS[self.query_one("#login-provider", RadioSet).pressed_index]
        error = self.query_one("#login-error", Label)
        if not name or not key:
            error.update("Profile name and API key are required.")
            return
        error.update("Connecting…")
        try:
            models = await auth.login(name, provider, base_url=base, api_key=key)
        except LlmError as exc:
            # ponytail: the raw SDK exception message includes the upstream
            # gateway's error JSON (truncated mid-word by the modal's width,
            # as in the Ark/Volcengine 401 case). Show a one-liner that points
            # at the most likely causes and dump the full traceback to the log
            # file so debugging doesn't depend on the modal's clipped label.
            _log.exception(
                "LoginScreen: provider=%s rejected credentials for profile=%s",
                provider,
                name,
            )
            error.update(
                f"Login failed: {exc}. Check api-key, base-url, and provider type. "
                f"Log: {os.environ.get('SAKE_LOG_FILE', sake_log.default_log_path())}",
            )
            return
        except Exception:
            # ponytail: programmer error / unexpected path — log it (file
            # only, never silently swallowed) and surface a generic message.
            _log.exception("LoginScreen: unexpected error for profile=%s", name)
            error.update(
                f"Login failed: unexpected error. Log: "
                f"{os.environ.get('SAKE_LOG_FILE', sake_log.default_log_path())}",
            )
            return
        self._name = name
        await self._show_models(models)

    async def _show_models(self, models: list[str]) -> None:
        """Step 2: pick from the discovered models, or type a custom id."""
        self._models = models
        box = self.query_one("#login-box", Vertical)
        # remove_children() is deferred — await it before mounting reused ids.
        await box.remove_children()
        title = Label(f"Select a model for {self._name}", id="login-title")
        if models:
            # Always append a sentinel so the user can type an unlisted model.
            option_list = MenuList(
                *(Option(m, id=m) for m in models),
                Option("+ Custom model…", id=self._CUSTOM_OPT_ID),
                id="login-models",
            )
            await box.mount(title, option_list)
            self.query_one("#login-models", OptionList).focus()
            return
        # No models returned — go straight to the custom-entry form.
        await box.mount(
            title,
            Label("No model list from this provider — enter one:"),
            Input(placeholder="model id", id="login-custom-model"),
            Button("Save", variant="primary", id="login-save-custom"),
        )

    @work
    async def _show_custom_input(self) -> None:
        """Swap the model list for a free-text input (custom model path)."""
        box = self.query_one("#login-box", Vertical)
        await box.remove_children()
        await box.mount(
            Label(f"Select a model for {self._name}", id="login-title"),
            Label("Enter a custom model id:"),
            Input(placeholder="model id", id="login-custom-model"),
            Button("Save", variant="primary", id="login-save-custom"),
        )
        self.query_one("#login-custom-model", Input).focus()

    def on_option_list_option_selected(
        self,
        event: OptionList.OptionSelected,
    ) -> None:
        """A model was chosen from the discovered list."""
        opt_id = str(event.option.id)
        if opt_id == self._CUSTOM_OPT_ID:
            # User wants to type an unlisted model id.
            self._show_custom_input()
            return
        self._save(self._models[event.option_index])

    def _save(self, model: str) -> None:
        """Persist the selection and hand the result back to the app."""
        if not model:
            return
        auth.select_model(self._name, model)
        self.dismiss({"profile": self._name, "model": model})
