"""``sake telegram`` sub-app: setup wizard + policy management.

Composition-root layer (like cli.py): may import config + server.telegram.
Must NOT import sake.cli (cli.py imports this module to register the sub-app).
"""

from __future__ import annotations

import asyncio
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import typer

from sake import config
from sake.config import TelegramPolicy
from sake.server.telegram import TelegramApi, TelegramError

telegram_app = typer.Typer(
    name="telegram",
    help="Telegram channel setup and policy management.",
)

_TOKEN_RE = re.compile(r"\d+:[A-Za-z0-9_-]{30,}")
_POLL_TIMEOUT = 25  # seconds per get_updates long-poll batch
_BUDGET_SECONDS = 120  # total live-detect budget


@dataclass(frozen=True)
class Candidate:
    """One discovered user or group from the live-detect loop."""

    kind: str  # "user" or "group"
    id: int
    name: str


# ---------------------------------------------------------------------------
# Module-level async seams (patchable by tests)
# ---------------------------------------------------------------------------


async def _get_me(token: str) -> dict[str, Any]:
    """Validate a token by calling getMe. Returns the bot user record."""
    api = TelegramApi(token)
    try:
        return await api.get_me()
    finally:
        await api.close()


async def _poll_candidates(
    token: str, offset: int | None
) -> tuple[list[Candidate], int | None]:
    """One long-poll batch. Returns (candidates, new_offset).

    Candidate extraction per ``update["message"]``:

    - ``chat.type == "private"`` -> one user candidate.
    - ``chat.type in {"group", "supergroup"}`` -> one group candidate **and**
      one user candidate for the sender (the owner often posts in the group).
    """
    api = TelegramApi(token)
    try:
        updates = await api.get_updates(offset, timeout=_POLL_TIMEOUT)
    finally:
        await api.close()

    candidates: list[Candidate] = []
    new_offset = offset
    for update in updates:
        msg = update.get("message")
        if not isinstance(msg, dict):
            continue
        update_id = update.get("update_id")
        if isinstance(update_id, int):
            new_offset = update_id + 1

        chat = msg.get("chat", {})
        sender = msg.get("from", {})
        chat_type = chat.get("type", "")
        chat_id = chat.get("id")
        from_id = sender.get("id")
        first_name = sender.get("first_name", "?")

        if chat_type == "private" and isinstance(from_id, int):
            candidates.append(Candidate("user", from_id, first_name))
        elif chat_type in ("group", "supergroup"):
            if isinstance(chat_id, int):
                title = chat.get("title", "Group")
                candidates.append(Candidate("group", chat_id, title))
            if isinstance(from_id, int):
                candidates.append(Candidate("user", from_id, first_name))

    return candidates, new_offset


# ---------------------------------------------------------------------------
# setup command
# ---------------------------------------------------------------------------


@telegram_app.command()
def setup() -> None:
    """Interactive wizard: validate token, detect user/group ids, save policy."""
    token = _prompt_and_validate_token()
    _save_token(token)

    confirmed_users: set[int] = set()
    confirmed_groups: set[int] = set()
    _live_detect_loop(token, confirmed_users, confirmed_groups)

    _write_policy(confirmed_users, confirmed_groups)


def _prompt_and_validate_token() -> str:
    """Prompt for token, format-check, live-validate via getMe. Max 3 attempts."""
    env_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    for _ in range(3):
        if env_token:
            suffix = env_token[-4:]
            if typer.confirm(
                f"Use TELEGRAM_BOT_TOKEN ending in ...{suffix}?", default=True
            ):
                token = env_token
            else:
                token = typer.prompt("Bot token (from @BotFather)", hide_input=True)
        else:
            token = typer.prompt("Bot token (from @BotFather)", hide_input=True)

        if not _TOKEN_RE.fullmatch(token):
            typer.echo(
                "Invalid token format. Expected: <numeric_id>:<alphanumeric_hash>"
            )
            continue

        try:
            me = asyncio.run(_get_me(token))
            username = me.get("username", "unknown")
            typer.echo(f"Bot: @{username} - https://t.me/{username}")
            return token
        except TelegramError as exc:
            typer.echo(f"Telegram error: {exc}")
            continue

    typer.echo("Too many failed attempts.")
    raise typer.Exit(1)


def _save_token(token: str) -> None:
    """Persist token to auth.json and warn if env overrides."""
    auth = config.load_auth()
    auth.telegram_bot_token = token
    config.save_auth(auth)
    typer.echo("Token saved to auth.json.")

    env_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if env_token and env_token != token:
        typer.echo(
            "WARNING: TELEGRAM_BOT_TOKEN env is set and differs from the "
            "saved token - env wins at runtime.",
            err=True,
        )


def _live_detect_loop(
    token: str,
    confirmed_users: set[int],
    confirmed_groups: set[int],
) -> None:
    """Poll getUpdates and offer candidates until done, timeout, or 409."""
    typer.echo(
        "Now message your bot in a DM (or add it to a group and post there). "
        "Waiting up to 120s; press Ctrl-C to skip."
    )

    existing = config.load_prefs()
    existing_policy = existing.telegram or TelegramPolicy()
    # Dedupe on (kind, id) — candidate names vary, ids are the identity.
    seen: set[tuple[str, int]] = set()
    for uid in existing_policy.allowed_users:
        seen.add(("user", uid))
    for gid in existing_policy.group_allowed_chats:
        seen.add(("group", gid))

    offset: int | None = None
    deadline = time.monotonic() + _BUDGET_SECONDS

    try:
        while time.monotonic() < deadline:
            try:
                candidates, offset = asyncio.run(_poll_candidates(token, offset))
            except TelegramError as exc:
                if "conflict" in str(exc).lower():
                    typer.echo(
                        "Another poller is using this token - stop 'sake serve' first."
                    )
                    return
                typer.echo(f"Polling error: {exc}")
                continue

            new_candidates: list[Candidate] = []
            for c in candidates:
                if (c.kind, c.id) not in seen:
                    seen.add((c.kind, c.id))
                    new_candidates.append(c)

            if not new_candidates:
                continue

            for c in new_candidates:
                if c.kind == "user" and typer.confirm(
                    f"Allow user {c.name} ({c.id})?", default=True
                ):
                    confirmed_users.add(c.id)
                elif c.kind == "group" and typer.confirm(
                    f"Allow group {c.name} ({c.id})?", default=True
                ):
                    confirmed_groups.add(c.id)

            if not typer.confirm("Keep waiting for more?", default=False):
                break
    except KeyboardInterrupt:
        typer.echo("\nSkipping live-detect.")


def _write_policy(confirmed_users: set[int], confirmed_groups: set[int]) -> None:
    """Merge confirmed ids into global prefs and save once."""
    prefs = config.load_prefs()
    base = prefs.telegram or TelegramPolicy()

    merged_users = sorted(set(base.allowed_users) | confirmed_users)
    merged_groups = sorted(set(base.group_allowed_chats) | confirmed_groups)

    prefs.telegram = base.model_copy(
        update={
            "allowed_users": merged_users,
            "group_allowed_chats": merged_groups,
        }
    )
    config.save_prefs(prefs)

    prefs_path = config._prefs_path()
    typer.echo(f"\nPolicy saved to {prefs_path}")
    typer.echo(f"Allowed users: {merged_users or '(none)'}")
    typer.echo(f"Allowed groups: {merged_groups or '(none)'}")

    if not merged_users:
        typer.echo(
            "WARNING: Telegram allowed_users is empty - all inbound will be "
            "denied. Run: sake telegram allow <user_id>",
            err=True,
        )

    typer.echo("\nNext step: sake serve -c telegram")


# ---------------------------------------------------------------------------
# status command
# ---------------------------------------------------------------------------


@telegram_app.command()
def status(
    workspace: Annotated[
        Path | None,
        typer.Option(
            "--workspace", "-w", help="Default profile dir (defaults to cwd)."
        ),
    ] = None,
) -> None:
    """Show token source, live bot info, and effective Telegram policy."""
    env_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if env_token:
        typer.echo(f"Token source: env (ends ...{env_token[-4:]})")
        live_token: str | None = env_token
    else:
        auth = config.load_auth()
        if auth.telegram_bot_token:
            typer.echo(
                f"Token source: auth.json (ends ...{auth.telegram_bot_token[-4:]})"
            )
            live_token = auth.telegram_bot_token
        else:
            typer.echo("Token source: missing (run: sake telegram setup)")
            live_token = None

    if live_token:
        try:
            me = asyncio.run(_get_me(live_token))
            username = me.get("username", "unknown")
            typer.echo(f"Bot: @{username}")
        except TelegramError as exc:
            typer.echo(f"Bot: error - {exc}")

    ws = (workspace or Path.cwd()).resolve()
    policy = config.effective_prefs(ws).telegram or TelegramPolicy()

    if os.environ.get("TELEGRAM_ALLOWED_USERS", "").strip():
        typer.echo("env override active: TELEGRAM_ALLOWED_USERS")
    if os.environ.get("TELEGRAM_GROUP_ALLOWED_CHATS", "").strip():
        typer.echo("env override active: TELEGRAM_GROUP_ALLOWED_CHATS")

    typer.echo(f"Allowed users: {policy.allowed_users or '(none)'}")
    typer.echo(f"Allowed groups: {policy.group_allowed_chats or '(none)'}")
    typer.echo(f"Allow all group members: {policy.group_allow_all_members}")
    typer.echo(f"Require mention: {policy.require_mention}")
    typer.echo(f"Allow bots: {policy.allow_bots}")


# ---------------------------------------------------------------------------
# allow / allow-group commands
# ---------------------------------------------------------------------------


@telegram_app.command()
def allow(
    user_id: Annotated[int, typer.Argument(help="Telegram user id to allow.")],
) -> None:
    """Add a user id to the Telegram allow list (global prefs)."""
    prefs = config.load_prefs()
    policy = prefs.telegram or TelegramPolicy()
    if user_id in policy.allowed_users:
        typer.echo(f"already allowed: {user_id}")
        raise typer.Exit(0)
    policy = policy.model_copy(
        update={"allowed_users": sorted(set(policy.allowed_users) | {user_id})}
    )
    prefs.telegram = policy
    config.save_prefs(prefs)
    typer.echo(f"Allowed users: {policy.allowed_users}")


@telegram_app.command(name="allow-group")
def allow_group(
    chat_id: Annotated[int, typer.Argument(help="Telegram group chat id to allow.")],
) -> None:
    """Add a group chat id to the Telegram group allow list (global prefs)."""
    prefs = config.load_prefs()
    policy = prefs.telegram or TelegramPolicy()
    if chat_id in policy.group_allowed_chats:
        typer.echo(f"already allowed: {chat_id}")
        raise typer.Exit(0)
    policy = policy.model_copy(
        update={
            "group_allowed_chats": sorted(set(policy.group_allowed_chats) | {chat_id})
        }
    )
    prefs.telegram = policy
    config.save_prefs(prefs)
    typer.echo(f"Allowed groups: {policy.group_allowed_chats}")
