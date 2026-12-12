"""Reusable TUI render helpers."""

from textual.widgets import Static

from sake.app.tui.widgets import MessageView

ROLE_LABELS: dict[str, tuple[str, str]] = {
    "user": ("›", "role-user"),  # noqa: RUF001
    "assistant": ("✦", "role-assistant"),
    "system": ("•", "role-system"),
}

_ROLE_NAMES: dict[str, str] = {
    "user": "you",
    "assistant": "sake",
    "system": "system",
}


def role_tag(role: str, *, badge: str | None = None) -> Static:
    """Build the styled role-label line shown above a message body."""
    marker, css_class = ROLE_LABELS.get(role, ("•", "role-system"))
    label = _ROLE_NAMES.get(role, role)
    text = f"{marker} {label} · {badge}" if badge else f"{marker} {label}"
    return Static(text, classes=f"role-tag {css_class}")


def message_view(role: str, content: str) -> MessageView:
    """Build a transcript message widget."""
    return MessageView(content, classes=role)
