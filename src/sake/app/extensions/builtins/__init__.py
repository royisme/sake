"""Built-in extensions shipped with the app."""

from sake.app.extensions.builtins.memory_extractor import (
    setup as memory_extractor_setup,
)
from sake.app.extensions.builtins.prompt_suggest import setup as prompt_suggest_setup
from sake.app.extensions.manager import SetupFn

BUILTIN_EXTENSIONS: tuple[tuple[str, SetupFn], ...] = (
    ("prompt_suggest", prompt_suggest_setup),
    ("memory_extractor", memory_extractor_setup),
)

__all__ = ["BUILTIN_EXTENSIONS"]
