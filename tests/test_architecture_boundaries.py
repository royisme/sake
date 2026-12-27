"""AST layer-boundary gate for ``src/sake`` (swarm.md §2).

Walks every ``ast.Import``/``ast.ImportFrom`` node — including imports inside
function bodies and ``if TYPE_CHECKING`` blocks — and enforces the hard
dependency invariants:

- ``sake.provider.*``, ``sake.agent.*``, ``sake.session.*``, and
  ``sake.capability.*`` never import ``textual``, ``typer``, or
  ``prompt_toolkit`` — the core runtime and capability layers stay UI-free.
- ``sake.agent.*`` never imports ``sake.capability``, ``sake.host``,
  ``sake.swarm``, ``sake.app``, or ``sake.server``.
- ``sake.host.*`` never imports ``sake.swarm``, ``sake.app``, or ``sake.server``.
- ``sake.swarm.*`` (once created) never imports ``sake.app`` or ``sake.server``.
- ``sake.server.*`` never imports ``sake.app``.
- ``sake.eval.*`` and ``sake.evolve.*`` never import ``sake.app``, ``sake.server``,
  or ``sake.swarm``; lower layers never import either package, and ``sake.eval``
  never imports ``sake.evolve``.
- ``sake.app.inline.*`` (the primary-buffer UI) never imports ``textual`` or
  ``sake.app.tui`` — it must stay alt-screen-free and fast to start.

Top-level ``sake`` modules (``config.py``, ``cli.py``, ...) are composition
roots/front-ends and are not restricted.
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "sake"

UI_FRAMEWORKS: tuple[str, ...] = ("textual", "typer", "prompt_toolkit")

FORBIDDEN: dict[str, tuple[str, ...]] = {
    "sake.provider": (
        *UI_FRAMEWORKS,
        "sake.agent",
        "sake.session",
        "sake.capability",
        "sake.host",
        "sake.swarm",
        "sake.app",
        "sake.server",
        "sake.eval",
        "sake.evolve",
    ),
    "sake.agent": (
        *UI_FRAMEWORKS,
        "sake.capability",
        "sake.host",
        "sake.swarm",
        "sake.app",
        "sake.server",
        "sake.eval",
        "sake.evolve",
    ),
    "sake.session": (
        *UI_FRAMEWORKS,
        "sake.capability",
        "sake.host",
        "sake.swarm",
        "sake.app",
        "sake.server",
        "sake.eval",
        "sake.evolve",
    ),
    "sake.capability": (
        *UI_FRAMEWORKS,
        "sake.host",
        "sake.swarm",
        "sake.app",
        "sake.server",
        "sake.eval",
        "sake.evolve",
    ),
    "sake.host": ("sake.swarm", "sake.app", "sake.server", "sake.eval", "sake.evolve"),
    "sake.swarm": ("sake.app", "sake.server", "sake.eval", "sake.evolve"),
    "sake.eval": ("sake.app", "sake.server", "sake.swarm", "sake.evolve"),
    "sake.evolve": ("sake.app", "sake.server", "sake.swarm"),
    "sake.server": ("sake.app",),
    "sake.app.inline": ("textual", "sake.app.tui"),
}


def _forbidden_for(package: str) -> tuple[str, ...]:
    """The layer rule for ``package``; longest matching prefix wins."""
    best = ""
    for key in FORBIDDEN:
        if (package == key or package.startswith(f"{key}.")) and len(key) > len(best):
            best = key
    return FORBIDDEN.get(best, ())


def _resolve_relative(node: ast.ImportFrom, package: str) -> str:
    """Resolve a relative ``ImportFrom`` to an absolute module name.

    ``node.level`` walks up from the module's own package. When the walk
    overflows the top of ``package`` (deeper-than-package source), anchor the
    remainder at the root package instead of dropping the import.
    """
    parts = package.split(".")
    base_parts = parts[: len(parts) - (node.level - 1)] if node.level > 1 else parts
    if not base_parts:
        return f"{parts[0]}.{node.module}" if node.module else parts[0]
    base = ".".join(base_parts)
    return f"{base}.{node.module}" if node.module else base


def _imported_modules(node: ast.AST, package: str) -> list[str]:
    """Absolute module names one import node pulls in."""
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if not isinstance(node, ast.ImportFrom):
        return []
    if node.level > 0:
        resolved = _resolve_relative(node, package)
        # ``from .. import app`` (module=None) names submodules in ``names``.
        return [resolved] + [f"{resolved}.{alias.name}" for alias in node.names]
    if not node.module:
        return []
    # ``from sake import host`` pulls in ``sake.host`` as well.
    return [node.module] + [f"{node.module}.{alias.name}" for alias in node.names]


def violations_in(source: str, *, package: str) -> list[str]:
    """Forbidden imports in one module source, at any nesting depth."""
    forbidden = _forbidden_for(package)
    if not forbidden:
        return []
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        modules = _imported_modules(node, package)
        if not modules:
            continue
        lineno = getattr(node, "lineno", 0)
        for module in modules:
            for prefix in forbidden:
                if module == prefix or module.startswith(f"{prefix}."):
                    found.append(f"line {lineno}: imports {module}")
    return found


def test_repo_respects_layer_boundaries() -> None:
    offenders: list[str] = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        parts = path.relative_to(SRC_ROOT).parts
        if len(parts) < 2:
            continue  # top-level sake modules are composition roots
        package = "sake." + ".".join(parts[:-1])
        for violation in violations_in(path.read_text(), package=package):
            offenders.append(f"{path.relative_to(SRC_ROOT)} {violation}")
    assert not offenders, "layer-boundary violations:\n" + "\n".join(offenders)


def test_boundary_check_catches_function_body_import() -> None:
    source = (
        "async def f():\n    from sake.host import AgentHost\n    return AgentHost\n"
    )
    violations = violations_in(source, package="sake.agent")
    assert violations and "line 2" in violations[0]


def test_boundary_check_catches_relative_and_type_checking_imports() -> None:
    relative = "if TYPE_CHECKING:\n    from ..host.runtime import AgentHost\n"
    assert violations_in(relative, package="sake.agent")
    from_sake = "from sake import server\n"
    assert violations_in(from_sake, package="sake.host")


def test_boundary_check_expands_moduleless_relative_imports() -> None:
    assert violations_in("from .. import app\n", package="sake.host")
    assert violations_in("def f():\n    from .. import app\n", package="sake.agent")


def test_boundary_check_anchors_deep_relative_imports_at_root() -> None:
    assert violations_in("from ...app import build\n", package="sake.agent")
    assert violations_in("from ...app import build\n", package="sake.agent.harness")


def test_boundary_check_matches_longest_prefix_rule() -> None:
    assert violations_in("from sake.app import build\n", package="sake.agent.harness")
    assert violations_in(
        "from sake.server import AcpServer\n", package="sake.host.control"
    )


def test_boundary_check_allows_intra_and_lower_packages() -> None:
    source = (
        "from sake.agent.loop import LoopConfig\n"
        "def f():\n"
        "    from sake.agent.runtime import RuntimeSession\n"
        "    return RuntimeSession\n"
    )
    assert violations_in(source, package="sake.agent") == []
    # host may import agent but not app/server/swarm.
    assert (
        violations_in("from sake.agent.harness import X\n", package="sake.host") == []
    )
    assert (
        violations_in(
            "from sake.capability.git_worktree import GitWorktreeManager\n",
            package="sake.eval",
        )
        == []
    )


def test_boundary_check_enforces_eval_isolation() -> None:
    for forbidden in ("app", "server", "swarm", "evolve"):
        assert violations_in(f"from sake.{forbidden} import X\n", package="sake.eval")
    for lower in (
        "sake.agent",
        "sake.session",
        "sake.capability",
        "sake.host",
        "sake.swarm",
    ):
        assert violations_in("from sake.eval import EvalRunner\n", package=lower)


def test_boundary_check_enforces_evolve_isolation() -> None:
    for forbidden in ("app", "server", "swarm"):
        assert violations_in(f"from sake.{forbidden} import X\n", package="sake.evolve")
    for lower in (
        "sake.agent",
        "sake.session",
        "sake.capability",
        "sake.host",
        "sake.swarm",
        "sake.eval",
    ):
        assert violations_in("from sake.evolve import Distiller\n", package=lower)
    for allowed in (
        "sake.eval.models",
        "sake.session.query",
        "sake.agent.runtime.tape",
    ):
        assert violations_in(f"from {allowed} import X\n", package="sake.evolve") == []


def test_inline_ui_never_imports_textual_or_tui() -> None:
    """The primary-buffer UI owns no Textual/alt-screen dependency."""
    inline_root = SRC_ROOT / "app" / "inline"
    offenders = [
        f"{path.relative_to(SRC_ROOT)} {violation}"
        for path in sorted(inline_root.rglob("*.py"))
        for violation in violations_in(path.read_text(), package="sake.app.inline")
    ]
    assert not offenders, "inline UI must stay Textual-free:\n" + "\n".join(offenders)


def test_boundary_check_enforces_ui_free_core() -> None:
    for core_pkg in (
        "sake.provider",
        "sake.agent",
        "sake.session",
        "sake.capability",
    ):
        for ui_pkg in UI_FRAMEWORKS:
            assert violations_in(f"import {ui_pkg}\n", package=core_pkg)
            assert violations_in(f"from {ui_pkg}.app import X\n", package=core_pkg)
