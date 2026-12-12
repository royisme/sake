"""Private mutable loop state."""

from dataclasses import dataclass, field

from sake.agent.loop.types import LoopStep


@dataclass
class LoopState:
    """Mutable per-run step and visible text accumulator."""

    steps: list[LoopStep] = field(default_factory=list)
    visible_text: list[str] = field(default_factory=list)

    def record_step(self, step: LoopStep) -> None:
        """Record a completed provider step."""
        self.steps.append(step)
        if step.assistant_text:
            self.visible_text.append(step.assistant_text)

    @property
    def assistant_text(self) -> str:
        """Return all visible assistant text emitted by completed steps."""
        return "".join(self.visible_text)
