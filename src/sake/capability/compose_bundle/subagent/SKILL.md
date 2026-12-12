---
name: compose:subagent
description: Dispatch a fresh-context subagent for an isolated piece of work — implementation, review, or research
hidden: true
---

# compose:subagent — Dispatch fresh-context work

The orchestrator's leverage is dispatching subagents. Each subagent runs with a fresh context, focused on one task, and returns a result. The orchestrator decides what to do with the result.

## When to dispatch

- **Implementer:** "implement task `[Tn]` from the plan; follow `compose:tdd`."
- **Reviewer:** "review this diff against `[S1..Sn]`; follow `compose:review` phase 1."
- **Code-quality reviewer:** "examine the implementation of `[Tn]` for brittleness; phase 2."
- **Researcher:** "find every callsite of `foo()` and report which files import it."

Don't dispatch for trivial work — you can read three files yourself faster than dispatching.

## How to invoke

```
skill name=compose:subagent
```

Then use the `subagent` tool. The compose orchestrator's allowed agents are subagent-mode entries (primary agents like `compose` itself are excluded by C1's dispatcher guard).

## Briefing

Subagents cannot discover hidden compose skills (`compose:tdd` etc.) on their own. Pass the relevant skill name in the task brief:

```
subagent agent=general task="Implement [T1]. Follow compose:tdd: load it via `skill name=compose:tdd` first, then write a failing test for [S1] before any implementation code. ..."
```

## Anti-patterns

- ❌ Dispatching the same task twice with no change. Either the brief was insufficient (fix it) or the result is fine (use it).
- ❌ Dispatching with the entire conversation context. The point is a fresh context — pass only what the subagent needs.
- ❌ Letting the subagent claim completion. The orchestrator decides completion based on the subagent's evidence + verify + review.
- ❌ Dispatching a primary agent. The dispatcher refuses; this is by design.

## Gate

After every subagent return: did it produce evidence? If yes, advance. If no (the subagent stopped without doing the work), inspect the failure mode — bad brief, missing tool, environment issue — and either retry with a better brief or escalate via `compose:ask`.
