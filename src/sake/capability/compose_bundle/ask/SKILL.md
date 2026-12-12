---
name: compose:ask
description: Route every user-facing decision through the AskUser tool — never stop the loop with a question
hidden: true
---

# compose:ask — Route decisions through the tool

The compose orchestrator is autonomous; it cannot afford to stop the loop with a natural-language question and wait. The user can't answer a question you didn't surface through the tool — the harness will hang.

**Every decision the user owns goes through the `ask` tool.**

## What counts as a user decision

- Architectural choices not specified in the brief ("REST or GraphQL?").
- Trade-offs the brief is silent on ("optimise for speed or readability?").
- Ambiguous requirements ("you said `merge` — git merge or list merge?").
- Anything that would be embarrassing to guess wrong on.

What does NOT need an ask:

- Style choices defined by the project's lint config.
- Internal refactor decisions invisible to the user.
- Anything the brief is explicit about.

## How to invoke

```
skill name=compose:ask
```

Then call the `ask` / `AskUser` tool with a focused question and 2–4 options. Don't bury the user in a paragraph; the question stem should fit on one line.

## Anti-patterns

- ❌ "Let me know if you want X" in prose. The user's reply might never come — the loop already stopped. ASK via the tool.
- ❌ Question with one option (or "Yes / Sure / Of course"). That's not a question; just do it.
- ❌ Question with twelve options. Pick the 2–4 that matter and group the rest under "Other (open text)".
- ❌ Asking what's already in the brief. Read the brief again.

## Cancellation

If the user picks "Cancel" or equivalent, hand off to `compose:ask` again with a different framing, or surface a final summary explaining what's still ambiguous and stop. Never silently retry the same question.
