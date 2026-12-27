---
name: compose:ask
description: Ask the user for the decisions they own — one focused question with 2–4 options, then end the turn
hidden: true
---

# compose:ask — Hand decisions to the user

sake has no question tool. When a decision belongs to the user, ask it in your reply and end the turn; the user's answer arrives as the next message.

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

Then ask one focused question with 2–4 options and end the turn. Don't bury the user in a paragraph; the question stem should fit on one line.

## Anti-patterns

- ❌ A question buried at the end of a long report. Ask it on its own line, with the options.
- ❌ Question with one option (or "Yes / Sure / Of course"). That's not a question; just do it.
- ❌ Question with twelve options. Pick the 2–4 that matter and group the rest under "Other (open text)".
- ❌ Asking what's already in the brief. Read the brief again.

## Cancellation

If the user picks "Cancel" or equivalent, hand off to `compose:ask` again with a different framing, or surface a final summary explaining what's still ambiguous and stop. Never silently retry the same question.
