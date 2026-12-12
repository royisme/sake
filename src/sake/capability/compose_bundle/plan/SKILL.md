---
name: compose:plan
description: Read a spec and produce an explicit, claim-anchored plan before any implementation
hidden: true
---

# compose:plan — Plan before you code

**When to invoke:** at the start of any feature, refactor, or non-trivial bug fix. Skip only when the task is a one-line typo fix or the user explicitly said "just do X."

## What a plan is

A plan is a markdown file under `docs/compose/plans/<short-slug>.md` with:

1. **Spec digest.** A 5-15 line restatement of what the user wants. Quote the user's words for any ambiguous bit.
2. **Numbered claims.** Each claim the deliverable will need to satisfy, tagged `[S1]`, `[S2]`, `[S3]`, … e.g.:
   - `[S1]` `add(1, 2) == 3` for any positive ints.
   - `[S2]` `add` raises `TypeError` for non-numeric input.
   - `[S3]` Public API documented in the module docstring.
3. **Task tree.** Each task lists the claims it covers (`covers: [S1, S2]`) so the spec-reviewer can later check coverage. Tasks are leaves of work — one TDD cycle each.
4. **Out of scope.** Two or three bullets stating what you will NOT do. Prevents scope creep at review time.

## How to invoke

```
skill name=compose:plan
```

Then write the plan file. Do NOT skip to coding. The plan file is the primary deliverable of this step.

## Anti-patterns

- ❌ Plan that just restates the spec. The plan must add structure (claims + task tree).
- ❌ Claims that can't be verified mechanically. "Code is clean" is not a claim. "Type-checker passes with strict mode" is.
- ❌ Plan that lists every refactoring opportunity you noticed. Keep to the user's task.
