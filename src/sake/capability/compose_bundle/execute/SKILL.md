---
name: compose:execute
description: Apply a planned task — implement, run, observe — once a plan + TDD discipline is in place
hidden: true
---

# compose:execute — Apply a planned task

Execute is the verb between plan and verify. It loads no new methodology — that's plan, TDD, review, verify. Execute is the wrapper for one task's actual work, with a checklist that catches the common failure modes.

## Checklist

Before claiming a task is done:

- [ ] The plan task `[Tn]` covers claims `[Sa, Sb, …]`. Every claim has a green test (TDD discipline).
- [ ] The diff is minimal and focused on `[Tn]`. No drive-by reformats, no scope creep.
- [ ] You ran the verify command for the file(s) you touched (e.g. `pytest tests/test_foo.py -q`). The full-suite verify happens at `compose:verify`.
- [ ] The git status is clean (no stray files, no leftover prints, no commented-out blocks).

## When to invoke

```
skill name=compose:execute
```

Once per task. Re-load if the task spans many sub-pieces and you want the checklist front-of-mind.

## Anti-patterns

- ❌ Editing files unrelated to `[Tn]`. Note them for a follow-up; don't bundle.
- ❌ "Let me also fix this typo I noticed." That's a new task. Add it to the plan or skip.
- ❌ Claiming a task done without running its tests. Run them.
- ❌ Skipping execute and going straight from plan to verify. Execute carries the discipline that catches scope creep.

## Hand-off

When the task is done by this checklist: hand off to `compose:review` (for the diff) or back to the orchestrator to pick the next task.
