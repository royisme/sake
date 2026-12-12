---
name: compose:review
description: Two-phase code review of a diff against the plan's claims; downgrade-only between phases
hidden: true
---

# compose:review — Two-phase review

Reviewing in two phases keeps the review process honest:

1. **Phase 1 (spec review).** Read the plan + the diff. For each claim `[Sn]`, decide pass/fail based on whether the diff *demonstrates* the claim. No code-quality opinions yet — only "does this satisfy the spec?"
2. **Phase 2 (code quality, optional).** If a phase-1 claim raised a flag (e.g. "passes test but smells brittle"), examine the implementation. Phase 2 is **downgrade-only**: it can flip a phase-1 pass to a fail, but it cannot flip a phase-1 fail to a pass. (Otherwise reviewers re-litigate the spec under cover of style.)

## When to invoke

```
skill name=compose:review
```

Then dispatch a review subagent. The reviewer should have a fresh context — not the same context that wrote the code. Pass it the plan + the diff:

```
subagent agent=general task="Review this diff against the spec: ..."
```

## Reviewer brief (paste this into the dispatch task)

> You are the spec reviewer. For each numbered claim in `<plan>`, answer pass/fail with one-sentence evidence ("the test on line 42 of `test_foo.py` covers `add(1, 2)`, so `[S1]` passes"). Do NOT critique style in phase 1. List any claim where the evidence is indirect or you're unsure — those flow into phase 2. Output a markdown table.

## Anti-patterns

- ❌ Reviewer that rubber-stamps. The reviewer must be willing to flip claims to fail. If every review passes, you're not getting value.
- ❌ Reviewer that nitpicks style in phase 1. Style is phase 2.
- ❌ Phase 2 upgrading a phase-1 fail. The downgrade-only rule exists because pattern-matching to "looks good code" should not paper over an unmet claim.
- ❌ Self-review (the agent that wrote the code reviewing it). Fresh context is the value. Dispatch a subagent.

## Gate

After phase 1 (and phase 2 if it ran): every in-scope claim passes with evidence. If not, the orchestrator goes back to `compose:debug` or back to `compose:tdd` for an additional cycle. The orchestrator does not move to `compose:verify` until all claims pass.
