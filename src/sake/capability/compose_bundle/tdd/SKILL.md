---
name: compose:tdd
description: Use when implementing any feature or bug fix, before writing implementation code
hidden: true
---

# compose:tdd — Test-Driven Development

**NO PRODUCTION CODE WITHOUT A FAILING TEST FIRST.**

This is non-negotiable in compose mode. Every change goes through red-green-refactor:

1. **RED.** Write a test that captures the requirement. Run it. **It must fail** for the right reason — the new behaviour doesn't exist yet, not because the test is malformed.
2. **GREEN.** Write the smallest amount of production code that makes the test pass. Resist the urge to write more. Other tests will pull more code out of you.
3. **REFACTOR.** Clean up duplication, naming, structure. Tests stay green.

Repeat per claim from the plan (`[S1]`, `[S2]`, …).

## How to invoke

```
skill name=compose:tdd
```

Load this once at the start of an implementation task; the discipline applies for every claim.

## Anti-patterns

- ❌ "I'll write tests after." No. The test that's hard to write afterwards is the test that catches the bug. Write it now.
- ❌ A test that tests the implementation, not the behaviour. If the test only fails when you change a private helper, it's coupled to the wrong thing.
- ❌ Skipping RED. If you write the production code first and the test passes immediately, you have not verified the test catches the absence of the behaviour. Comment out the production code, run the test, see it fail, restore.
- ❌ Multi-claim test. One claim per test. A test that asserts five things gives a useless failure message.

## Verification

When all the planned claims have green tests, hand off to `compose:review`. Do not skip to `compose:verify` — review is for discipline (does the test actually test the claim?), verify is for evidence (the test suite passes).
