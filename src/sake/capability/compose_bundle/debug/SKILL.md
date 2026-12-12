---
name: compose:debug
description: Systematic debugging when a test fails or verify is red — narrow, isolate, fix the root cause
hidden: true
---

# compose:debug — Systematic debugging

When a test fails or verify is red, the temptation is to guess and patch. Resist. Compose-mode debugging is systematic:

1. **Read the failure.** What does the test assert? What does the actual output show? Quote both.
2. **Reproduce minimally.** Can you reproduce in a 1-test, 1-input call? If not, narrow until you can.
3. **Bisect the cause.** Walk the call chain from the failing assertion backwards. Which function returned the wrong value? Print or log there. (Or use a debugger if interactive.)
4. **Form a hypothesis.** State in one sentence what you think is wrong: "the cache key omits the locale; two different locales hit the same cache slot."
5. **Test the hypothesis.** Confirm with one targeted check (a print, a unit test, a code read). If wrong, go back to step 4.
6. **Fix at the root.** Patch the cause, not the symptom. If the symptom is "test on line 42 fails," the fix is rarely "tweak line 42."
7. **Re-run.** The fixed test passes; the rest stay green.

## When to invoke

```
skill name=compose:debug
```

Whenever a test goes red and the cause is non-obvious (more than 30 seconds of "huh?").

## Anti-patterns

- ❌ Guess-and-patch. Each guess that doesn't fix it ALSO doesn't teach you anything; the next guess has the same odds.
- ❌ Tweaking the assertion until it passes. The test catches a regression — making the test pass while the regression remains is silently shipping the bug.
- ❌ Stopping at the first plausible cause. "Could be" is a hypothesis, not a diagnosis. Confirm.
- ❌ Adding a try/except around the failing line. That's not debugging; that's hiding the bug.

## Hand-off

When the failing test is green AND you can articulate the root cause in a sentence: hand off to `compose:verify` to confirm the wider suite is clean.
