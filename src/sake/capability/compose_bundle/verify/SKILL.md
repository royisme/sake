---
name: compose:verify
description: Run the verification commands and capture the output as evidence before claiming completion
hidden: true
---

# compose:verify — Evidence before claims

Claim completion only with fresh verification evidence.

"Should pass," "looks correct," "I think the tests run" are not evidence. The evidence is the output of the verification commands you just ran in this session, captured in the tool log.

## What "verification" means

Read the project's docs (`CLAUDE.md`, `AGENTS.md`, `Makefile`, etc.) for the canonical verify recipe. If undefined, ask via `compose:ask`. Common shapes:

- Python: `pytest -q`, optionally `ruff check .`, `pyright src/<pkg>`.
- TypeScript: `pnpm test`, `tsc --noEmit`.
- Generic: `make verify` or `make test`.

## How to invoke

```
skill name=compose:verify
```

Then run the verify commands via the `bash` tool. Capture the exit codes and the tail of the output. Cite both in your completion message.

## Output format

End the verification turn with a one-line summary:

```
verify: pytest -q (exit 0, 642 passed) | ruff check . (exit 0) | pyright (0 errors)
```

If anything fails, the work is not complete. Hand off to `compose:debug`.

## Anti-patterns

- ❌ "Should be passing." Then RUN it. The cost is one tool call.
- ❌ Citing old verification output from earlier in the session. Verification must be FRESH (after the most recent code change).
- ❌ Subset of the suite. "All my tests pass" when you ran `pytest tests/test_foo.py` is not evidence the project is green.
- ❌ Skipping verify because reviewers approved. Reviewers approve discipline; verify confirms reality.

## Gate

`compose:verify` is the last step before `compose:merge` (or before stopping if no merge step is in scope). If verify fails, the orchestrator either fixes and re-verifies, or surfaces the failure to the user via `compose:ask`. Do not stop with a red gate.
