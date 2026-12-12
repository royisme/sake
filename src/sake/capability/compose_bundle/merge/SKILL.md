---
name: compose:merge
description: Final commit + merge with a clean diff, descriptive message, and verification cited
hidden: true
---

# compose:merge — Land the work

Merge is the final step. By this point: every claim passes review, every test passes verify, the diff is minimal. Now ship it.

## Checklist

- [ ] `git diff` is clean to read top-to-bottom (no stray prints, no commented-out blocks, no unrelated reformats).
- [ ] `git status` shows only intended files.
- [ ] The commit message:
  - First line ≤72 chars, present-tense, imperative ("add foo command", not "added foo command" or "adds the foo command").
  - Body explains the *why* — what problem this solves, what the spec was. Not a paraphrase of the diff.
  - Final line cites verify evidence: `Gate green: pytest -q (642 passed) | ruff (clean) | pyright (0 errors)`.
- [ ] The branch is up to date with the target (rebase if behind).

## How to invoke

```
skill name=compose:merge
```

Once per merge.

## Anti-patterns

- ❌ "WIP" / "fix" / "more changes" commit messages. The commit message is the only thing future-you reads in 6 months.
- ❌ Force-push to a shared branch without coordination.
- ❌ Merging while verify is red. Don't.
- ❌ Squashing away the structure if the change actually has multiple logical parts. Two commits beat one bad merge commit.

## After merge

Surface a final summary to the user:

> Merged: `<commit-sha-or-pr-link>`. Verify: `pytest -q` (X passed). Plan: `<plan-file>`. <one-sentence what-shipped>.

Then stop. Do not continue working unless the user starts a new task.
