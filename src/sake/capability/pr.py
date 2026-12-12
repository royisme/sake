"""Draft pull request adapter boundary."""

import asyncio
import subprocess
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel


class DraftPullRequest(BaseModel):
    """Result returned after draft PR creation."""

    url: str
    title: str
    body: str
    base: str
    head: str
    draft: bool = True


class PrAdapter(Protocol):
    """Mockable draft PR adapter interface."""

    async def create_draft_pr(
        self,
        *,
        repo_root: Path,
        title: str,
        body: str,
        base: str,
        head: str,
    ) -> DraftPullRequest:
        """Create a draft pull request."""
        ...


class GhPrAdapter:
    """GitHub CLI draft PR adapter."""

    async def create_draft_pr(
        self,
        *,
        repo_root: Path,
        title: str,
        body: str,
        base: str,
        head: str,
    ) -> DraftPullRequest:
        """Create a draft PR with `gh pr create`."""
        result = await asyncio.to_thread(
            subprocess.run,
            [
                "gh",
                "pr",
                "create",
                "--draft",
                "--title",
                title,
                "--body",
                body,
                "--base",
                base,
                "--head",
                head,
            ],
            cwd=repo_root,
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip() or result.stdout.strip())
        return DraftPullRequest(
            url=result.stdout.strip(),
            title=title,
            body=body,
            base=base,
            head=head,
        )
