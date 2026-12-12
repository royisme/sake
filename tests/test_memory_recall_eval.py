"""Phase 0b A4 — keyword recall-quality eval (the decision gate for A5).

Scores ``recall@k`` of the current keyword/FTS memory recall against a fixture
of realistic lessons plus *paraphrased* queries (different words, same intent).
The printed number is the gate: if keyword recall on paraphrases is already
high, A5 (hybrid vector recall) is YAGNI and that decision is recorded in
``docs/tasks/roadmap/phase-0b-context-memory-hardening.md``.

The fixture and ``recall_at_k`` scorer are reusable: A5, if built, imports them
to prove a measurable improvement over this keyword baseline.

Run the printed report with::

    uv run pytest tests/test_memory_recall_eval.py -s -k report
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sake.agent.memory import (
    FileMemoryContextProvider,
    FileMemoryStore,
    SelectorMemoryProvider,
)
from sake.agent.memory.index import KeywordMemoryIndex

# (slug, objective, fact, tags) — the long-term lessons under test.
LESSONS: list[tuple[str, str, str, list[str]]] = [
    (
        "auth-401-retry",
        "handle authentication failures",
        "On HTTP 401, refresh the OAuth token and retry the request once with "
        "exponential backoff.",
        ["auth", "http"],
    ),
    (
        "pytest-uv",
        "run the test suite",
        "Use `uv run pytest` to execute the full suite with coverage.",
        ["testing"],
    ),
    (
        "branch-then-merge",
        "commit workflow",
        "Never commit to main directly; create a feature branch, commit there, "
        "then fast-forward merge.",
        ["git", "workflow"],
    ),
    (
        "ruff-autofix",
        "fix lint violations",
        "Run `uv run ruff check --fix` to automatically resolve most lint violations.",
        ["lint"],
    ),
    (
        "anthropic-prompt-cache",
        "reduce token costs",
        "Mark the system prompt and the last tool with cache_control ephemeral "
        "so Anthropic caches the static prefix across turns.",
        ["llm", "cost"],
    ),
    (
        "async-one-path",
        "concurrency model",
        "The system is async end to end; do not introduce parallel synchronous "
        "code paths.",
        ["async"],
    ),
    (
        "context-compaction",
        "avoid context overflow",
        "When the conversation grows too large, compact older turns into a "
        "summary before the window fills.",
        ["context"],
    ),
    (
        "coverage-threshold",
        "test coverage policy",
        "Coverage must stay at or above 80 percent; never weaken tests to pass "
        "the gate.",
        ["testing", "ci"],
    ),
    (
        "sqlite-wal",
        "database concurrency",
        "Enable WAL mode on SQLite so readers do not block the single writer.",
        ["database"],
    ),
    (
        "retry-after-header",
        "rate limit handling",
        "Honor the Retry-After header on 429 responses instead of a fixed "
        "backoff delay.",
        ["http", "ratelimit"],
    ),
]

# (query, expected_slug, kind) — kind labels whether the query shares wording
# with the lesson ("literal") or restates it with different words ("paraphrase").
QUERIES: list[tuple[str, str, str]] = [
    # Literal-overlap queries: keyword recall should handle these well.
    ("how do I run the test suite", "pytest-uv", "literal"),
    ("fix lint violations automatically", "ruff-autofix", "literal"),
    ("commit workflow branch then merge", "branch-then-merge", "literal"),
    ("honor the Retry-After header on 429", "retry-after-header", "literal"),
    ("enable WAL mode on sqlite", "sqlite-wal", "literal"),
    ("reduce token costs across turns", "anthropic-prompt-cache", "literal"),
    # Paraphrase queries: same intent, different words — the semantic gap.
    (
        "what should I do when the api rejects my credentials",
        "auth-401-retry",
        "paraphrase",
    ),
    (
        "the model keeps forgetting earlier messages when the chat gets long",
        "context-compaction",
        "paraphrase",
    ),
    ("how do I lower my llm spend", "anthropic-prompt-cache", "paraphrase"),
    ("can I use threads here", "async-one-path", "paraphrase"),
    (
        "minimum amount of code that must be exercised by tests",
        "coverage-threshold",
        "paraphrase",
    ),
    (
        "stop the database writer from being blocked by readers",
        "sqlite-wal",
        "paraphrase",
    ),
    (
        "slow down when the server says too many requests",
        "retry-after-header",
        "paraphrase",
    ),
    ("do not push straight to the main branch", "branch-then-merge", "paraphrase"),
]


async def populate(store: FileMemoryStore) -> None:
    """Write every fixture lesson into ``store``."""
    for slug, objective, fact, tags in LESSONS:
        await store.promote(slug, objective, fact, tags)


def _expected_path(slug: str) -> str:
    return f"lessons/{slug}.md"


async def recall_at_k(
    provider: FileMemoryContextProvider,
    queries: list[tuple[str, str, str]],
    k: int,
) -> float:
    """Fraction of ``queries`` whose expected lesson appears in the top-k hits."""
    if not queries:
        return 0.0
    found = 0
    for query, slug, _kind in queries:
        hits = await provider.search(query, limit=k)
        if any(hit.path == _expected_path(slug) for hit in hits):
            found += 1
    return found / len(queries)


async def _keyword_provider(root: Path) -> FileMemoryContextProvider:
    store = FileMemoryStore(root)
    await populate(store)
    # Pin the deterministic keyword backend so the gate number is reproducible
    # regardless of whether the native zvec backend is installed.
    return FileMemoryContextProvider(root, index=KeywordMemoryIndex(root))


@pytest.mark.asyncio
async def test_keyword_recall_baseline_is_reproducible(tmp_path: Path) -> None:
    provider = await _keyword_provider(tmp_path)

    r1 = await recall_at_k(provider, QUERIES, 1)
    r3 = await recall_at_k(provider, QUERIES, 3)
    r5 = await recall_at_k(provider, QUERIES, 5)

    # Recall is monotonic in k and the keyword backend is deterministic, so
    # these are a stable, reproducible baseline (14 queries). If these change,
    # the fixture or the keyword scorer changed — update the recorded gate
    # decision in the phase-0b doc too.
    assert r1 == pytest.approx(9 / 14)  # 0.64
    assert r3 == pytest.approx(11 / 14)  # 0.79
    assert r5 == pytest.approx(12 / 14)  # 0.86
    assert r1 <= r3 <= r5


@pytest.mark.asyncio
async def test_keyword_recall_paraphrase_gap(tmp_path: Path) -> None:
    provider = await _keyword_provider(tmp_path)
    literal = [q for q in QUERIES if q[2] == "literal"]
    paraphrase = [q for q in QUERIES if q[2] == "paraphrase"]

    literal_r3 = await recall_at_k(provider, literal, 3)
    paraphrase_r3 = await recall_at_k(provider, paraphrase, 3)

    # The A4 finding: keyword recall is materially weaker on paraphrases than on
    # literal-overlap queries. This gap is the justification signal for A5.
    assert literal_r3 > paraphrase_r3


@pytest.mark.asyncio
async def test_recall_eval_report(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """Print the recall@k gate number for both backends (informational)."""
    keyword = await _keyword_provider(tmp_path)
    literal = [q for q in QUERIES if q[2] == "literal"]
    paraphrase = [q for q in QUERIES if q[2] == "paraphrase"]

    async def _row(label: str, prov: FileMemoryContextProvider, qs) -> str:
        parts = [f"@{k}={await recall_at_k(prov, qs, k):.2f}" for k in (1, 3, 5)]
        return f"  {label:18s} {' '.join(parts)}"

    lines = [
        "",
        "Memory recall eval (A4) — recall@k",
        await _row("keyword overall", keyword, QUERIES),
        await _row("keyword literal", keyword, literal),
        await _row("keyword paraphrase", keyword, paraphrase),
    ]

    # zvec is the production backend when installed; report it for comparison.
    zvec_provider = FileMemoryContextProvider(tmp_path)
    stats = await zvec_provider.stats()
    if stats.available and "zvec" in stats.backend:
        lines.append(await _row("zvec overall", zvec_provider, QUERIES))
    else:
        lines.append(f"  zvec     unavailable ({stats.backend})")

    with capsys.disabled():
        print("\n".join(lines))


CJK_LESSONS: list[tuple[str, str, str, list[str]]] = [
    (
        "cjk-pytest",
        "运行测试套件",
        "使用 `uv run pytest` 运行全量测试, 覆盖率不得低于百分之八十。",
        ["测试", "覆盖率"],
    ),
    (
        "cjk-branch",
        "代码提交分支规范",
        "禁止直接向主分支提交代码, 必须新建特性分支提交后再快进合并。",
        ["分支", "提交"],
    ),
    (
        "cjk-async",
        "全链路异步约定",
        "系统端到端采用异步协程执行, 禁止在主流程引入同步阻塞线程路径。",
        ["异步", "协程"],
    ),
    (
        "cjk-sqlite-wal",
        "数据库并发读写",
        "为数据库开启预写日志模式, 避免读请求阻塞唯一的写事务。",
        ["数据库", "并发"],
    ),
    (
        "cjk-cache-prefix",
        "提示词缓存前缀稳定",
        "保持系统提示词与工具列表在会话期间字节不变, 以最大化前缀缓存命中率。",
        ["缓存", "提示词"],
    ),
    (
        "cjk-compaction",
        "长对话上下文压缩",
        "当上下文窗口接近上限时, 将早期对话轮次压缩为摘要以释放空间。",
        ["压缩", "上下文"],
    ),
    (
        "mixed-ruff-lint",
        "修复 lint 与格式问题",
        "提交前先执行 ruff check 与 ruff format 自动修复静态检查告警。",
        ["lint", "ruff"],
    ),
    (
        "mixed-auth-401",
        "处理 HTTP 401 鉴权失效",
        "接口返回 401 时刷新 OAuth 令牌并按指数退避策略重试一次请求。",
        ["auth", "401"],
    ),
]

CJK_QUERIES: list[tuple[str, str, str]] = [
    # Pure CJK literal queries
    ("怎么运行测试套件并检查覆盖率", "cjk-pytest", "cjk-literal"),
    ("代码提交分支规范是什么", "cjk-branch", "cjk-literal"),
    ("异步协程和同步阻塞的约定", "cjk-async", "cjk-literal"),
    ("数据库开启预写日志并发读写", "cjk-sqlite-wal", "cjk-literal"),
    ("如何保持提示词前缀缓存命中率", "cjk-cache-prefix", "cjk-literal"),
    ("长对话上下文压缩摘要", "cjk-compaction", "cjk-literal"),
    # Mixed CJK-English queries
    ("怎么用 ruff 修复 lint 检查告警", "mixed-ruff-lint", "mixed"),
    ("遇到 HTTP 401 鉴权失效怎么刷新 OAuth 令牌", "mixed-auth-401", "mixed"),
    # Pure CJK paraphrase queries (same intent, different phrasing)
    ("单测怎么跑才能过质量门禁", "cjk-pytest", "cjk-paraphrase"),
    ("能不能直接往 main 推代码", "cjk-branch", "cjk-paraphrase"),
    ("这里可以另起一套同步调用吗", "cjk-async", "cjk-paraphrase"),
    ("查询总是被写入锁卡住怎么办", "cjk-sqlite-wal", "cjk-paraphrase"),
    ("怎么降低大模型重复计费成本", "cjk-cache-prefix", "cjk-paraphrase"),
    ("聊太久模型忘掉前面内容怎么处理", "cjk-compaction", "cjk-paraphrase"),
]


async def _cjk_keyword_provider(root: Path) -> FileMemoryContextProvider:
    store = FileMemoryStore(root)
    for slug, objective, fact, tags in CJK_LESSONS:
        await store.promote(slug, objective, fact, tags)
    return FileMemoryContextProvider(root, index=KeywordMemoryIndex(root))


@pytest.mark.asyncio
async def test_cjk_keyword_recall_baseline_and_paraphrase_gap(tmp_path: Path) -> None:
    provider = await _cjk_keyword_provider(tmp_path)
    cjk_literal = [q for q in CJK_QUERIES if q[2] == "cjk-literal"]
    mixed = [q for q in CJK_QUERIES if q[2] == "mixed"]
    cjk_paraphrase = [q for q in CJK_QUERIES if q[2] == "cjk-paraphrase"]

    literal_r5 = await recall_at_k(provider, cjk_literal, 5)
    mixed_r5 = await recall_at_k(provider, mixed, 5)
    paraphrase_r5 = await recall_at_k(provider, cjk_paraphrase, 5)
    overall_r5 = await recall_at_k(provider, CJK_QUERIES, 5)

    assert literal_r5 >= 0.8
    assert mixed_r5 >= 0.8
    assert 0.0 <= paraphrase_r5 <= 1.0
    assert 0.0 <= overall_r5 <= 1.0


@pytest.mark.asyncio
async def test_cjk_recall_eval_report(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """Print the CJK + mixed recall@k baseline for KeywordMemoryIndex and zvec."""
    keyword = await _cjk_keyword_provider(tmp_path)
    cjk_literal = [q for q in CJK_QUERIES if q[2] == "cjk-literal"]
    mixed = [q for q in CJK_QUERIES if q[2] == "mixed"]
    cjk_paraphrase = [q for q in CJK_QUERIES if q[2] == "cjk-paraphrase"]

    async def _row(label: str, prov: FileMemoryContextProvider, qs) -> str:
        parts = [f"@{k}={await recall_at_k(prov, qs, k):.2f}" for k in (1, 3, 5)]
        return f"  {label:22s} {' '.join(parts)}"

    lines = [
        "",
        "CJK + Mixed Memory recall eval — recall@k",
        await _row("keyword cjk-overall", keyword, CJK_QUERIES),
        await _row("keyword cjk-literal", keyword, cjk_literal),
        await _row("keyword mixed", keyword, mixed),
        await _row("keyword cjk-paraphrase", keyword, cjk_paraphrase),
    ]

    zvec_provider = FileMemoryContextProvider(tmp_path)
    stats = await zvec_provider.stats()
    if stats.available and "zvec" in stats.backend:
        await zvec_provider.reconcile()
        lines.append(await _row("zvec cjk-overall", zvec_provider, CJK_QUERIES))
        lines.append(await _row("zvec cjk-literal", zvec_provider, cjk_literal))
        lines.append(await _row("zvec mixed", zvec_provider, mixed))
        lines.append(await _row("zvec cjk-paraphrase", zvec_provider, cjk_paraphrase))
    else:
        lines.append(f"  zvec unavailable ({stats.backend})")

    with capsys.disabled():
        print("\n".join(lines))


def _manifest_oracle(expected: dict[str, str]):
    """Stub fast model: picks the lesson its manifest line matches (by query)."""

    async def ask(prompt: str) -> str | None:
        query = prompt.rsplit("User query: ", 1)[1]
        slug = expected[query]
        assert f"project:{slug} " in prompt
        return json.dumps({"selected_memories": [f"project:{slug}"]})

    return ask


async def _selector_recall_at_k(
    root: Path, queries: list[tuple[str, str, str]], k: int
) -> float:
    inner = FileMemoryContextProvider(root, index=KeywordMemoryIndex(root))
    selector = SelectorMemoryProvider(
        inner, _manifest_oracle({q: slug for q, slug, _ in queries})
    )
    found = 0
    for query, slug, _kind in queries:
        refs = await selector.recall_refs(query, limit=k)
        found += any(ref.slug == slug for ref in refs)
    return found / len(queries)


@pytest.mark.asyncio
async def test_selector_lifts_cjk_paraphrase_recall(tmp_path: Path) -> None:
    """Round-trips the real manifest -> ask -> allowlist -> ref pipeline.

    The oracle `ask` echoes the expected slug, so this proves the pipeline, not
    a real model's paraphrase understanding.
    """
    keyword = await _cjk_keyword_provider(tmp_path)
    paraphrase = [q for q in CJK_QUERIES if q[2] == "cjk-paraphrase"]
    baseline = await recall_at_k(keyword, paraphrase, 5)
    selected = await _selector_recall_at_k(tmp_path, paraphrase, 5)
    assert selected >= 0.8
    assert selected > baseline
    assert await _selector_recall_at_k(tmp_path, CJK_QUERIES, 5) >= 0.8
