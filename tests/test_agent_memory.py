from pathlib import Path

import pytest

from sake.agent.memory import (
    CompositeMemoryContextProvider,
    FileMemoryContextProvider,
    FileMemoryStore,
    KeywordMemoryIndex,
    MemoryEntry,
    MemoryHit,
    MemoryIndexStats,
    MemoryRef,
    StaticMemoryContextProvider,
)
from sake.agent.memory.index import collect_memory_documents


@pytest.mark.asyncio
async def test_store_record_appends_jsonl_line(tmp_path) -> None:
    store = FileMemoryStore(tmp_path)
    await store.record(MemoryEntry(run_id="r1", objective="goal", note="first"))
    await store.record(MemoryEntry(run_id="r1", objective="goal", note="second"))

    lines = (tmp_path / "runs" / "r1.jsonl").read_text().splitlines()
    assert len(lines) == 2
    assert MemoryEntry.model_validate_json(lines[0]).note == "first"
    assert MemoryEntry.model_validate_json(lines[1]).note == "second"


@pytest.mark.asyncio
async def test_store_record_never_rewrites_existing(tmp_path) -> None:
    store = FileMemoryStore(tmp_path)
    await store.record(MemoryEntry(run_id="r1", objective="goal", note="keep"))
    first = (tmp_path / "runs" / "r1.jsonl").read_text()
    await store.record(MemoryEntry(run_id="r1", objective="goal", note="added"))
    after = (tmp_path / "runs" / "r1.jsonl").read_text()

    assert after.startswith(first)  # original line untouched, only appended


def test_collect_memory_documents_isolates_bad_journal_lines(tmp_path) -> None:
    good = MemoryEntry(run_id="r1", objective="goal", note="keep")
    (tmp_path / "runs").mkdir()
    journal = tmp_path / "runs" / "r1.jsonl"
    journal.write_text(
        good.model_dump_json() + "\n{bad json}\n",
        encoding="utf-8",
    )

    docs = collect_memory_documents(tmp_path)

    assert [doc.content for doc in docs] == ["keep"]
    assert journal.read_text(encoding="utf-8").endswith("{bad json}\n")


@pytest.mark.asyncio
async def test_store_promote_writes_lesson_and_updates_index(tmp_path) -> None:
    store = FileMemoryStore(tmp_path)
    path = await store.promote(
        slug="use-uv",
        objective="run the test suite",
        fact="Tests run via `uv run pytest`.",
        tags=["testing"],
    )

    assert path.exists()
    assert "uv run pytest" in path.read_text()
    index = (tmp_path / "MEMORY.md").read_text()
    assert "[use-uv](lessons/use-uv.md)" in index
    assert "run the test suite" in index


@pytest.mark.asyncio
async def test_store_promote_refuses_existing_slug(tmp_path) -> None:
    store = FileMemoryStore(tmp_path)
    await store.promote("dup", "obj", "first fact")
    with pytest.raises(FileExistsError):
        await store.promote("dup", "obj", "second fact")


@pytest.mark.asyncio
async def test_provider_for_run_matches_objective_keywords(tmp_path) -> None:
    store = FileMemoryStore(tmp_path)
    await store.promote("uv", "run the test suite", "Use uv run pytest.", ["testing"])
    await store.record(
        MemoryEntry(run_id="r1", objective="deploy service", note="prod uses k8s")
    )
    provider = FileMemoryContextProvider(tmp_path)

    hits = await provider.for_run("r2", "how to run the test suite")
    assert any("uv run pytest" in text for text in hits)
    assert all("k8s" not in text for text in hits)  # unrelated note excluded

    assert await provider.for_run("r2", "completely unrelated xyzzy") == []


@pytest.mark.asyncio
async def test_keyword_memory_index_searches_source_files(tmp_path) -> None:
    store = FileMemoryStore(tmp_path)
    await store.promote("uv", "run the test suite", "Use uv run pytest.", ["testing"])
    index = KeywordMemoryIndex(tmp_path)

    stats = await index.reconcile()
    hits = await index.search("pytest", limit=5)

    assert stats.backend == "keyword"
    assert stats.indexed == 1
    assert hits[0].path == "lessons/uv.md"
    assert hits[0].tier == "long_term"
    assert "uv run pytest" in hits[0].text


@pytest.mark.asyncio
async def test_zvec_memory_index_searches_cjk_source_files(tmp_path) -> None:
    pytest.importorskip("zvec")
    from sake.agent.memory.zvec_index import ZvecMemoryIndex

    store = FileMemoryStore(tmp_path)
    await store.promote("cn", "中文检索", "中华人民共和国成立。", ["cjk"])
    index = ZvecMemoryIndex(tmp_path)

    stats = await index.reconcile()
    hits = await index.search("中华", limit=5)

    assert stats.backend == "zvec-fts"
    assert stats.indexed == 1
    assert any("中华人民共和国" in hit.text for hit in hits)


@pytest.mark.asyncio
async def test_zvec_indexes_on_different_roots_do_not_collide(tmp_path) -> None:
    # Regression: a constant collection name made two roots in one process share
    # state. Each index must only ever return its own documents.
    pytest.importorskip("zvec")
    from sake.agent.memory.zvec_index import ZvecMemoryIndex

    root_a, root_b = tmp_path / "a", tmp_path / "b"
    await FileMemoryStore(root_a).promote("a", "alpha topic", "alpha fact", [])
    await FileMemoryStore(root_b).promote("b", "bravo topic", "bravo fact", [])
    index_a, index_b = ZvecMemoryIndex(root_a), ZvecMemoryIndex(root_b)

    await index_a.reconcile()
    await index_b.reconcile()
    hits_a = await index_a.search("alpha", limit=5)
    hits_b = await index_b.search("bravo", limit=5)

    assert [h.text for h in hits_a] == ["alpha fact"]
    assert [h.text for h in hits_b] == ["bravo fact"]
    assert await index_a.search("bravo", limit=5) == []  # no cross-root leak


@pytest.mark.asyncio
async def test_zvec_search_reflects_file_changes_and_reuses_built_index(
    tmp_path,
) -> None:
    # search() opens the index built by reconcile() and rebuilds only when the
    # source files change (signature mismatch), not on every query.
    pytest.importorskip("zvec")
    from sake.agent.memory.zvec_index import ZvecMemoryIndex

    store = FileMemoryStore(tmp_path)
    await store.promote("one", "first topic", "first fact", [])
    index = ZvecMemoryIndex(tmp_path)
    await index.reconcile()

    # Unchanged corpus: two reads stay consistent (second opens the built index).
    first = await index.search("first", limit=5)
    assert [h.text for h in first] == ["first fact"]
    assert [h.text for h in await index.search("first", limit=5)] == ["first fact"]

    # Changed corpus: search picks up the new document without an explicit reindex.
    await store.promote("two", "second topic", "second fact", [])
    assert [h.text for h in await index.search("second", limit=5)] == ["second fact"]


@pytest.mark.asyncio
async def test_provider_uses_injected_memory_index_and_bounds_results(tmp_path) -> None:
    class FakeIndex:
        async def reconcile(self) -> MemoryIndexStats:
            return MemoryIndexStats(backend="fake", indexed=2)

        async def stats(self) -> MemoryIndexStats:
            return MemoryIndexStats(backend="fake", indexed=2)

        async def search(
            self, query: str, *, limit: int = 10, include_short_term: bool = True
        ) -> list[MemoryHit]:
            assert query == "query"
            assert limit == 4
            return [
                MemoryHit("short", "short", 2.0, "short_term"),
                MemoryHit("long", "long", 1.0, "long_term"),
            ]

    provider = FileMemoryContextProvider(tmp_path, max_entries=1, index=FakeIndex())

    hits = await provider.for_run("r2", "query")

    assert hits == ["long"]


@pytest.mark.asyncio
async def test_provider_ranks_long_term_above_short_term(tmp_path) -> None:
    store = FileMemoryStore(tmp_path)
    await store.promote("uv", "run the test suite", "LESSON uv run pytest", ["testing"])
    await store.record(
        MemoryEntry(run_id="r1", objective="run the test suite", note="NOTE ran pytest")
    )
    provider = FileMemoryContextProvider(tmp_path)

    hits = await provider.for_run("r2", "run the test suite")
    assert hits[0].startswith("LESSON")  # long-term first


@pytest.mark.asyncio
async def test_provider_bounds_returned_count(tmp_path) -> None:
    store = FileMemoryStore(tmp_path)
    await store.promote("a", "run the test suite", "fact a", ["testing"])
    await store.promote("b", "run the test suite", "fact b", ["testing"])
    provider = FileMemoryContextProvider(tmp_path, max_entries=1)

    hits = await provider.for_run("r2", "run the test suite")
    assert len(hits) == 1


def test_memory_imports_no_runtime_or_harness() -> None:
    import sake.agent.memory.gate as gate_mod
    import sake.agent.memory.index as index_mod
    import sake.agent.memory.provider as provider_mod
    import sake.agent.memory.store as store_mod
    import sake.agent.memory.types as types_mod
    import sake.agent.memory.zvec_index as zvec_index_mod

    for mod in (
        gate_mod,
        store_mod,
        provider_mod,
        types_mod,
        index_mod,
        zvec_index_mod,
    ):
        source = Path(mod.__file__).read_text()
        assert "agent.runtime" not in source
        assert "agent.harness" not in source


@pytest.mark.asyncio
async def test_static_memory_context_provider_returns_copy() -> None:
    provider = StaticMemoryContextProvider(["one"])
    snippets = await provider.for_run("run", "objective")
    snippets.append("two")
    assert await provider.for_run("run", "objective") == ["one"]


@pytest.mark.asyncio
async def test_recall_refs_excludes_short_term_and_respects_exclude_and_budgets(
    tmp_path: Path,
) -> None:
    store = FileMemoryStore(tmp_path)
    await store.promote("alpha", "run pytest tests", "Use uv run pytest.", ["testing"])
    await store.promote("beta", "run pytest fast", "Pass -q to pytest.", ["testing"])
    await store.record(
        MemoryEntry(
            run_id="r1",
            objective="run pytest tests",
            note="short term journal pytest note",
        )
    )
    provider = FileMemoryContextProvider(
        tmp_path, max_entries=5, max_chars=25, index=KeywordMemoryIndex(tmp_path)
    )

    # for_run excludes short-term journals; search still includes both tiers.
    for_run_hits = await provider.for_run("r2", "pytest")
    assert all("short term journal" not in snippet for snippet in for_run_hits)
    search_hits = await provider.search("pytest", limit=10)
    assert any(h.tier == "short_term" for h in search_hits)

    # recall_refs returns only long_term, respects exclude, and honors max_chars.
    refs = await provider.recall_refs("pytest", exclude={("project", "alpha")})
    assert [(r.scope, r.slug) for r in refs] == [("project", "beta")]


@pytest.mark.asyncio
async def test_composite_recall_refs_prefers_project_dedupes_and_resolves_attachment(
    tmp_path: Path,
) -> None:
    project_root = tmp_path / "project"
    global_root = tmp_path / "global"
    p_store = FileMemoryStore(project_root)
    g_store = FileMemoryStore(global_root)
    await p_store.promote("shared", "shared rule", "Always run ruff first.", ["lint"])
    await g_store.promote("shared", "shared rule", "Always run ruff first.", ["lint"])
    await g_store.promote(
        "global-only",
        "global ruff rule",
        "Global formatting uses ruff format.",
        ["lint"],
    )
    provider = CompositeMemoryContextProvider(
        FileMemoryContextProvider(project_root, index=KeywordMemoryIndex(project_root)),
        FileMemoryContextProvider(global_root, index=KeywordMemoryIndex(global_root)),
    )

    refs = await provider.recall_refs("ruff")
    assert [(r.scope, r.slug) for r in refs] == [
        ("project", "shared"),
        ("global", "global-only"),
    ]

    directory = provider.render_directory_snapshot()
    assert (
        provider.resolve_entry_attachment(refs, directory=directory, trusted=False)
        == ""
    )

    rendered = provider.resolve_entry_attachment(
        refs, directory=directory, trusted=True
    )
    assert rendered.startswith("<memory-context>\nRead-only reference memory below.")
    assert rendered.endswith("</memory-context>")
    assert "Durable project memory lessons" in rendered
    assert "Durable global memory lessons" in rendered
    assert "Always run ruff first." in rendered
    assert "Global formatting uses ruff format." in rendered

    # Hash mismatch or deletion skips the stale entry cleanly.
    stale = [MemoryRef(scope="project", slug="shared", content_hash="0000000000000000")]
    assert provider.resolve_entry_attachment(stale, trusted=True) == ""
