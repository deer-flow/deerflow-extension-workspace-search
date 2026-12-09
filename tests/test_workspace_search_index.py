"""Exercise the workspace index against the public SearchCorpus contract."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from deerflow_extension_api import ExtensionRuntimeDeps
from deerflow_extension_api.search import SearchMessage, SearchMessagePage, SearchThread

from deerflow_workspace_search.index import WorkspaceSearchIndex


class Corpus:
    def __init__(self, user_id, *messages):
        self.user_id = user_id
        self.thread = SearchThread("thread", "incarnation", "Example", "2026-01-01")
        self.entries = messages
        self.version = "1"

    async def threads(self):
        return (self.thread,)

    async def revision(self, thread):
        return self.version

    async def messages(self, thread, *, before_seq):
        assert before_seq is None
        return SearchMessagePage(
            tuple(
                SearchMessage(thread.thread_id, thread.incarnation, message_id, "run", seq, "ai", body, "2026-01-01")
                for seq, (message_id, body) in enumerate(self.entries, start=1)
            )
        )


@pytest.fixture
async def index(tmp_path):
    instance = WorkspaceSearchIndex(path=str(tmp_path / "search.db"), wait_seconds=10)
    await instance.start(ExtensionRuntimeDeps())
    try:
        yield instance
    finally:
        await instance.stop()


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_index_matches_literal_unicode_and_keeps_latest_message(index):
    corpus = Corpus("alice", ("report", "旧版调研报告"), ("report", "调研报告 Straße parse_config_v2 100%_done"))
    threads = await corpus.threads()
    for query in ("报告", "STRASSE", "parse_config_v2", "%_", "100%_done"):
        page = await index.search(corpus, query=query, threads=threads, limit=10)
        assert not page.indexing
        assert [item.message_id for item in page.items] == ["report"]
        assert "旧版" not in page.items[0].text
    assert not (await index.search(corpus, query="100X_done", threads=threads, limit=10)).items


@pytest.mark.anyio
async def test_index_refreshes_changed_revisions_and_isolates_owners(index):
    alice = Corpus("alice", ("report", "original evidence"))
    bob = Corpus("bob", ("report", "separate evidence"))
    assert (await index.search(alice, query="original", threads=await alice.threads(), limit=10)).items
    assert not (await index.search(bob, query="original", threads=await bob.threads(), limit=10)).items

    alice.entries = (("report", "replacement evidence"),)
    alice.version = "2"
    assert not (await index.search(alice, query="original", threads=await alice.threads(), limit=10)).items
    assert (await index.search(alice, query="replacement", threads=await alice.threads(), limit=10)).items


@pytest.mark.anyio
async def test_slow_backfill_is_reported_and_reused(index, monkeypatch):
    completed = asyncio.Event()
    refresh = AsyncMock(side_effect=lambda _: completed.wait())

    async def wait_for_release(_):
        await completed.wait()
        return True

    refresh.side_effect = wait_for_release
    monkeypatch.setattr(index, "_refresh", refresh)
    index.wait_seconds = 0.001
    corpus = SimpleNamespace(user_id="alice")
    pending = await index.search(corpus, query="报告", threads=(), limit=10)
    assert pending.indexing and not pending.items
    completed.set()
    index.wait_seconds = 10
    ready = await index.search(corpus, query="报告", threads=(), limit=10)
    assert not ready.indexing
    assert refresh.await_count == 1

