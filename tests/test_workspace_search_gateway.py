"""Search must find the visible transcript, with the same owner and identity rules."""

from __future__ import annotations

import asyncio
import os
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from deerflow_extension_api import ExtensionRuntimeDeps
from langgraph.store.memory import InMemoryStore
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from deerflow.persistence.postgres_url import normalize_asyncpg_url

from deerflow.persistence.thread_meta.memory import MemoryThreadMetaStore
from deerflow.runtime.events.store.memory import MemoryRunEventStore
from deerflow.runtime.runs.manager import EditReplayVisibility


def make_index(**options):
    from deerflow_workspace_search.index import WorkspaceSearchIndex

    return WorkspaceSearchIndex(**options)


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def index(tmp_path):
    instance = make_index(path=str(tmp_path / "search.db"), wait_seconds=10)
    await instance.start(ExtensionRuntimeDeps())
    yield instance
    await instance.stop()


def manager():
    result = AsyncMock()
    result.list_successful_regenerate_sources.return_value = set()
    result.list_edit_replay_visibility.return_value = EditReplayVisibility()
    return result


async def put(events, thread_id, message_id, body, *, run_id="r", extra=None):
    return await events.put(thread_id=thread_id, run_id=run_id, event_type="llm.ai.response", category="message", content={"id": message_id, "type": "ai", "content": body, "additional_kwargs": extra or {}})


@pytest.fixture
async def postgres_workspace():
    from app.gateway.search_corpus import GatewaySearchCorpus

    uri = os.environ.get("TEST_POSTGRES_URI")
    if not uri:
        pytest.skip("requires TEST_POSTGRES_URI")
    schema = "workspace_search_" + uuid4().hex
    engine = create_async_engine(normalize_asyncpg_url(uri), connect_args={"server_settings": {"search_path": f"{schema},public"}}, execution_options={"schema_translate_map": {None: schema}})
    async with engine.begin() as conn:
        await conn.execute(text(f'CREATE SCHEMA "{schema}"'))
    index = make_index(wait_seconds=30)
    try:
        await index.start(ExtensionRuntimeDeps(session_factory=async_sessionmaker(engine)))
        threads = MemoryThreadMetaStore(InMemoryStore())
        events = MemoryRunEventStore()
        await threads.create("t", user_id="alice")
        await put(events, "t", "only", "needle")
        yield index, GatewaySearchCorpus(threads, events, manager(), "alice")
    finally:
        await index.stop()
        async with engine.begin() as conn:
            await conn.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        await engine.dispose()


@pytest.mark.anyio
async def test_postgres_concurrent_first_refresh_returns_one_hit(postgres_workspace):
    from deerflow_workspace_search.index import WorkspaceSearchIndex

    peer, corpus = postgres_workspace
    scope = await corpus.threads()
    writer = WorkspaceSearchIndex(wait_seconds=30)
    sessions = async_sessionmaker(peer._engine, join_transaction_mode="create_savepoint")
    await writer.start(ExtensionRuntimeDeps(session_factory=sessions))
    try:
        async with peer._engine.connect() as conn, asyncio.TaskGroup() as group:
            sessions.configure(bind=conn)
            async with conn.begin():
                first = await writer.search(corpus, query="needle", threads=scope, limit=2)
                assert [m.message_id for m in first.items] == ["only"]
                concurrent = group.create_task(peer.search(corpus, query="needle", threads=scope, limit=2))
                # Release the first commit only after PostgreSQL sees the peer waiting for it.
                waiting = text("SELECT EXISTS (SELECT FROM pg_locks WHERE transactionid = pg_current_xact_id()::xid AND NOT granted)")
                async with asyncio.timeout(10):
                    while not await conn.scalar(waiting):
                        await asyncio.sleep(0.01)
        assert [m.message_id for m in concurrent.result().items] == ["only"]
        cached = await peer.search(corpus, query="needle", threads=scope, limit=1)
        assert [m.message_id for m in cached.items] == ["only"]
        assert cached.cursor is None
    finally:
        await writer.stop()


@pytest.mark.anyio
async def test_postgres_repairs_duplicate_hits_at_unchanged_legacy_revision(postgres_workspace):
    index, corpus = postgres_workspace
    (thread,) = await corpus.threads()
    (message,) = (await corpus.messages(thread, before_seq=None)).items
    # Seed the two rows and raw host revision previously committed by racing gateways.
    await index._replace(corpus.user_id, thread, await corpus.revision(thread), [message, message])
    corpus.messages = AsyncMock(wraps=corpus.messages)
    for _ in range(2):
        page = await index.search(corpus, query="needle", threads=(thread,), limit=2)
        assert [m.message_id for m in page.items] == ["only"]
    corpus.messages.assert_awaited_once_with(thread, before_seq=None)


@pytest.mark.anyio
@pytest.mark.parametrize("event_backend", ["memory", "jsonl", "sqlite"])
async def test_index_backfills_short_chinese_code_unicode_and_literal_punctuation(index, tmp_path, event_backend):
    from app.gateway.search_corpus import GatewaySearchCorpus
    from deerflow.persistence.models.run_event import RunEventRow
    from deerflow.runtime.events.store.db import DbRunEventStore
    from deerflow.runtime.events.store.jsonl import JsonlRunEventStore
    from app.gateway.auth.models import User
    from deerflow.runtime.user_context import reset_current_user, set_current_user

    user = User(email="workspace-index@example.com", password_hash="unused")
    owner = str(user.id)
    threads = MemoryThreadMetaStore(InMemoryStore())
    await threads.create("t", user_id=owner)
    engine = None
    if event_backend == "sqlite":
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'events.db'}")
        async with engine.begin() as connection:
            await connection.run_sync(RunEventRow.metadata.create_all)
        events = DbRunEventStore(async_sessionmaker(engine, expire_on_commit=False))
    else:
        events = MemoryRunEventStore() if event_backend == "memory" else JsonlRunEventStore(tmp_path / "events")
    token = set_current_user(user)
    try:
        for i in range(230):
            await put(events, "t", f"m-{i}", f"普通历史 {i}")
        await put(events, "t", "match", "旧版调研报告")
        await put(events, "t", "match", "调研报告 Straße parse_config_v2 100%_done ")
        await put(events, "t", "hidden", "机密报告", extra={"hide_from_ui": True})
        corpus = GatewaySearchCorpus(threads, events, manager(), owner)
        scope = await corpus.threads()
        for query in ["报告", "调研报告", "STRASSE", "parse_config_v2", "%_", "100%_done"]:
            page = await index.search(corpus, query=query, threads=scope, limit=10)
            assert not page.indexing
            assert [m.message_id for m in page.items] == ["match"]
            assert "旧版" not in page.items[0].text
        for query in ["机密", '" OR *', "100X_done"]:
            assert not (await index.search(corpus, query=query, threads=scope, limit=10)).items
    finally:
        reset_current_user(token)
        if engine:
            await engine.dispose()


@pytest.mark.anyio
async def test_index_refreshes_regeneration_deletion_recreation_and_owner_scope(index):
    from app.gateway.search_corpus import GatewaySearchCorpus

    threads = MemoryThreadMetaStore(InMemoryStore())
    events = MemoryRunEventStore()
    runs = manager()
    await threads.create("t", user_id="alice")
    await threads.create("other", user_id="bob")
    await put(events, "t", "first", "报告第一版", run_id="old")
    await put(events, "other", "foreign", "报告秘密")
    corpus = GatewaySearchCorpus(threads, events, runs, "alice")

    async def search(query="报告", limit=10, cursor=None):
        return await index.search(corpus, query=query, threads=await corpus.threads(), limit=limit, cursor=cursor)

    assert [m.message_id for m in (await search()).items] == ["first"]
    await put(events, "t", "second", "报告第二版", run_id="new")
    runs.list_successful_regenerate_sources.return_value = {"old"}
    assert [m.message_id for m in (await search()).items] == ["second"]
    await threads.delete("t", user_id="alice")
    assert not (await search()).items
    await events.delete_by_thread("t", user_id="alice")
    await threads.create("t", user_id="alice")
    assert not (await search()).items


@pytest.mark.anyio
async def test_index_cursor_pages_every_match_and_rejects_another_query(index):
    from app.gateway.search_corpus import GatewaySearchCorpus

    threads = MemoryThreadMetaStore(InMemoryStore())
    await threads.create("t", user_id="alice")
    events = MemoryRunEventStore()
    for i in range(7):
        await put(events, "t", f"m-{i}", "报告")
    corpus = GatewaySearchCorpus(threads, events, manager(), "alice")
    scope = await corpus.threads()
    first = await index.search(corpus, query="报告", threads=scope, limit=2)
    assert first.cursor
    with pytest.raises(ValueError):
        await index.search(corpus, query="other", threads=scope, limit=2, cursor=first.cursor)
    ids = [m.message_id for m in first.items]
    page = first
    while page.cursor:
        page = await index.search(corpus, query="报告", threads=scope, limit=2, cursor=page.cursor)
        ids.extend(m.message_id for m in page.items)
    assert ids == [f"m-{i}" for i in reversed(range(7))]


@pytest.mark.anyio
async def test_http_search_and_jump_are_owner_bound_and_keep_title_contract(index):
    from types import SimpleNamespace
    from uuid import UUID

    from _router_auth_helpers import make_authed_test_app
    from httpx import ASGITransport, AsyncClient

    from app.gateway.auth.models import User
    from app.gateway.routers import search
    from app.gateway.routers import threads as thread_routes

    user = User(id=UUID("00000000-0000-0000-0000-000000000123"), email="search@example.com", password_hash="unused")
    app = make_authed_test_app(user_factory=lambda: user, bind_current_user=True)
    app.include_router(search.router)
    app.include_router(thread_routes.router)
    app.state.thread_store = MemoryThreadMetaStore(InMemoryStore())
    app.state.run_event_store = MemoryRunEventStore()
    app.state.run_manager = manager()
    app.state.extensions = SimpleNamespace(workspace_search_providers=(("test", index),))
    await app.state.thread_store.create("t", user_id=str(user.id), display_name="调研报告", assistant_id="researcher")
    await app.state.thread_store.create("other", user_id="bob", display_name="调研报告秘密")
    await put(app.state.run_event_store, "t", "old-message", "包含报告正文")
    await put(app.state.run_event_store, "other", "secret", "报告秘密")
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        title = await client.post("/api/threads/search", json={"query": "报告"})
        assert title.status_code == 200
        assert [r["thread_id"] for r in title.json()] == ["t"]
        response = await client.post("/api/search", json={"query": "报告"})
        assert response.status_code == 200, response.text
        hits = response.json()["items"]
        assert [h["type"] for h in hits] == ["thread", "message"]
        assert all(h["agent_name"] == "researcher" for h in hits)
        assert hits[1]["snippet"][1] == {"text": "报告", "matched": True}
        jump = await client.get("/api/threads/t/messages/around", params={"message_id": "old-message", "seq": 1})
        assert jump.status_code == 200, jump.text
        assert jump.json()["messages"][0]["text"] == "包含报告正文"
        assert (await client.get("/api/threads/other/messages/around", params={"message_id": "secret"})).status_code in {403, 404}
        assert (await client.post("/api/search", json={"query": "报告", "cursor": "invalid"})).status_code == 400
        await app.state.thread_store.delete("t", user_id=str(user.id))
        assert not (await client.post("/api/search", json={"query": "报告"})).json()["items"]


@pytest.mark.anyio
async def test_search_projection_matches_chat_control_message_exclusions(index):
    from app.gateway.search_corpus import GatewaySearchCorpus

    threads = MemoryThreadMetaStore(InMemoryStore())
    events = MemoryRunEventStore()
    await threads.create("t", user_id="alice")
    for name in ("summary", "loop_warning", "todo_reminder", "todo_completion_reminder"):
        await events.put(thread_id="t", run_id="r", event_type="llm.ai.response", category="message", content={"type": "ai", "id": name, "name": name, "content": "hidden marker"})
    await events.put(thread_id="t", run_id="r", event_type="llm.human.input", category="message", content={"type": "human", "id": "activation", "content": "<slash_skill_activation>hidden marker</slash_skill_activation>"})
    await events.put(thread_id="t", run_id="r", event_type="llm.human.input", category="message", content={"type": "human", "id": "upload", "content": "user text<current_uploads>hidden marker</current_uploads>"})
    corpus = GatewaySearchCorpus(threads, events, manager(), "alice")
    scope = await corpus.threads()
    assert not (await index.search(corpus, query="hidden marker", threads=scope, limit=20)).items
    assert (await index.search(corpus, query="user text", threads=scope, limit=20)).items[0].text == "user text"


@pytest.mark.anyio
async def test_route_filters_and_permission_boundary(monkeypatch, index):
    from types import SimpleNamespace

    import _router_auth_helpers as auth_helpers
    from httpx import ASGITransport, AsyncClient

    from app.gateway.auth.models import User
    from app.gateway.routers import search

    user = User(email="filters@example.com")
    app = auth_helpers.make_authed_test_app(user_factory=lambda: user, bind_current_user=True)
    app.include_router(search.router)
    app.state.thread_store = MemoryThreadMetaStore(InMemoryStore())
    app.state.run_event_store = MemoryRunEventStore()
    app.state.run_manager = manager()
    app.state.extensions = SimpleNamespace(workspace_search_providers=(("test", index),))
    for tid, meta in (("active", {}), ("archived", {"deerflow_archived": True}), ("project", {"deerflow_project_id": "p"}), ("sidecar", {"deerflow_sidecar": True})):
        await app.state.thread_store.create(tid, user_id=str(user.id), display_name="报告", metadata=meta)
        await put(app.state.run_event_store, tid, "m", "报告正文")
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/api/search", json={"query": "报告", "archived": False, "project_id": None})
        assert response.status_code == 200, response.text
        assert [h["thread_id"] for h in response.json()["items"]] == ["active", "active"]
        monkeypatch.setattr(auth_helpers, "_STUB_PERMISSIONS", ["threads:read"])
        response = await client.post("/api/search", json={"query": "报告", "project_id": "p"})
        assert response.status_code == 200
        assert not response.json()["messages_available"]
        assert [h["type"] for h in response.json()["items"]] == ["thread"]
        assert (await client.get("/api/threads/project/messages/around?message_id=m")).status_code == 403
        monkeypatch.setattr(auth_helpers, "_STUB_PERMISSIONS", [])
        assert (await client.post("/api/search", json={"query": "报告"})).status_code == 403
