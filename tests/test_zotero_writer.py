from __future__ import annotations

import json
from pathlib import Path
import stat
from typing import Any, Literal
from urllib.parse import parse_qs, urlsplit

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
import httpx
from loguru import logger
import pytest

from zotero_arxiv_daily.protocol import Paper, ZoteroNeighbor
from zotero_arxiv_daily.zotero_writer import (
    ZOTERO_ITEM_FIELDS,
    LibraryDedupIndex,
    SafeZoteroWriter,
    ZoteroWriteError,
    _assert_valid_payloads,
    build_child_note_payload,
    build_item_payload,
    compute_write_token,
    ensure_intake_isolation,
    parse_selection,
    validate_zotero_payload,
)


class StubZoteroServer:
    def __init__(
        self,
        *,
        mode: Literal["local", "web"] = "web",
        server_id: str | None = "local-srv-001",
        api_key: str = "web-secret-key",
        paginate: bool = True,
        page_limit: int = 100,
        collections: list[dict[str, Any]] | None = None,
        items: list[dict[str, Any]] | None = None,
        deny_authorize: bool = False,
        token_replay_status: int = 200,
    ) -> None:
        self.mode = mode
        self.server_id = server_id
        self.api_key = api_key
        self.paginate = paginate
        self.page_limit = page_limit
        self.collections: list[dict[str, Any]] = list(collections or [])
        self.items: list[dict[str, Any]] = list(items or [])
        self.deny_authorize = deny_authorize
        self.token_replay_status = token_replay_status

        self.authorized_tokens: set[str] = set()
        self.write_token_cache: dict[str, dict[str, Any]] = {}
        self.request_log: list[dict[str, Any]] = []
        self.scripted_post_effects: list[Any] = []
        self.scripted_get_headers: list[dict[str, str]] = []
        self._key_seq = 1
        self._token_seq = 1

    def _next_key(self, prefix: str) -> str:
        key = f"{prefix}{self._key_seq:06d}"
        self._key_seq += 1
        return key

    def _base_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.mode == "local" and self.server_id:
            headers["Zotero-Server-ID"] = self.server_id
        return headers

    def _check_write_auth(self, request: httpx.Request) -> httpx.Response | None:
        if self.mode == "local":
            auth = request.headers.get("Authorization", "")
            token = auth.removeprefix("Bearer ").strip() if auth.startswith("Bearer ") else ""
            if not token:
                token = request.headers.get("Zotero-API-Key", "").strip()
            if token not in self.authorized_tokens:
                return httpx.Response(
                    401,
                    headers={
                        **self._base_headers(),
                        "WWW-Authenticate": 'Zotero-API-Key realm="Zotero Local API"',
                    },
                    json={"error": "unauthorized"},
                )
            return None

        if request.headers.get("Zotero-API-Key") != self.api_key:
            return httpx.Response(401, headers=self._base_headers(), json={"error": "invalid key"})
        return None

    def _paginate_list(
        self,
        records: list[dict[str, Any]],
        request: httpx.Request,
    ) -> httpx.Response:
        qs = parse_qs(urlsplit(str(request.url)).query)
        start = int(qs.get("start", ["0"])[0])
        req_limit = int(qs.get("limit", [str(self.page_limit)])[0])
        limit = min(req_limit, self.page_limit)
        headers = self._base_headers()
        if self.scripted_get_headers:
            headers.update(self.scripted_get_headers.pop(0))

        if not self.paginate and "limit" not in qs:
            return httpx.Response(200, headers=headers, json=records)

        page = records[start : start + limit]
        next_start = start + limit
        if next_start < len(records):
            base = str(request.url).split("?", 1)[0]
            headers["Link"] = f'<{base}?limit={limit}&start={next_start}>; rel="next"'
        return httpx.Response(200, headers=headers, json=page)

    def handle(self, request: httpx.Request) -> httpx.Response:
        parsed = urlsplit(str(request.url))
        raw_body = request.content.decode("utf-8") if request.content else ""
        parsed_body = json.loads(raw_body) if raw_body else None
        self.request_log.append(
            {
                "method": request.method,
                "path": parsed.path,
                "query": parsed.query,
                "headers": dict(request.headers),
                "body": parsed_body,
            }
        )

        if request.method == "POST" and parsed.path.endswith("/api/local/authorize"):
            if self.server_id and request.headers.get("Zotero-Server-ID") != self.server_id:
                return httpx.Response(400, headers=self._base_headers(), json={"error": "bad server id"})
            if self.deny_authorize:
                return httpx.Response(403, headers=self._base_headers(), json={"denied": True})
            if not isinstance(parsed_body, dict) or not parsed_body.get("appName"):
                return httpx.Response(400, headers=self._base_headers(), json={"error": "missing appName"})
            tok = f"LOCALTOK_{self._token_seq:023d}"
            self._token_seq += 1
            self.authorized_tokens.add(tok)
            return httpx.Response(
                200,
                headers=self._base_headers(),
                json={"key": tok, "remember": bool(parsed_body.get("remember", False))},
            )

        if request.method == "GET" and parsed.path.endswith("/collections"):
            if self.mode == "web" and request.headers.get("Zotero-API-Key") != self.api_key:
                return httpx.Response(401, headers=self._base_headers(), json={"error": "unauthorized"})
            return self._paginate_list(self.collections, request)

        if request.method == "GET" and parsed.path.endswith("/items"):
            if self.mode == "web" and request.headers.get("Zotero-API-Key") != self.api_key:
                return httpx.Response(401, headers=self._base_headers(), json={"error": "unauthorized"})
            return self._paginate_list(self.items, request)

        if request.method == "POST" and (
            parsed.path.endswith("/collections") or parsed.path.endswith("/items")
        ):
            auth_err = self._check_write_auth(request)
            if auth_err is not None:
                return auth_err

            if self.scripted_post_effects:
                effect = self.scripted_post_effects.pop(0)
                if isinstance(effect, Exception):
                    raise effect
                if isinstance(effect, dict) and effect.get("commit_then_fail"):
                    self._commit_post(parsed.path, parsed_body, request.headers.get("Zotero-Write-Token"))
                    if isinstance(effect["commit_then_fail"], Exception):
                        raise effect["commit_then_fail"]
                    return effect["commit_then_fail"]
                if isinstance(effect, httpx.Response):
                    return effect

            return self._commit_post(parsed.path, parsed_body, request.headers.get("Zotero-Write-Token"))

        return httpx.Response(404, headers=self._base_headers(), json={"error": "not found"})

    def _commit_post(
        self,
        path: str,
        payloads: Any,
        write_token: str | None,
    ) -> httpx.Response:
        if not isinstance(payloads, list) or len(payloads) > 50:
            return httpx.Response(
                400,
                headers=self._base_headers(),
                json={"error": "batch must be a list of <= 50 objects"},
            )

        if write_token and write_token in self.write_token_cache:
            if self.token_replay_status == 412:
                return httpx.Response(
                    412,
                    headers=self._base_headers(),
                    json={"error": "Zotero-Write-Token already submitted"},
                )
            return httpx.Response(
                200,
                headers=self._base_headers(),
                json=self.write_token_cache[write_token],
            )

        is_collections = path.endswith("/collections")
        successful: dict[str, Any] = {}

        if is_collections:
            for idx, col in enumerate(payloads):
                if col.get("parentCollection") == "":
                    return httpx.Response(
                        400,
                        headers=self._base_headers(),
                        json={"error": "parentCollection must be False for root, not empty string"},
                    )
                key = self._next_key("CO")
                record = {"key": key, "version": 1, "data": dict(col)}
                self.collections.append(record)
                successful[str(idx)] = record
        else:
            for idx, item in enumerate(payloads):
                if item.get("parentItem") and "collections" in item:
                    return httpx.Response(
                        400,
                        headers=self._base_headers(),
                        json={"error": "child item cannot include collections"},
                    )
                key = self._next_key("IT")
                record = {"key": key, "version": 1, "data": dict(item)}
                self.items.append(record)
                successful[str(idx)] = record

        response_json = {"successful": successful, "unchanged": {}, "failed": {}}
        if write_token:
            self.write_token_cache[write_token] = response_json
        return httpx.Response(200, headers=self._base_headers(), json=response_json)

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)


def _unreachable_transport() -> httpx.MockTransport:
    def _fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    return httpx.MockTransport(_fail)


def _make_paper(idx: int, **overrides: Any) -> Paper:
    defaults: dict[str, Any] = {
        "source": "arxiv",
        "title": f"Paper {idx}: Efficient Reasoning",
        "authors": ["Alice Smith", "Bob Jones"],
        "abstract": f"Abstract for paper {idx}.",
        "url": f"https://arxiv.org/abs/2612.{10000 + idx:05d}",
        "pdf_url": f"https://arxiv.org/pdf/2612.{10000 + idx:05d}",
        "published": "2026-12-15",
        "score": 0.82,
        "lane": "core",
        "action": "Deep-Read",
        "mechanism": "Speculative KV compression",
        "evidence_and_caveats": "2.1x speedup on A100; untested on batch>32.",
        "zotero_neighbors": [
            ZoteroNeighbor(key="ZN001", title="Anchor Paper", date_added="2026-01-01", similarity=0.87)
        ],
    }
    defaults.update(overrides)
    return Paper(**defaults)


def test_two_consecutive_runs_idempotent_with_disguised_arxiv_variants(tmp_path: Path):
    existing_items = [
        {
            "key": "EXARXIV1",
            "data": {
                "itemType": "preprint",
                "title": "Existing One",
                "url": "http://export.arxiv.org/pdf/2612.01001v1.pdf",
                "collections": ["OLD1"],
            },
        },
        {
            "key": "EXARXIV2",
            "data": {
                "itemType": "preprint",
                "title": "Existing Two",
                "url": "https://mirror.example.org/paper-two",
                "DOI": "10.48550/arXiv.2612.01002v1",
                "archiveID": "arXiv:2612.01002",
                "collections": ["OLD1"],
            },
        },
    ]
    server = StubZoteroServer(mode="web", items=existing_items)
    writer = SafeZoteroWriter(
        user_id="999",
        api_key="web-secret-key",
        intake_collection="Inbox/Daily-Digest",
        ignore_path=["Inbox", "Inbox/**"],
        local_transport=_unreachable_transport(),
        web_transport=server.transport(),
        pending_queue_path=tmp_path / "pending.json",
        sleep_fn=lambda _: None,
    )

    disguised_1 = _make_paper(1, title="Disguised 1", url="https://arxiv.org/abs/2612.01001v3")
    disguised_2 = _make_paper(2, title="Disguised 2", url="https://arxiv.org/html/2612.01002v2#S2")
    new_papers = [
        _make_paper(10),
        _make_paper(11),
        _make_paper(12),
        _make_paper(
            13,
            source="biorxiv",
            title="BioRxiv Preprint",
            url="https://www.biorxiv.org/content/10.1101/2026.12.01.000013v1",
            doi="https://doi.org/10.1101/2026.12.01.000013",
        ),
        _make_paper(
            14,
            source="blog",
            item_kind="blog",
            source_id="lilian_weng",
            source_name="Lilian Weng - Lil'Log",
            title="Reward Hacking in RL",
            authors=["Lilian Weng"],
            url="https://lilianweng.github.io/posts/2026-reward-hacking/?utm_source=rss",
            tldr="Concise RL reward hacking taxonomy.",
            lane="blog",
        ),
        _make_paper(
            15,
            source="blog",
            item_kind="blog",
            source_id="anthropic_research",
            source_name="Anthropic Research",
            title="Circuit Tracing <Alpha> & 'Notes'",
            authors=["Anthropic"],
            url="https://www.anthropic.com/research/circuit-tracing/",
            lane="blog",
        ),
        _make_paper(
            16,
            source="blog",
            item_kind="companion_pair",
            source_id="thinking_machines",
            source_name="Thinking Machines Lab",
            title="LoRA Without Regret",
            url="https://thinkingmachines.ai/blog/lora/",
            companion_url="https://arxiv.org/abs/2612.10016",
            companion_title="LoRA Without Regret: Full Paper",
            canonical_id="arxiv:2612.10016",
            authors=["Thinking Machines", "Jane Doe"],
        ),
        _make_paper(17),
    ]
    batch = [disguised_1, disguised_2, *new_papers]

    res1 = writer.write_items(batch, attach_summary_note=True)
    assert res1.transport == "web_api"
    assert res1.dry_run is False
    assert res1.errors == []
    assert len(res1.created_keys) == 8
    assert res1.child_notes_created == 8
    assert len(res1.skipped_duplicates) == 2
    assert {d["existing_key"] for d in res1.skipped_duplicates} == {"EXARXIV1", "EXARXIV2"}
    assert len(server.items) == 2 + 8 + 8

    col_posts = [r for r in server.request_log if r["method"] == "POST" and r["path"].endswith("/collections")]
    assert len(col_posts) == 2
    assert col_posts[0]["body"] == [{"name": "Inbox", "parentCollection": False}]
    assert col_posts[0]["body"][0]["parentCollection"] is False
    inbox_key = server.collections[0]["key"]
    assert col_posts[1]["body"] == [{"name": "Daily-Digest", "parentCollection": inbox_key}]
    assert res1.collection_key == server.collections[1]["key"]

    created_notes = [it for it in server.items if it["data"].get("itemType") == "note"]
    assert len(created_notes) == 8
    for note in created_notes:
        assert note["data"]["parentItem"] in res1.created_keys
        assert "collections" not in note["data"]

    post_count_before_run2 = sum(1 for r in server.request_log if r["method"] == "POST")
    res2 = writer.write_items(batch, attach_summary_note=True)
    post_count_after_run2 = sum(1 for r in server.request_log if r["method"] == "POST")

    assert res2.created_keys == []
    assert res2.child_notes_created == 0
    assert len(res2.skipped_duplicates) == 10
    assert post_count_after_run2 == post_count_before_run2
    assert len(server.items) == 18


def test_intra_batch_deduplication_and_title_fallback_rules(tmp_path: Path):
    existing = [
        {
            "key": "EXURL1",
            "data": {
                "itemType": "blogPost",
                "title": "Identical Title Across Sites",
                "url": "https://site-a.example.com/post-1",
            },
        },
        {
            "key": "EXTITLE1",
            "data": {
                "itemType": "preprint",
                "title": "Offline Reading: Special Notes!",
                "url": "",
            },
        },
    ]
    index = LibraryDedupIndex.from_zotero_items(existing)

    distinct_url_same_title = _make_paper(
        1,
        item_kind="blog",
        title="Identical Title Across Sites",
        url="https://site-b.example.com/post-2",
        doi=None,
        canonical_id=None,
        pdf_url=None,
    )
    assert index.find_duplicate(distinct_url_same_title) is None

    url_less_dup = Paper(
        source="manual",
        title="offline reading special notes",
        authors=[],
        abstract="",
        url="",
    )
    assert index.find_duplicate(url_less_dup) == ("EXTITLE1", "title:offline reading special notes")

    server = StubZoteroServer(mode="web", items=existing)
    writer = SafeZoteroWriter(
        user_id="999",
        api_key="web-secret-key",
        ignore_path=["Inbox", "Inbox/**"],
        local_transport=_unreachable_transport(),
        web_transport=server.transport(),
        sleep_fn=lambda _: None,
    )
    dup_a = _make_paper(20, url="https://arxiv.org/abs/2612.20001v1", pdf_url=None)
    dup_b = _make_paper(21, url="http://export.arxiv.org/pdf/2612.20001v2.pdf", pdf_url=None)
    result = writer.write_items([dup_a, dup_b, distinct_url_same_title, url_less_dup], attach_summary_note=False)

    assert len(result.created_keys) == 2
    assert len(result.skipped_duplicates) == 2


def test_write_token_deterministic_and_http_retry_idempotent():
    p_a = {"itemType": "preprint", "title": "A", "url": "https://arxiv.org/abs/2612.00001"}
    p_b = {"url": "https://arxiv.org/abs/2612.00001", "title": "A", "itemType": "preprint"}

    tok1 = compute_write_token("create_items", [p_a], canonical_keys=["arxiv:2612.00001"])
    tok2 = compute_write_token("create_items", [p_b], canonical_keys=["arxiv:2612.00001"])
    tok_other_op = compute_write_token("create_notes", [p_a], canonical_keys=["arxiv:2612.00001"])

    assert len(tok1) == 32
    assert tok1 == tok1.lower()
    assert all(ch in "0123456789abcdef" for ch in tok1)
    assert tok1 == tok2
    assert tok1 != tok_other_op

    server = StubZoteroServer(
        mode="web",
        collections=[
            {"key": "COL_INBOX", "data": {"name": "Inbox", "parentCollection": False}},
            {"key": "COL_DD", "data": {"name": "Daily-Digest", "parentCollection": "COL_INBOX"}},
        ],
    )
    server.scripted_post_effects.append(
        {
            "commit_then_fail": httpx.Response(
                503,
                headers={"Retry-After": "1.5"},
                json={"error": "transient overload"},
            )
        }
    )

    sleeps: list[float] = []
    writer = SafeZoteroWriter(
        user_id="999",
        api_key="web-secret-key",
        ignore_path=["Inbox", "Inbox/**"],
        local_transport=_unreachable_transport(),
        web_transport=server.transport(),
        sleep_fn=sleeps.append,
    )
    paper = _make_paper(50)
    res = writer.write_items([paper], attach_summary_note=False)

    assert len(res.created_keys) == 1
    assert len(server.items) == 1
    assert sleeps == [pytest.approx(1.5)]

    item_posts = [r for r in server.request_log if r["method"] == "POST" and r["path"].endswith("/items")]
    assert len(item_posts) == 2
    assert item_posts[0]["headers"]["zotero-write-token"] == item_posts[1]["headers"]["zotero-write-token"]
    assert len(item_posts[0]["headers"]["zotero-write-token"]) == 32

    with writer._make_client("web_api") as client:
        payload = [build_item_payload(paper, "COL_DD")]
        same_tok = item_posts[0]["headers"]["zotero-write-token"]
        replay_resp = writer._post_json_batch(client, "web_api", "items", payload, write_token=same_tok)
    assert replay_resp.status_code == 200
    assert replay_resp.json()["successful"]["0"]["key"] == res.created_keys[0]
    assert len(server.items) == 1


def test_http_412_write_token_already_committed_reconciles_cleanly():
    server = StubZoteroServer(
        mode="web",
        token_replay_status=412,
        collections=[
            {"key": "COL_INBOX", "data": {"name": "Inbox", "parentCollection": False}},
            {"key": "COL_DD", "data": {"name": "Daily-Digest", "parentCollection": "COL_INBOX"}},
        ],
    )
    server.scripted_post_effects.append(
        {"commit_then_fail": httpx.ReadTimeout("timed out after commit")}
    )

    writer = SafeZoteroWriter(
        user_id="999",
        api_key="web-secret-key",
        ignore_path=["Inbox", "Inbox/**"],
        local_transport=_unreachable_transport(),
        web_transport=server.transport(),
        sleep_fn=lambda _: None,
    )
    res = writer.write_items([_make_paper(77)], attach_summary_note=False)

    assert len(res.created_keys) == 1
    assert res.created_keys[0] == server.items[0]["key"]
    assert len(server.items) == 1
    assert res.errors == []


@pytest.mark.parametrize("status_code", [400, 401, 403, 404, 422])
def test_permanent_4xx_fails_fast_without_retry(status_code: int):
    server = StubZoteroServer(
        mode="web",
        collections=[
            {"key": "COL_INBOX", "data": {"name": "Inbox", "parentCollection": False}},
            {"key": "COL_DD", "data": {"name": "Daily-Digest", "parentCollection": "COL_INBOX"}},
        ],
    )
    server.scripted_post_effects.append(httpx.Response(status_code, json={"error": "permanent"}))

    sleeps: list[float] = []
    writer = SafeZoteroWriter(
        user_id="999",
        api_key="web-secret-key",
        ignore_path=["Inbox", "Inbox/**"],
        local_transport=_unreachable_transport(),
        web_transport=server.transport(),
        sleep_fn=sleeps.append,
    )
    with pytest.raises(ZoteroWriteError) as exc_info:
        writer.write_items([_make_paper(88)], attach_summary_note=False)

    assert exc_info.value.status_code == status_code
    item_posts = [r for r in server.request_log if r["method"] == "POST" and r["path"].endswith("/items")]
    assert len(item_posts) == 1
    assert sleeps == []


def test_429_retry_after_and_200_backoff_headers_are_honored():
    server = StubZoteroServer(
        mode="web",
        collections=[
            {"key": "COL_INBOX", "data": {"name": "Inbox", "parentCollection": False}},
            {"key": "COL_DD", "data": {"name": "Daily-Digest", "parentCollection": "COL_INBOX"}},
        ],
    )
    server.scripted_get_headers.append({"Backoff": "2"})
    server.scripted_post_effects.append(
        httpx.Response(429, headers={"Retry-After": "3"}, json={"error": "rate limited"})
    )

    sleeps: list[float] = []
    writer = SafeZoteroWriter(
        user_id="999",
        api_key="web-secret-key",
        ignore_path=["Inbox", "Inbox/**"],
        local_transport=_unreachable_transport(),
        web_transport=server.transport(),
        sleep_fn=sleeps.append,
    )
    res = writer.write_items([_make_paper(89)], attach_summary_note=False)

    assert len(res.created_keys) == 1
    assert any(s >= 1.5 for s in sleeps)
    assert 3.0 in sleeps


def test_validate_zotero_payload_allowlists_and_rejections():
    assert len(ZOTERO_ITEM_FIELDS["preprint"]) == 26
    assert len(ZOTERO_ITEM_FIELDS["blogPost"]) == 19
    assert len(ZOTERO_ITEM_FIELDS["webpage"]) == 20
    assert len(ZOTERO_ITEM_FIELDS["note"]) == 5

    assert validate_zotero_payload(
        {
            "itemType": "preprint",
            "title": "Valid Preprint",
            "repository": "arXiv",
            "archiveID": "arXiv:2612.00001",
            "creators": [{"creatorType": "author", "firstName": "Ada", "lastName": "Lovelace"}],
            "collections": ["COL1"],
            "tags": [{"tag": "daily-digest-auto"}],
        }
    ) == []
    assert validate_zotero_payload(
        {
            "itemType": "blogPost",
            "title": "Valid Blog",
            "blogTitle": "Lil'Log",
            "creators": [{"creatorType": "author", "name": "Anthropic"}],
            "collections": ["COL1"],
        }
    ) == []
    assert validate_zotero_payload(
        {
            "itemType": "webpage",
            "title": "Valid Page",
            "websiteTitle": "Docs",
            "creators": [{"creatorType": "contributor", "name": "Team"}],
            "collections": ["COL1"],
        }
    ) == []
    assert validate_zotero_payload(
        {
            "itemType": "note",
            "parentItem": "PARENT01",
            "note": "<p>Summary</p>",
            "tags": [{"tag": "daily-digest-summary"}],
        }
    ) == []
    assert validate_zotero_payload(
        {
            "itemType": "note",
            "note": "<p>Standalone note</p>",
            "collections": ["COL1"],
        }
    ) == []

    assert validate_zotero_payload({"itemType": "fakeItemType", "title": "X"})

    unknown_errs = validate_zotero_payload(
        {"itemType": "blogPost", "title": "X", "repository": "arXiv"}
    )
    assert any("repository" in e for e in unknown_errs)

    creator_errs = validate_zotero_payload(
        {
            "itemType": "blogPost",
            "title": "X",
            "creators": [{"creatorType": "editor", "name": "Someone"}],
        }
    )
    assert any("creatorType" in e for e in creator_errs)

    mixed_errs = validate_zotero_payload(
        {
            "itemType": "preprint",
            "title": "X",
            "creators": [{"creatorType": "author", "name": "Org", "lastName": "Person"}],
        }
    )
    assert mixed_errs

    child_col_errs = validate_zotero_payload(
        {
            "itemType": "note",
            "parentItem": "PARENT01",
            "note": "<p>Bad child note</p>",
            "collections": [],
        }
    )
    assert any("collections" in e for e in child_col_errs)

    with pytest.raises(ValueError, match="Invalid Zotero payload"):
        _assert_valid_payloads(
            [
                {
                    "itemType": "note",
                    "parentItem": "PARENT01",
                    "note": "<p>Bad child note</p>",
                    "collections": ["COL1"],
                }
            ]
        )


def test_schema_validation_raises_value_error_before_any_http_post(monkeypatch: pytest.MonkeyPatch):
    server = StubZoteroServer(
        mode="web",
        collections=[
            {"key": "COL_INBOX", "data": {"name": "Inbox", "parentCollection": False}},
            {"key": "COL_DD", "data": {"name": "Daily-Digest", "parentCollection": "COL_INBOX"}},
        ],
    )
    writer = SafeZoteroWriter(
        user_id="999",
        api_key="web-secret-key",
        ignore_path=["Inbox", "Inbox/**"],
        local_transport=_unreachable_transport(),
        web_transport=server.transport(),
        sleep_fn=lambda _: None,
    )

    def _bad_builder(paper: Paper, collection_key: str) -> dict[str, Any]:
        payload = build_item_payload(paper, collection_key)
        payload["bogusField"] = "nope"
        return payload

    import zotero_arxiv_daily.zotero_writer as zw

    monkeypatch.setattr(zw, "build_item_payload", _bad_builder)
    with pytest.raises(ValueError, match="bogusField"):
        writer.write_items([_make_paper(1)], attach_summary_note=False)

    assert sum(1 for r in server.request_log if r["method"] == "POST") == 0


def test_from_config_composes_base_yaml_cleanly():
    config_dir = str(Path(__file__).resolve().parent.parent / "config")
    GlobalHydra.instance().clear()
    try:
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            cfg = compose(config_name="base")
    finally:
        GlobalHydra.instance().clear()

    writer = SafeZoteroWriter.from_config(cfg, local_transport=_unreachable_transport())
    assert writer.intake_collection == "Inbox/Daily-Digest"
    assert writer.ignore_path == ["Inbox", "Inbox/**"]
    assert writer.detect_transport() in ("web_api", "pending_queue")


def test_collection_creation_http_412_reconciles_existing_collection():
    server = StubZoteroServer(mode="web", token_replay_status=412)
    server.scripted_post_effects.append(
        {"commit_then_fail": httpx.ReadTimeout("timeout after creating Inbox")}
    )
    writer = SafeZoteroWriter(
        user_id="999",
        api_key="web-secret-key",
        intake_collection="Inbox/Daily-Digest",
        ignore_path=["Inbox", "Inbox/**"],
        local_transport=_unreachable_transport(),
        web_transport=server.transport(),
        sleep_fn=lambda _: None,
    )
    res = writer.write_items([_make_paper(1)], attach_summary_note=False)
    assert len(res.created_keys) == 1
    assert [c["data"]["name"] for c in server.collections] == ["Inbox", "Daily-Digest"]


def test_item_and_child_note_builders():
    blog = _make_paper(
        1,
        source="blog",
        item_kind="blog",
        source_id="lilian_weng",
        source_name="Lilian Weng - Lil'Log",
        title="Agent Memory",
        authors=["Weng, Lilian", "OpenAI"],
        url="https://www.lilianweng.github.io/posts/memory/?utm_source=x",
        tldr="T" * 2500,
        published="2026-12-10",
        doi=None,
    )
    blog_payload = build_item_payload(blog, "COL_DD")
    assert validate_zotero_payload(blog_payload) == []
    assert blog_payload["itemType"] == "blogPost"
    assert blog_payload["blogTitle"] == "Lilian Weng - Lil'Log"
    assert blog_payload["url"] == "https://lilianweng.github.io/posts/memory"
    assert len(blog_payload["abstractNote"]) == 2000
    assert blog_payload["creators"] == [
        {"creatorType": "author", "firstName": "Lilian", "lastName": "Weng"},
        {"creatorType": "author", "name": "OpenAI"},
    ]
    assert blog_payload["tags"] == [
        {"tag": "daily-digest-auto"},
        {"tag": "source:lilian_weng"},
    ]

    pair = _make_paper(
        2,
        source="blog",
        item_kind="companion_pair",
        source_id="thinking_machines",
        source_name="Thinking Machines Lab",
        title="LoRA Without Regret",
        url="https://thinkingmachines.ai/blog/lora/",
        companion_url="https://arxiv.org/abs/2612.07246",
        canonical_id="arxiv:2612.07246",
        mechanism="Rank scaling <with> 'LR' & momentum",
        evidence_and_caveats="Tested up to 70B; <caveat>",
        zotero_neighbors=[
            ZoteroNeighbor(key="KEY9", title="LoRA <Orig>", date_added="2025-01-01", similarity=0.91)
        ],
    )
    pair_payload = build_item_payload(pair, "COL_DD")
    assert validate_zotero_payload(pair_payload) == []
    assert pair_payload["itemType"] == "preprint"
    assert pair_payload["repository"] == "arXiv"
    assert pair_payload["archiveID"] == "arXiv:2612.07246"
    assert pair_payload["url"] == "https://arxiv.org/abs/2612.07246"
    assert "Companion Blog: LoRA Without Regret (https://thinkingmachines.ai/blog/lora)" in pair_payload["extra"]
    assert pair_payload["title"] == "LoRA Without Regret"

    non_arxiv_pair = _make_paper(
        3,
        source="blog",
        item_kind="companion_pair",
        source_id="eugene_yan",
        source_name="Eugene Yan",
        title="Eval Patterns",
        url="https://eugeneyan.com/writing/evals/",
        pdf_url=None,
        companion_url="https://example.org/companion-report",
        canonical_id=None,
        doi=None,
    )
    non_arxiv_payload = build_item_payload(non_arxiv_pair, "COL_DD")
    assert validate_zotero_payload(non_arxiv_payload) == []
    assert non_arxiv_payload["itemType"] == "blogPost"

    note_payload = build_child_note_payload(pair, "PARENT99")
    assert validate_zotero_payload(note_payload) == []
    assert note_payload["itemType"] == "note"
    assert note_payload["parentItem"] == "PARENT99"
    assert "collections" not in note_payload
    assert note_payload["tags"] == [{"tag": "daily-digest-summary"}]
    note_html = note_payload["note"]
    assert "<h3>Daily Digest Summary</h3>" in note_html
    assert "Deep-Read" in note_html
    assert "https://thinkingmachines.ai/blog/lora" in note_html
    assert "Rank scaling &lt;with&gt; &#x27;LR&#x27; &amp; momentum" in note_html
    assert "&lt;caveat&gt;" in note_html
    assert "[KEY9] LoRA &lt;Orig&gt; (0.91)" in note_html


def test_ensure_intake_isolation_guard():
    ensure_intake_isolation("Inbox/Daily-Digest", ["Inbox", "Inbox/**"], None)
    ensure_intake_isolation("Inbox", ["Inbox", "Inbox/**"], None)
    ensure_intake_isolation("Inbox/Daily-Digest", None, ["Papers"])
    ensure_intake_isolation("Inbox/Daily-Digest", [], ["Papers", "Blogs/**"])

    with pytest.raises(ValueError):
        ensure_intake_isolation("Papers", ["Inbox", "Inbox/**"], None)
    with pytest.raises(ValueError):
        ensure_intake_isolation("Blogs", ["Inbox", "Inbox/**"], None)
    with pytest.raises(ValueError):
        ensure_intake_isolation("Inbox/Daily-Digest", None, None)
    with pytest.raises(ValueError):
        ensure_intake_isolation("Inbox/Daily-Digest", [], [])
    with pytest.raises(ValueError):
        ensure_intake_isolation("Papers/RL", ["Inbox/**"], ["Papers/**"])
    with pytest.raises(ValueError):
        ensure_intake_isolation("   ", ["Inbox/**"], None)

    with pytest.raises(ValueError):
        SafeZoteroWriter(
            intake_collection="Papers",
            ignore_path=["Inbox", "Inbox/**"],
            include_path=None,
        )


def test_pagination_over_100_items_and_batch_chunking_over_50():
    existing_collections = [
        {"key": f"EC{i:04d}", "data": {"name": f"Folder-{i}", "parentCollection": False}}
        for i in range(115)
    ]
    existing_items = [
        {
            "key": f"EI{i:04d}",
            "data": {
                "itemType": "preprint",
                "title": f"Existing {i}",
                "url": f"https://arxiv.org/abs/2501.{i:05d}",
            },
        }
        for i in range(135)
    ]

    server = StubZoteroServer(
        mode="web",
        paginate=True,
        page_limit=100,
        collections=existing_collections,
        items=existing_items,
    )
    writer = SafeZoteroWriter(
        user_id="999",
        api_key="web-secret-key",
        intake_collection="Inbox/Daily-Digest",
        ignore_path=["Inbox", "Inbox/**"],
        local_transport=_unreachable_transport(),
        web_transport=server.transport(),
        sleep_fn=lambda _: None,
    )

    dup_from_page_2 = _make_paper(999, url="https://arxiv.org/abs/2501.00130v2")
    incoming = [_make_paper(i) for i in range(65)] + [dup_from_page_2]

    res = writer.write_items(incoming, attach_summary_note=True)

    assert len(res.created_keys) == 65
    assert res.child_notes_created == 65
    assert len(res.skipped_duplicates) == 1
    assert res.skipped_duplicates[0]["existing_key"] == "EI0130"
    assert res.errors == []

    get_items = [r for r in server.request_log if r["method"] == "GET" and r["path"].endswith("/items")]
    get_cols = [r for r in server.request_log if r["method"] == "GET" and r["path"].endswith("/collections")]
    assert len(get_items) == 2
    assert len(get_cols) == 2

    item_posts = [r for r in server.request_log if r["method"] == "POST" and r["path"].endswith("/items")]
    assert [len(r["body"]) for r in item_posts] == [50, 15, 50, 15]
    assert all(len(r["body"]) <= 50 for r in item_posts)

    with writer._make_client("web_api") as client:
        col_keys = writer._post_collections_in_chunks(
            client,
            "web_api",
            [{"name": f"BatchCol-{i}", "parentCollection": False} for i in range(62)],
        )
    assert len(col_keys) == 62
    col_posts = [r for r in server.request_log if r["method"] == "POST" and r["path"].endswith("/collections")]
    assert [len(r["body"]) for r in col_posts[-2:]] == [50, 12]


def test_local_api_auto_detect_authorize_token_caching_and_no_token_logging(tmp_path: Path):
    token_path = tmp_path / "creds" / "local_zotero_token.json"
    local_server = StubZoteroServer(mode="local", server_id="srv-zot-10", paginate=False)

    log_messages: list[str] = []
    sink_id = logger.add(log_messages.append)
    try:
        writer = SafeZoteroWriter(
            user_id="999",
            api_key="super-secret-web-key",
            ignore_path=["Inbox", "Inbox/**"],
            local_token_path=token_path,
            local_transport=local_server.transport(),
            web_transport=_unreachable_transport(),
            sleep_fn=lambda _: None,
        )
        assert writer.detect_transport() == "local_api"

        res1 = writer.write_items([_make_paper(1)], attach_summary_note=True)
        assert res1.transport == "local_api"
        assert len(res1.created_keys) == 1
        assert res1.child_notes_created == 1

        auth_calls = [r for r in local_server.request_log if r["path"].endswith("/api/local/authorize")]
        assert len(auth_calls) == 1
        assert auth_calls[0]["headers"]["zotero-server-id"] == "srv-zot-10"
        assert auth_calls[0]["body"] == {"appName": "zotero-arxiv-daily", "remember": True}

        assert token_path.exists()
        assert stat.S_IMODE(token_path.stat().st_mode) == 0o600
        cached_data = json.loads(token_path.read_text(encoding="utf-8"))
        cached_token = cached_data["key"]
        assert cached_data["server_id"] == "srv-zot-10"

        res2 = writer.write_items([_make_paper(2)], attach_summary_note=False)
        assert len(res2.created_keys) == 1
        auth_calls_after = [r for r in local_server.request_log if r["path"].endswith("/api/local/authorize")]
        assert len(auth_calls_after) == 1

        local_server.authorized_tokens.clear()
        res3 = writer.write_items([_make_paper(3)], attach_summary_note=False)
        assert len(res3.created_keys) == 1
        auth_calls_reauth = [r for r in local_server.request_log if r["path"].endswith("/api/local/authorize")]
        assert len(auth_calls_reauth) == 2

        joined_logs = "\n".join(log_messages)
        assert cached_token not in joined_logs
        assert "super-secret-web-key" not in joined_logs
        for tok in local_server.authorized_tokens:
            assert tok not in joined_logs
    finally:
        logger.remove(sink_id)


def test_local_authorize_denial_raises_permission_error(tmp_path: Path):
    local_server = StubZoteroServer(mode="local", server_id="srv-deny", deny_authorize=True)
    writer = SafeZoteroWriter(
        ignore_path=["Inbox", "Inbox/**"],
        local_token_path=tmp_path / "tok.json",
        local_transport=local_server.transport(),
        sleep_fn=lambda _: None,
    )
    with pytest.raises(PermissionError):
        writer.write_items([_make_paper(1)], attach_summary_note=False)


def test_transport_fallback_pre_zotero10_local_to_web_api_and_pending_queue_roundtrip(tmp_path: Path):
    readonly_local = StubZoteroServer(mode="local", server_id=None)
    web_server = StubZoteroServer(mode="web")
    writer_web = SafeZoteroWriter(
        user_id="12345",
        api_key="web-secret-key",
        ignore_path=["Inbox", "Inbox/**"],
        local_transport=readonly_local.transport(),
        web_transport=web_server.transport(),
        sleep_fn=lambda _: None,
    )
    assert writer_web.detect_transport() == "web_api"
    web_res = writer_web.write_items([_make_paper(1)], attach_summary_note=False)
    assert web_res.transport == "web_api"
    assert len(web_res.created_keys) == 1

    queue_path = tmp_path / "queue" / "pending_zotero_saves.json"
    offline_writer = SafeZoteroWriter(
        user_id=None,
        api_key=None,
        ignore_path=["Inbox", "Inbox/**"],
        local_transport=_unreachable_transport(),
        web_transport=_unreachable_transport(),
        pending_queue_path=queue_path,
        sleep_fn=lambda _: None,
    )
    assert offline_writer.detect_transport() == "pending_queue"

    papers = [_make_paper(10), _make_paper(11)]
    q_res1 = offline_writer.write_items(papers, attach_summary_note=True)
    assert q_res1.transport == "pending_queue"
    assert q_res1.queued_path == str(queue_path)
    assert q_res1.created_keys == []
    assert queue_path.exists()
    queued = json.loads(queue_path.read_text(encoding="utf-8"))
    assert len(queued) == 2
    assert list(queue_path.parent.glob("*.tmp")) == []

    q_res2 = offline_writer.write_items(papers, attach_summary_note=True)
    assert len(q_res2.skipped_duplicates) == 2
    assert len(json.loads(queue_path.read_text(encoding="utf-8"))) == 2

    online_local = StubZoteroServer(mode="local", server_id="srv-online")
    online_writer = SafeZoteroWriter(
        ignore_path=["Inbox", "Inbox/**"],
        local_token_path=tmp_path / "tok.json",
        pending_queue_path=queue_path,
        local_transport=online_local.transport(),
        sleep_fn=lambda _: None,
    )
    flush_res = online_writer.flush_pending_queue()
    assert flush_res is not None
    assert flush_res.transport == "local_api"
    assert len(flush_res.created_keys) == 2
    assert flush_res.child_notes_created == 2
    assert json.loads(queue_path.read_text(encoding="utf-8")) == []


def test_dry_run_writes_zero_items_across_transports(tmp_path: Path):
    web_server = StubZoteroServer(
        mode="web",
        items=[{"key": "EX1", "data": {"itemType": "preprint", "url": "https://arxiv.org/abs/2612.10001"}}],
    )
    writer = SafeZoteroWriter(
        user_id="999",
        api_key="web-secret-key",
        ignore_path=["Inbox", "Inbox/**"],
        local_transport=_unreachable_transport(),
        web_transport=web_server.transport(),
        sleep_fn=lambda _: None,
    )
    res = writer.write_items([_make_paper(1), _make_paper(2)], dry_run=True, attach_summary_note=True)
    assert res.dry_run is True
    assert res.transport == "web_api"
    assert res.created_keys == []
    assert res.child_notes_created == 0
    assert len(res.skipped_duplicates) == 1
    assert sum(1 for r in web_server.request_log if r["method"] == "POST") == 0
    assert len(web_server.items) == 1

    queue_path = tmp_path / "never_written.json"
    offline_writer = SafeZoteroWriter(
        ignore_path=["Inbox", "Inbox/**"],
        local_transport=_unreachable_transport(),
        pending_queue_path=queue_path,
    )
    q_dry = offline_writer.write_items([_make_paper(2)], dry_run=True)
    assert q_dry.dry_run is True
    assert q_dry.transport == "pending_queue"
    assert q_dry.queued_path is None
    assert not queue_path.exists()


@pytest.mark.parametrize(
    ("selection", "total", "must_reads", "expected"),
    [
        ("1,3,4", 5, None, [0, 2, 3]),
        ("1-3, 5", 5, None, [0, 1, 2, 4]),
        ("3, 1, 1-2", 5, None, [0, 1, 2]),
        ("all", 4, None, [0, 1, 2, 3]),
        ("A", 3, None, [0, 1, 2]),
        ("m", 5, [3, 0, 3], [0, 3]),
        ("must", 5, [1, 4], [1, 4]),
        ("must-read", 5, [2], [2]),
        ("m, 5", 5, [0, 2], [0, 2, 4]),
        ("none", 5, [0], []),
        ("n", 5, [0], []),
        ("", 5, [0], []),
        ("   ", 5, [0], []),
        ("all", 0, None, []),
        ("none", 0, None, []),
    ],
)
def test_parse_selection_valid(
    selection: str,
    total: int,
    must_reads: list[int] | None,
    expected: list[int],
):
    assert parse_selection(selection, total, must_read_indices=must_reads) == expected


@pytest.mark.parametrize(
    ("selection", "total", "must_reads"),
    [
        ("0", 5, None),
        ("6", 5, None),
        ("1-6", 5, None),
        ("4-2", 5, None),
        ("1-2-3", 5, None),
        ("1-", 5, None),
        ("1,,3", 5, None),
        ("foo", 5, None),
        ("1", 0, None),
        ("m", 3, [5]),
        ("1", -1, None),
    ],
)
def test_parse_selection_rejects_invalid(
    selection: str,
    total: int,
    must_reads: list[int] | None,
):
    with pytest.raises(ValueError):
        parse_selection(selection, total, must_read_indices=must_reads)


def test_zotero10_local_api_requires_server_id_on_writes_and_handles_single_use_and_unwritable_cache(tmp_path):
    server_id = "wm0xXqyREbpY"
    state = {"keys": [], "auths": 0, "collections": [], "items": []}

    def handler(request: httpx.Request) -> httpx.Response:
        base_headers = {"Content-Type": "application/json", "Zotero-Server-ID": server_id}
        if request.method in ("POST", "PUT", "PATCH", "DELETE"):
            if request.headers.get("Zotero-Server-ID") != server_id:
                return httpx.Response(428, headers=base_headers, text="Zotero-Server-ID not provided")

        if request.method == "POST" and request.url.path == "/api/local/authorize":
            state["auths"] += 1
            key = f"SINGLEKEY{state['auths']:023d}"
            state["keys"].append(key)
            return httpx.Response(200, headers=base_headers, json={"key": key, "remember": False})

        if request.method == "GET" and request.url.path.endswith("/collections"):
            return httpx.Response(200, headers=base_headers, json=state["collections"])
        if request.method == "GET" and request.url.path.endswith("/items"):
            return httpx.Response(200, headers=base_headers, json=state["items"])

        if request.method == "POST" and (
            request.url.path.endswith("/collections") or request.url.path.endswith("/items")
        ):
            tok = request.headers.get("Authorization", "").removeprefix("Bearer ").strip()
            if tok not in state["keys"]:
                return httpx.Response(401, headers=base_headers, text="Invalid key")
            state["keys"].remove(tok)
            body = json.loads(request.content.decode("utf-8"))
            succ = {str(i): {"key": f"Z{len(state['items']) + i + 1:07d}"} for i in range(len(body))}
            if request.url.path.endswith("/collections"):
                for i, c in enumerate(body):
                    state["collections"].append({"key": succ[str(i)]["key"], "data": c})
            else:
                for i, it in enumerate(body):
                    state["items"].append({"key": succ[str(i)]["key"], "data": it})
            return httpx.Response(200, headers=base_headers, json={"successful": succ, "failed": {}})
        return httpx.Response(404, headers=base_headers)

    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x", encoding="utf-8")
    writer = SafeZoteroWriter(
        intake_collection="Inbox/Daily-Digest",
        ignore_path=["Inbox", "Inbox/**"],
        local_token_path=blocker / "token.json",
        local_transport=httpx.MockTransport(handler),
        sleep_fn=lambda _: None,
    )
    paper = _make_paper(10, url="https://arxiv.org/abs/2612.90001")
    res = writer.write_items([paper], attach_summary_note=True)
    assert res.transport == "local_api"
    assert len(res.created_keys) == 1
    assert res.child_notes_created == 1
    assert res.errors == []


def test_companion_pair_preprint_uses_arxiv_title_and_omits_blog_source_author():
    pair = Paper(
        source="blog",
        item_kind="companion_pair",
        source_id="lilian_weng",
        source_name="Lilian Weng - Lil'Log",
        title="Some Notes on Agentic Scaling",
        authors=["Alice Smith", "Bob Jones", "Lilian Weng - Lil'Log"],
        abstract="ArXiv abstract.",
        url="https://lilianweng.github.io/posts/agentic-scaling/",
        companion_url="https://arxiv.org/abs/2512.12345",
        companion_title="Scaling Agentic Intelligence",
        canonical_id="arxiv:2512.12345",
    )
    payload = build_item_payload(pair, "COL1")
    assert validate_zotero_payload(payload) == []
    assert payload["itemType"] == "preprint"
    assert payload["title"] == "Scaling Agentic Intelligence"
    assert payload["creators"] == [
        {"creatorType": "author", "firstName": "Alice", "lastName": "Smith"},
        {"creatorType": "author", "firstName": "Bob", "lastName": "Jones"},
    ]
    assert "Companion Blog: Some Notes on Agentic Scaling (https://lilianweng.github.io/posts/agentic-scaling)" in payload["extra"]

