"""Tests for zotero_arxiv_daily.digest_cli (monkeypatch + SimpleNamespace only)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import time
from types import SimpleNamespace

import numpy as np
from omegaconf import open_dict
import pytest

from zotero_arxiv_daily import digest_cli
from zotero_arxiv_daily.reranker.base import BaseReranker


def _create_sample_zotero_sqlite(db_path: Path) -> Path:
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE itemTypes (itemTypeID INTEGER PRIMARY KEY, typeName TEXT);
        CREATE TABLE fields (fieldID INTEGER PRIMARY KEY, fieldName TEXT);
        CREATE TABLE itemDataValues (valueID INTEGER PRIMARY KEY, value TEXT);
        CREATE TABLE items (itemID INTEGER PRIMARY KEY, itemTypeID INTEGER, key TEXT, dateAdded TEXT);
        CREATE TABLE deletedItems (itemID INTEGER PRIMARY KEY);
        CREATE TABLE itemData (itemID INTEGER, fieldID INTEGER, valueID INTEGER);
        CREATE TABLE collections (collectionID INTEGER PRIMARY KEY, collectionName TEXT, parentCollectionID INTEGER);
        CREATE TABLE collectionItems (itemID INTEGER, collectionID INTEGER);
        CREATE TABLE tags (tagID INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE itemTags (itemID INTEGER, tagID INTEGER);

        INSERT INTO itemTypes VALUES (1, 'preprint'), (2, 'conferencePaper'), (3, 'attachment');
        INSERT INTO fields VALUES (10, 'title'), (20, 'abstractNote');
        INSERT INTO collections VALUES (100, 'Vision', NULL), (101, 'Restoration', 100);
        INSERT INTO tags VALUES (1, 'diffusion'), (2, 'vsr');

        -- Valid item 1 (newer)
        INSERT INTO items VALUES (1, 1, 'KEY00001', '2026-10-02 12:00:00');
        INSERT INTO itemDataValues VALUES (1001, 'One-Step Video Restoration'), (1002, 'Fast video restoration abstract.');
        INSERT INTO itemData VALUES (1, 10, 1001), (1, 20, 1002);
        INSERT INTO collectionItems VALUES (1, 101);
        INSERT INTO itemTags VALUES (1, 1), (1, 2);

        -- Valid item 2 (older)
        INSERT INTO items VALUES (2, 2, 'KEY00002', '2026-08-15 09:30:00');
        INSERT INTO itemDataValues VALUES (2001, 'Dense Feature Upsampling'), (2002, 'DINO dense feature upsampling.');
        INSERT INTO itemData VALUES (2, 10, 2001), (2, 20, 2002);

        -- Deleted item (excluded)
        INSERT INTO items VALUES (3, 1, 'KEY00003', '2026-11-01 00:00:00');
        INSERT INTO deletedItems VALUES (3);
        INSERT INTO itemDataValues VALUES (3001, 'Deleted Paper'), (3002, 'Should be ignored.');
        INSERT INTO itemData VALUES (3, 10, 3001), (3, 20, 3002);

        -- Empty abstract item (excluded)
        INSERT INTO items VALUES (4, 1, 'KEY00004', '2026-11-02 00:00:00');
        INSERT INTO itemDataValues VALUES (4001, 'No Abstract Paper'), (4002, '');
        INSERT INTO itemData VALUES (4, 10, 4001), (4, 20, 4002);
        """
    )
    conn.commit()
    conn.close()
    return db_path


class FakeFeedEntry(dict):
    """Dict subclass supporting both attribute and .get() access like feedparser."""

    def __getattr__(self, name: str):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


def _make_feed_entry(
    paper_id: str,
    title: str,
    abstract: str,
    *,
    announce_type: str = "new",
    published_iso: str = "2026-12-08T01:00:00Z",
    primary_cat: str = "cs.CV",
) -> FakeFeedEntry:
    dt = datetime.fromisoformat(published_iso.replace("Z", "+00:00"))
    st = time.gmtime(int(dt.timestamp()))
    return FakeFeedEntry(
        id=f"oai:arXiv.org:{paper_id}",
        title=title,
        author="Alice Smith, Bob Jones",
        summary=f"arXiv:{paper_id} Announce Type: {announce_type}\nAbstract: {abstract}",
        link=f"https://arxiv.org/abs/{paper_id}",
        arxiv_announce_type=announce_type,
        arxiv_primary_category={"term": primary_cat},
        tags=[{"term": primary_cat}, {"term": "cs.AI"}],
        published_parsed=st,
        updated_parsed=st,
        arxiv_comment="12 pages",
    )


class StubReranker(BaseReranker):
    def get_similarity_score(self, s1: list[str], s2: list[str]) -> np.ndarray:
        # Deterministic descending similarity by candidate index
        n1, n2 = len(s1), len(s2)
        base = np.linspace(0.9, 0.2, num=n1, dtype=np.float32)[:, None]
        return np.repeat(base, n2, axis=1)


def test_load_zotero_corpus_sqlite_and_missing_file(tmp_path):
    missing = tmp_path / "missing.sqlite"
    with pytest.raises(FileNotFoundError):
        digest_cli.load_zotero_corpus_sqlite(missing)

    db_path = _create_sample_zotero_sqlite(tmp_path / "zotero.sqlite")
    objs, recs = digest_cli.load_zotero_corpus_sqlite(db_path)
    assert len(objs) == 2
    assert len(recs) == 2
    assert recs[0]["key"] == "KEY00001"
    assert recs[0]["paths"] == ["Vision/Restoration"]
    assert recs[0]["tags"] == ["diffusion", "vsr"]
    assert recs[1]["key"] == "KEY00002"
    assert recs[1]["paths"] == []


def test_load_zotero_corpus_cascade_local_http_sqlite_and_web(monkeypatch, tmp_path):
    def fake_requests_get(url, params=None, timeout=2.5):
        if url.endswith("/collections"):
            payload = [{"key": "C1", "data": {"name": "Papers", "parentCollection": False}}]
        else:
            payload = [
                {
                    "key": "IT1",
                    "data": {
                        "itemType": "preprint",
                        "title": "Local HTTP Paper",
                        "abstractNote": "Abstract from local HTTP",
                        "dateAdded": "2026-10-10T08:00:00Z",
                        "collections": ["C1"],
                        "tags": [{"tag": "flow"}],
                    },
                },
                {"key": "IT2", "data": {"itemType": "preprint", "title": "Empty", "abstractNote": ""}},
            ]
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: payload)

    monkeypatch.setattr(digest_cli.requests, "get", fake_requests_get)
    src, objs, recs = digest_cli.load_zotero_corpus(prefer_local_api=True)
    assert src == "local_http_api"
    assert len(objs) == 1
    assert recs[0]["paths"] == ["Papers"]
    assert recs[0]["tags"] == ["flow"]

    # When Local API fails, falls back to SQLite
    def fail_requests_get(*args, **kwargs):
        raise ConnectionError("offline")

    monkeypatch.setattr(digest_cli.requests, "get", fail_requests_get)
    db_path = _create_sample_zotero_sqlite(tmp_path / "zotero.sqlite")
    src2, objs2, _ = digest_cli.load_zotero_corpus(sqlite_path=db_path, prefer_local_api=True)
    assert src2 == "local_sqlite"
    assert len(objs2) == 2

    # When SQLite is also missing, falls back to Web API if env credentials present
    class StubZoteroClient:
        def __init__(self, uid, ltype, key):
            self.uid = uid

        def collections(self):
            return [{"key": "CW", "data": {"name": "CloudCol", "parentCollection": ""}}]

        def items(self, **kwargs):
            return [
                {
                    "key": "WEB1",
                    "data": {
                        "itemType": "journalArticle",
                        "title": "Cloud Paper",
                        "abstractNote": "Cloud abstract",
                        "dateAdded": "2026-09-01T00:00:00Z",
                        "collections": ["CW"],
                        "tags": [{"tag": "cloud"}],
                    },
                }
            ]

        def everything(self, x):
            return x

    monkeypatch.setattr(digest_cli.zotero, "Zotero", StubZoteroClient)
    src3, objs3, recs3 = digest_cli.load_zotero_corpus(
        sqlite_path=tmp_path / "absent.sqlite",
        prefer_local_api=False,
        env={"ZOTERO_ID": "123", "ZOTERO_KEY": "secret"},
    )
    assert src3 == "web_api"
    assert len(objs3) == 1
    assert recs3[0]["paths"] == ["CloudCol"]

    with pytest.raises(RuntimeError, match="No Zotero source available"):
        digest_cli.load_zotero_corpus(
            sqlite_path=tmp_path / "absent.sqlite",
            prefer_local_api=False,
            env={},
        )


def test_fetch_arxiv_rss_and_recent_api_candidates(monkeypatch):
    entries = [
        _make_feed_entry("2612.00001v1", "Paper One", "Abs 1", announce_type="new"),
        _make_feed_entry("2612.00001v1", "Paper One Dup", "Abs 1", announce_type="new"),
        _make_feed_entry("2612.00002v1", "Paper Cross", "Abs 2", announce_type="cross"),
    ]
    monkeypatch.setattr(
        digest_cli.feedparser,
        "parse",
        lambda url_or_xml: SimpleNamespace(status=200, entries=entries),
    )
    papers_new, meta_new = digest_cli.fetch_arxiv_rss_candidates(["cs.CV", "cs.AI"], include_cross_list=False)
    assert len(papers_new) == 1
    assert meta_new[papers_new[0].url]["paper_id"] == "2612.00001v1"

    papers_cross, _ = digest_cli.fetch_arxiv_rss_candidates(["cs.CV"], include_cross_list=True)
    assert len(papers_cross) == 2

    # Multi-day API stops cleanly once cutoff_utc is reached
    api_entries = [
        _make_feed_entry("2612.00010v1", "Fresh Paper", "Recent", published_iso="2026-12-07T18:00:00Z"),
        _make_feed_entry("2612.00009v1", "Old Paper", "Older than 2d", published_iso="2026-12-01T00:00:00Z"),
    ]
    monkeypatch.setattr(digest_cli, "_fetch_arxiv_api_page", lambda url, timeout=30.0: "<feed/>")
    monkeypatch.setattr(
        digest_cli.feedparser,
        "parse",
        lambda xml: SimpleNamespace(status=200, entries=api_entries),
    )
    now = datetime(2026, 12, 8, 3, 0, 0, tzinfo=timezone.utc)
    recent_papers, _ = digest_cli.fetch_arxiv_recent_api_candidates(["cs.CV", "cs.AI"], days=2, now=now)
    assert [p.title for p in recent_papers] == ["Fresh Paper"]


def test_strip_arxiv_html_for_reading_preserves_tables_and_strips_references():
    main_body = "# Paper Title\n\n" + ("Method and Table 1 results. " * 250) + "\n## 5 Conclusion\nGreat."
    refs = "\n## References\n" + ("[1] Citation entry.\n" * 800)
    cleaned = digest_cli.strip_arxiv_html_for_reading(main_body + refs, max_chars=20000)
    assert "Table 1 results." in cleaned
    assert "## 5 Conclusion" in cleaned
    assert "Citation entry." not in cleaned

    # Very long body before references keeps head + conclusion tail
    huge_body = "# Title\n" + ("A" * 15000) + "\n## Conclusion\n" + ("B" * 2000) + refs
    bounded = digest_cli.strip_arxiv_html_for_reading(huge_body, max_chars=12000)
    assert "...[APPENDIX/LATE-BODY TRUNCATED FOR CONTEXT BUDGET]..." in bounded
    assert "## Conclusion" in bounded
    assert "Citation entry." not in bounded


def test_stage_digest_bundle_and_cli_commands(monkeypatch, tmp_path, config):
    db_path = _create_sample_zotero_sqlite(tmp_path / "zotero.sqlite")
    with open_dict(config):
        config.executor.max_paper_num = 2
        config.zotero.include_path = ["Vision/**"]

    monkeypatch.setattr(digest_cli, "get_reranker_cls", lambda name: StubReranker)

    # Test empty RSS triggering automatic 3-day weekend API fallback
    monkeypatch.setattr(digest_cli, "fetch_arxiv_rss_candidates", lambda cats, include_cross_list=False: ([], {}))
    fake_candidates = []
    fake_meta = {}
    for i in range(1, 6):
        pid = f"2612.0000{i}v1"
        url = f"https://arxiv.org/abs/{pid}"
        fake_candidates.append(
            digest_cli.Paper(
                source="arxiv",
                title=f"Candidate {i}",
                authors=["Author A"],
                abstract=f"Abstract {i}",
                url=url,
                pdf_url=f"https://arxiv.org/pdf/{pid}",
            )
        )
        fake_meta[url] = {
            "paper_id": pid,
            "primary_category": "cs.CV",
            "categories": ["cs.CV"],
            "published": "2026-12-07T00:00:00+00:00",
            "comment": "",
        }

    monkeypatch.setattr(
        digest_cli,
        "fetch_arxiv_recent_api_candidates",
        lambda cats, days=3, max_results=600, now=None: (fake_candidates, fake_meta),
    )

    out_dir = tmp_path / "staged"
    manifest = digest_cli.stage_digest_bundle(
        out_dir=out_dir,
        config=config,
        days=1,
        sent_chunk_size=1,
        tail_chunk_size=2,
        sqlite_path=db_path,
        prefer_local_api=False,
    )
    assert manifest["candidate_source"] == "arxiv_api_3d_fallback"
    assert manifest["fallback_reason"] == "rss_empty_weekend_or_holiday"
    assert manifest["zotero_count"] == 1  # Filtered by include_path=["Vision/**"]
    assert manifest["sent_count"] == 2
    assert manifest["tail_count"] == 3
    assert len(manifest["sent_chunks"]) == 2
    assert len(manifest["tail_chunks"]) == 2
    assert (out_dir / "manifest.json").exists()
    assert (out_dir / "zotero_summary.json").exists()

    # Test CLI clean-html subcommand
    raw_md = tmp_path / "raw.md"
    clean_md = tmp_path / "clean.md"
    raw_md.write_text("# Title\n" + ("Body text " * 600) + "\n## References\nRef 1\n", encoding="utf-8")
    rc = digest_cli.main(["clean-html", "--input", str(raw_md), "--output", str(clean_md)])
    assert rc == 0
    assert "Ref 1" not in clean_md.read_text(encoding="utf-8")

    # Test CLI stage subcommand via monkeypatched stage_digest_bundle
    monkeypatch.setattr(digest_cli, "stage_digest_bundle", lambda **kwargs: {"ok": True, "sent_count": 2})
    rc_stage = digest_cli.main(["stage", "--out-dir", str(tmp_path / "cli_out"), "--no-local-api"])
    assert rc_stage == 0
    _ = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))



def _create_enriched_zotero_sqlite(db_path: Path) -> Path:
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE itemTypes (itemTypeID INTEGER PRIMARY KEY, typeName TEXT);
        CREATE TABLE fields (fieldID INTEGER PRIMARY KEY, fieldName TEXT);
        CREATE TABLE itemDataValues (valueID INTEGER PRIMARY KEY, value TEXT);
        CREATE TABLE items (itemID INTEGER PRIMARY KEY, itemTypeID INTEGER, key TEXT, dateAdded TEXT);
        CREATE TABLE deletedItems (itemID INTEGER PRIMARY KEY);
        CREATE TABLE itemData (itemID INTEGER, fieldID INTEGER, valueID INTEGER);
        CREATE TABLE collections (collectionID INTEGER PRIMARY KEY, collectionName TEXT, parentCollectionID INTEGER);
        CREATE TABLE collectionItems (itemID INTEGER, collectionID INTEGER);
        CREATE TABLE tags (tagID INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE itemTags (itemID INTEGER, tagID INTEGER);
        CREATE TABLE itemNotes (itemID INTEGER PRIMARY KEY, parentItemID INTEGER, note TEXT, title TEXT);

        INSERT INTO itemTypes VALUES
            (1, 'preprint'),
            (2, 'blogPost'),
            (3, 'webpage'),
            (4, 'note');
        INSERT INTO fields VALUES (10, 'title'), (20, 'abstractNote'), (30, 'url'), (40, 'DOI');
        INSERT INTO collections VALUES (100, 'Research', NULL), (101, 'Inbox', NULL);
        INSERT INTO tags VALUES
            (1, 'Computer Science - Machine Learning'),
            (2, 'quantization'),
            (3, 'agents');

        INSERT INTO items VALUES (1, 1, 'ZKEY0001', '2026-10-02 12:00:00');
        INSERT INTO itemDataValues VALUES
            (1001, 'Fast Quantized Attention'),
            (1002, 'INT4 attention kernels cut latency 2.1x.'),
            (1003, 'https://arxiv.org/abs/2610.00001'),
            (1004, '10.48550/arXiv.2610.00001');
        INSERT INTO itemData VALUES (1, 10, 1001), (1, 20, 1002), (1, 30, 1003), (1, 40, 1004);
        INSERT INTO collectionItems VALUES (1, 100);
        INSERT INTO itemTags VALUES (1, 1), (1, 2);

        INSERT INTO items VALUES (10, 4, 'NOTE0001', '2026-10-02 12:05:00');
        INSERT INTO itemNotes VALUES (10, 1, '<p>Comment: 15 pages, 8 figures</p>', 'Comment');
        INSERT INTO items VALUES (11, 4, 'NOTE0002', '2026-10-02 12:06:00');
        INSERT INTO itemNotes VALUES (11, 1, '<p>Compare against our Hopper FP8 kernel.</p>', 'Reading Note');
        INSERT INTO items VALUES (12, 4, 'NOTE0003', '2026-10-02 12:07:00');
        INSERT INTO deletedItems VALUES (12);
        INSERT INTO itemNotes VALUES (12, 1, '<p>Deleted note should be skipped.</p>', 'Deleted');

        INSERT INTO items VALUES (2, 2, 'ZKEY0002', '2026-10-05 09:00:00');
        INSERT INTO itemDataValues VALUES
            (2001, 'Building Reliable Coding Agents'),
            (2002, ''),
            (2003, 'https://www.anthropic.com/engineering/building-effective-agents');
        INSERT INTO itemData VALUES (2, 10, 2001), (2, 20, 2002), (2, 30, 2003);
        INSERT INTO collectionItems VALUES (2, 100);
        INSERT INTO itemTags VALUES (2, 3);
        """
    )
    conn.commit()
    conn.close()
    return db_path


def test_load_zotero_corpus_sqlite_enriched_schema_notes_blogs_and_tags(tmp_path):
    db_path = _create_enriched_zotero_sqlite(tmp_path / "zotero_enriched.sqlite")
    objs, recs = digest_cli.load_zotero_corpus_sqlite(db_path)

    assert len(objs) == 2
    by_key = {o.key: o for o in objs}
    p1 = by_key["ZKEY0001"]
    assert p1.item_type == "preprint"
    assert p1.url == "https://arxiv.org/abs/2610.00001"
    assert p1.doi == "10.48550/arXiv.2610.00001"
    assert p1.tags == ["quantization"]
    assert p1.notes == ["Compare against our Hopper FP8 kernel."]

    b2 = by_key["ZKEY0002"]
    assert b2.item_type == "blogPost"
    assert b2.title == "Building Reliable Coding Agents"
    assert b2.url == "https://www.anthropic.com/engineering/building-effective-agents"
    assert b2.tags == ["agents"]
    assert recs[0]["key"] == "ZKEY0002"
    assert recs[1]["notes"] == ["Compare against our Hopper FP8 kernel."]


def test_stage_with_blogs_verify_summary_and_mutated_failure(monkeypatch, tmp_path, config, capsys):
    db_path = _create_enriched_zotero_sqlite(tmp_path / "zotero.sqlite")
    with open_dict(config):
        config.executor.max_paper_num = 3
        config.executor.radar_max_deep_cards = 3
        config.executor.radar_max_quick_radar = 2
        config.zotero.ignore_path = ["Inbox", "Inbox/**"]

    monkeypatch.setattr(digest_cli, "get_reranker_cls", lambda name: StubReranker)

    fake_arxiv = [
        digest_cli.Paper(
            source="arxiv",
            title="LoRA Without Regret: Scaling Analysis",
            authors=["Alice Smith"],
            abstract="LoRA rank scaling achieves 2.4x faster training on 4B parameter models.",
            url="https://arxiv.org/abs/2612.00001v1",
            pdf_url="https://arxiv.org/pdf/2612.00001v1",
        ),
        digest_cli.Paper(
            source="arxiv",
            title="Paged KV Compression",
            authors=["Bob Jones"],
            abstract="INT4 KV cache reduces memory by 52% on long context.",
            url="https://arxiv.org/abs/2612.00002v1",
            pdf_url="https://arxiv.org/pdf/2612.00002v1",
        ),
        digest_cli.Paper(
            source="arxiv",
            title="Speculative Draft Trees",
            authors=["Carol Wu"],
            abstract="Draft tree verification speeds decoding by 1.8x.",
            url="https://arxiv.org/abs/2612.00003v1",
            pdf_url="https://arxiv.org/pdf/2612.00003v1",
        ),
        digest_cli.Paper(
            source="arxiv",
            title="Agent Memory Harness",
            authors=["Dan Lee"],
            abstract="Structured verification harness improves tool use accuracy by 18%.",
            url="https://arxiv.org/abs/2612.00004v1",
            pdf_url="https://arxiv.org/pdf/2612.00004v1",
        ),
    ]
    fake_meta = {
        p.url: {
            "paper_id": p.url.rsplit("/abs/", 1)[-1],
            "primary_category": "cs.AI",
            "categories": ["cs.AI"],
            "published": "2026-12-14T00:00:00+00:00",
            "comment": "",
        }
        for p in fake_arxiv
    }
    monkeypatch.setattr(
        digest_cli,
        "fetch_arxiv_rss_candidates",
        lambda cats, include_cross_list=False: (fake_arxiv, fake_meta),
    )

    fake_blogs = [
        digest_cli.Paper(
            source="blog",
            item_kind="blog",
            source_id="thinking_machines",
            source_name="Thinking Machines Lab",
            trust_tier=1,
            title="LoRA Without Regret",
            authors=["Thinking Machines Team"],
            abstract="Our LoRA scaling walkthrough linking https://arxiv.org/abs/2612.00001v1.",
            url="https://thinkingmachines.ai/blog/lora/",
            full_text="Companion post citing https://arxiv.org/abs/2612.00001v1 with 2.4x faster training.",
            published="2026-12-14",
            canonical_id="url:https://thinkingmachines.ai/blog/lora",
            linked_arxiv_ids=["2612.00001"],
            lane="blog",
        ),
        digest_cli.Paper(
            source="blog",
            item_kind="blog",
            source_id="lilian_weng",
            source_name="Lilian Weng - Lil'Log",
            trust_tier=1,
            title="Reward Hacking in RL Post-Training",
            authors=["Lilian Weng"],
            abstract="Taxonomy of reward hacking failure modes and verifier mitigations.",
            url="https://lilianweng.github.io/posts/2026-12-14-reward-hacking/",
            full_text="Detailed analysis of GRPO reward hacking and mitigation strategies.",
            published="2026-12-14",
            canonical_id="url:https://lilianweng.github.io/posts/2026-12-14-reward-hacking",
            lane="blog",
        ),
    ]
    monkeypatch.setattr(
        digest_cli.BlogRetriever,
        "retrieve_blog_posts",
        lambda self, days=None, update_watermark=False, now=None: fake_blogs,
    )

    out_dir = tmp_path / "staged_blogs"
    manifest = digest_cli.stage_digest_bundle(
        out_dir=out_dir,
        config=config,
        days=1,
        include_blogs=True,
        sqlite_path=db_path,
        prefer_local_api=False,
    )

    assert manifest["blog_count"] == 2
    assert manifest["companion_pair_count"] == 1
    assert manifest["tail_rescue_count"] >= 1
    assert Path(manifest["radar_digest_path"]).exists()
    assert Path(manifest["radar_brief_path"]).exists()
    assert Path(manifest["radar_html_path"]).exists()
    assert (out_dir / "blog_candidates.json").exists()
    assert (out_dir / "tail_rescues.json").exists()

    radar_snapshot = json.loads(Path(manifest["radar_digest_path"]).read_text(encoding="utf-8"))
    assert "ZKEY0001" in radar_snapshot["zotero_by_key"]
    assert len(radar_snapshot["companion_pairs"]) == 1
    assert any(it["item_kind"] == "companion_pair" for it in radar_snapshot["items"])
    assert [it["index"] for it in radar_snapshot["items"]] == list(range(1, len(radar_snapshot["items"]) + 1))

    rc_ok = digest_cli.main(
        [
            "verify-summary",
            "--summary",
            manifest["radar_brief_path"],
            "--snapshot",
            manifest["radar_digest_path"],
        ]
    )
    assert rc_ok == 0
    ok_payload = json.loads(capsys.readouterr().out)
    assert ok_payload["passed"] is True
    assert ok_payload["companion_pairs_merged"] == 1

    mutated_md = tmp_path / "mutated_brief.md"
    original_text = Path(manifest["radar_brief_path"]).read_text(encoding="utf-8")
    mutated_text = original_text.replace(
        "\n---\n",
        "\n- **99. [Fake Link](https://hallucinated.example.com/nope)**: Claims 99.9% accuracy gain.\n\n---\n",
        1,
    )
    mutated_md.write_text(mutated_text, encoding="utf-8")
    rc_bad = digest_cli.main(
        [
            "verify-summary",
            "--summary",
            str(mutated_md),
            "--snapshot",
            manifest["radar_digest_path"],
        ]
    )
    assert rc_bad == 1
    bad_payload = json.loads(capsys.readouterr().out)
    assert bad_payload["passed"] is False
    assert any("Ungrounded URL" in f for f in bad_payload["failures"])
    assert any("Ungrounded quantitative claim" in f for f in bad_payload["failures"])


def test_cli_save_to_zotero_pick_must_read_dry_run_and_interactive(monkeypatch, tmp_path, capsys):
    import httpx

    from zotero_arxiv_daily.zotero_writer import SafeZoteroWriter

    radar_json_path = tmp_path / "radar_digest.json"
    radar_json_path.write_text(
        json.dumps(
            {
                "date": "2026-12-15",
                "items": [
                    {
                        "index": 1,
                        "source": "blog",
                        "item_kind": "companion_pair",
                        "source_id": "thinking_machines",
                        "source_name": "Thinking Machines Lab",
                        "action": "Deep-Read",
                        "lane": "core",
                        "score": 8.4,
                        "theme": "RL Post-Training",
                        "title": "LoRA Without Regret",
                        "authors": ["Alice Smith"],
                        "abstract": "Scaling LoRA rank and learning rate.",
                        "url": "https://thinkingmachines.ai/blog/lora/",
                        "companion_url": "https://arxiv.org/abs/2612.07246",
                        "canonical_id": "arxiv:2612.07246",
                        "published": "2026-12-14",
                        "mechanism": "Unified scaling law.",
                        "evidence_and_caveats": "2.4x faster training.",
                        "zotero_delta": "[ZKEY0001] *Fast Quantized Attention* (sim 0.8500)",
                        "zotero_neighbors": [
                            {
                                "key": "ZKEY0001",
                                "title": "Fast Quantized Attention",
                                "date_added": "2026-10-02",
                                "similarity": 0.85,
                            }
                        ],
                    },
                    {
                        "index": 2,
                        "source": "blog",
                        "item_kind": "blog",
                        "source_id": "vllm_blog",
                        "source_name": "vLLM Blog",
                        "action": "Save-to-Inbox",
                        "lane": "blog",
                        "score": 7.1,
                        "theme": "Inference & Systems",
                        "title": "FP8 KV Cache Kernels",
                        "authors": ["vLLM Team"],
                        "abstract": "FP8 kernels speed up serving.",
                        "url": "https://blog.vllm.ai/fp8-kv-cache/",
                        "published": "2026-12-14",
                    },
                    {
                        "index": 3,
                        "source": "arxiv",
                        "item_kind": "paper",
                        "action": "Skim",
                        "lane": "core",
                        "score": 6.2,
                        "theme": "Core Research",
                        "title": "Secondary ArXiv Preprint",
                        "authors": ["Bob Jones"],
                        "abstract": "Secondary abstract.",
                        "url": "https://arxiv.org/abs/2612.99999",
                        "pdf_url": "https://arxiv.org/pdf/2612.99999",
                        "published": "2026-12-14",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    posted_batches: list[list[dict]] = []
    created_seq = iter(["NEWKEY01", "NOTE0001", "NEWKEY02", "NOTE0002", "NEWKEY03", "NOTE0003"])

    def web_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/collections"):
            return httpx.Response(
                200,
                json=[
                    {"key": "COLINBOX", "data": {"name": "Inbox", "parentCollection": False}},
                    {"key": "COLDAILY", "data": {"name": "Daily-Digest", "parentCollection": "COLINBOX"}},
                ],
            )
        if request.method == "GET" and request.url.path.endswith("/items"):
            return httpx.Response(200, json=[])
        if request.method == "POST" and request.url.path.endswith("/items"):
            batch = json.loads(request.content.decode("utf-8"))
            posted_batches.append(batch)
            successful = {str(i): {"key": next(created_seq)} for i in range(len(batch))}
            return httpx.Response(200, json={"successful": successful, "failed": {}})
        return httpx.Response(404)

    def offline_local_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("local zotero offline")

    def fake_from_config(cfg, **overrides):
        return SafeZoteroWriter(
            user_id="123456",
            api_key="test-key",
            intake_collection=overrides.get("intake_collection", "Inbox/Daily-Digest"),
            ignore_path=["Inbox", "Inbox/**"],
            local_transport=httpx.MockTransport(offline_local_handler),
            web_transport=httpx.MockTransport(web_handler),
            sleep_fn=lambda _: None,
        )

    monkeypatch.setattr(digest_cli.SafeZoteroWriter, "from_config", fake_from_config)

    rc_dry = digest_cli.main(
        ["save-to-zotero", "--from", str(radar_json_path), "--pick", "1,3", "--dry-run"]
    )
    assert rc_dry == 0
    out_dry = capsys.readouterr().out
    assert "# | Action | Type | Title" in out_dry
    assert "1 | Deep-Read | Companion | LoRA Without Regret" in out_dry
    assert '"dry_run": true' in out_dry
    assert posted_batches == []

    rc_must = digest_cli.main(
        ["save-to-zotero", "--from", str(radar_json_path), "--all-must-read"]
    )
    assert rc_must == 0
    out_must = capsys.readouterr().out
    assert '"created_keys": [' in out_must
    assert '"child_notes_created": 1' in out_must
    assert len(posted_batches) == 2
    assert posted_batches[0][0]["itemType"] == "preprint"
    assert posted_batches[0][0]["archiveID"] == "arXiv:2612.07246"
    assert posted_batches[1][0]["itemType"] == "note"
    assert "collections" not in posted_batches[1][0]

    posted_batches.clear()
    monkeypatch.setattr("builtins.input", lambda prompt: "2")
    rc_inter = digest_cli.main(["save-to-zotero", "--from", str(radar_json_path)])
    assert rc_inter == 0
    _ = capsys.readouterr().out
    assert len(posted_batches) == 2
    assert posted_batches[0][0]["itemType"] == "blogPost"
    assert posted_batches[0][0]["blogTitle"] == "vLLM Blog"

    posted_batches.clear()
    monkeypatch.setattr("builtins.input", lambda prompt: "none")
    rc_none = digest_cli.main(["save-to-zotero", "--from", str(radar_json_path)])
    assert rc_none == 0
    out_none = capsys.readouterr().out
    assert "No items selected; nothing saved to Zotero." in out_none
    assert posted_batches == []

    curated_path = tmp_path / "curated_results.json"
    curated_path.write_text(
        json.dumps(
            {
                "deepCards": [
                    {
                        "rank": 1,
                        "paper_id": "2612.55555v1",
                        "title": "Curated Card Paper",
                        "authors_and_affiliations": "Jane Doe, John Roe (MIT)",
                        "interest_tier": "must_read",
                        "one_line_takeaway": "Key curated takeaway.",
                        "email_score": 8.9,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    loaded_curated = digest_cli.load_papers_from_digest_payload(
        json.loads(curated_path.read_text(encoding="utf-8"))
    )
    assert len(loaded_curated) == 1
    assert loaded_curated[0].action == "Deep-Read"
    assert loaded_curated[0].url == "https://arxiv.org/abs/2612.55555v1"
    assert loaded_curated[0].authors == ["Jane Doe", "John Roe"]
