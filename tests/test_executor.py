"""Tests for zotero_arxiv_daily.executor: normalize_path_patterns, filter_corpus, fetch_zotero_corpus, E2E."""

from datetime import datetime

import pytest
from omegaconf import OmegaConf, open_dict

from zotero_arxiv_daily.executor import Executor, normalize_path_patterns
from zotero_arxiv_daily.protocol import CorpusPaper


@pytest.mark.parametrize(
    ("user_agent", "expected_headers"),
    [
        ("zotero-arxiv-daily/1.0", {"User-Agent": "zotero-arxiv-daily/1.0"}),
        ("", None),
        (None, None),
    ],
)
def test_executor_configures_optional_llm_user_agent(config, monkeypatch, user_agent, expected_headers):
    captured_kwargs = {}

    def make_openai_client(**kwargs):
        captured_kwargs.update(kwargs)
        return object()

    monkeypatch.setattr("zotero_arxiv_daily.executor.OpenAI", make_openai_client)
    with open_dict(config):
        config.llm.api.user_agent = user_agent

    Executor(config)

    if expected_headers is None:
        assert "default_headers" not in captured_kwargs
    else:
        assert captured_kwargs["default_headers"] == expected_headers


@pytest.mark.parametrize("user_agent", [123, True, ["custom-client/2.0"]])
def test_executor_rejects_non_string_llm_user_agent(config, user_agent):
    with open_dict(config):
        config.llm.api.user_agent = user_agent

    with pytest.raises(TypeError, match="config.llm.api.user_agent must be a string or null"):
        Executor(config)


def test_executor_defaults_siliconflow_model_when_unset(config, monkeypatch):
    monkeypatch.delenv("MODEL_NAME", raising=False)
    monkeypatch.setattr("zotero_arxiv_daily.executor.OpenAI", lambda **kwargs: object())
    with open_dict(config):
        config.llm.api.base_url = "https://api.siliconflow.cn/v1"
        config.llm.generation_kwargs.model = ""
        config.llm.language = ""

    executor = Executor(config)
    assert executor.config.llm.generation_kwargs.model == "Qwen/Qwen3-8B"
    assert executor.config.llm.generation_kwargs.max_tokens == 4096
    assert executor.config.llm.generation_kwargs.extra_body == {"enable_thinking": False}
    assert executor.config.llm.language == "English"


# ---------------------------------------------------------------------------
# normalize_path_patterns — migrated from test_include_path.py
# ---------------------------------------------------------------------------


def test_normalize_path_patterns_rejects_single_string_for_include_path():
    with pytest.raises(TypeError, match="config.zotero.include_path must be a list"):
        normalize_path_patterns("2026/survey/**", "include_path")


def test_normalize_path_patterns_accepts_list_config_for_include_path():
    include_path = OmegaConf.create(["2026/survey/**", "2026/reading-group/**"])
    assert normalize_path_patterns(include_path, "include_path") == [
        "2026/survey/**",
        "2026/reading-group/**",
    ]


def test_normalize_path_patterns_rejects_single_string_for_ignore_path():
    with pytest.raises(TypeError, match="config.zotero.ignore_path must be a list"):
        normalize_path_patterns("archive/**", "ignore_path")


def test_normalize_path_patterns_accepts_list_config_for_ignore_path():
    ignore_path = OmegaConf.create(["archive/**", "2025/**"])
    assert normalize_path_patterns(ignore_path, "ignore_path") == ["archive/**", "2025/**"]


def test_normalize_path_patterns_accepts_empty_list():
    assert normalize_path_patterns([], "ignore_path") == []


def test_normalize_path_patterns_accepts_none():
    assert normalize_path_patterns(None, "include_path") is None


# ---------------------------------------------------------------------------
# filter_corpus — migrated from test_include_path.py
# ---------------------------------------------------------------------------


def _make_executor(include_patterns=None, ignore_patterns=None):
    executor = Executor.__new__(Executor)
    executor.include_path_patterns = normalize_path_patterns(include_patterns, "include_path") if include_patterns else None
    executor.ignore_path_patterns = normalize_path_patterns(ignore_patterns, "ignore_path") if ignore_patterns else None
    return executor


def test_filter_corpus_matches_any_path_against_any_pattern():
    executor = _make_executor(include_patterns=["2026/survey/**", "2026/reading-group/**"])
    corpus = [
        CorpusPaper(title="Survey Paper", abstract="", added_date=datetime(2026, 1, 1), paths=["2026/survey/topic-a", "archive/misc"]),
        CorpusPaper(title="Reading Group Paper", abstract="", added_date=datetime(2026, 1, 2), paths=["notes/inbox", "2026/reading-group/week-1"]),
        CorpusPaper(title="Excluded Paper", abstract="", added_date=datetime(2026, 1, 3), paths=["2025/other/topic"]),
    ]
    filtered = executor.filter_corpus(corpus)
    assert [p.title for p in filtered] == ["Survey Paper", "Reading Group Paper"]


def test_filter_corpus_excludes_papers_matching_ignore_path():
    executor = _make_executor(ignore_patterns=["archive/**", "2025/**"])
    corpus = [
        CorpusPaper(title="Active Paper", abstract="", added_date=datetime(2026, 1, 1), paths=["2026/survey/topic-a"]),
        CorpusPaper(title="Archived Paper", abstract="", added_date=datetime(2026, 1, 2), paths=["archive/misc"]),
        CorpusPaper(title="Old Paper", abstract="", added_date=datetime(2026, 1, 3), paths=["2025/other/topic"]),
    ]
    filtered = executor.filter_corpus(corpus)
    assert [p.title for p in filtered] == ["Active Paper"]


def test_filter_corpus_ignore_path_takes_precedence_over_include_path():
    executor = _make_executor(include_patterns=["2026/**"], ignore_patterns=["2026/ignore/**"])
    corpus = [
        CorpusPaper(title="Included Paper", abstract="", added_date=datetime(2026, 1, 1), paths=["2026/survey/topic-a"]),
        CorpusPaper(title="Ignored Paper", abstract="", added_date=datetime(2026, 1, 2), paths=["2026/ignore/topic-b"]),
    ]
    filtered = executor.filter_corpus(corpus)
    assert [p.title for p in filtered] == ["Included Paper"]


def test_filter_corpus_no_filters_returns_all():
    executor = _make_executor()
    corpus = [
        CorpusPaper(title="Paper A", abstract="", added_date=datetime(2026, 1, 1), paths=["foo"]),
        CorpusPaper(title="Paper B", abstract="", added_date=datetime(2026, 1, 2), paths=["bar"]),
    ]
    filtered = executor.filter_corpus(corpus)
    assert filtered == corpus


# ---------------------------------------------------------------------------
# fetch_zotero_corpus
# ---------------------------------------------------------------------------


def test_fetch_zotero_corpus(config, monkeypatch):
    from tests.canned_responses import make_stub_zotero_client

    stub_zot = make_stub_zotero_client()
    monkeypatch.setattr("zotero_arxiv_daily.executor.zotero.Zotero", lambda *a, **kw: stub_zot)

    executor = Executor.__new__(Executor)
    executor.config = config
    corpus = executor.fetch_zotero_corpus()

    assert len(corpus) == 2
    assert corpus[0].title == "Stub Paper 1"
    assert "survey/topic-a" in corpus[0].paths[0]


def test_fetch_zotero_corpus_paper_with_zero_collections(config, monkeypatch):
    from tests.canned_responses import make_stub_zotero_client

    items = [
        {
            "data": {
                "title": "No Collection Paper",
                "abstractNote": "Abstract.",
                "dateAdded": "2026-03-01T00:00:00Z",
                "collections": [],
            }
        }
    ]
    stub_zot = make_stub_zotero_client(items=items)
    monkeypatch.setattr("zotero_arxiv_daily.executor.zotero.Zotero", lambda *a, **kw: stub_zot)

    executor = Executor.__new__(Executor)
    executor.config = config
    corpus = executor.fetch_zotero_corpus()

    assert len(corpus) == 1
    assert corpus[0].paths == []


# ---------------------------------------------------------------------------
# E2E: Executor.run()
# ---------------------------------------------------------------------------


def test_run_end_to_end(config, monkeypatch):
    """Full pipeline: Zotero fetch -> filter -> retrieve -> rerank -> TLDR -> email."""
    import smtplib

    from omegaconf import open_dict

    from tests.canned_responses import (
        make_sample_paper,
        make_stub_openai_client,
        make_stub_smtp,
        make_stub_zotero_client,
    )

    # Config: source=["arxiv"], reranker="api", send_empty=false
    with open_dict(config):
        config.executor.source = ["arxiv"]
        config.executor.reranker = "api"
        config.executor.send_empty = False

    # 1. Stub pyzotero
    stub_zot = make_stub_zotero_client()
    monkeypatch.setattr("zotero_arxiv_daily.executor.zotero.Zotero", lambda *a, **kw: stub_zot)

    # 2. Stub OpenAI (for reranker + TLDR/affiliations)
    stub_client = make_stub_openai_client()
    monkeypatch.setattr("zotero_arxiv_daily.executor.OpenAI", lambda **kw: stub_client)
    monkeypatch.setattr("zotero_arxiv_daily.reranker.api.OpenAI", lambda **kw: stub_client)
    retrieved = [
        make_sample_paper(title="E2E Paper 1", score=None),
        make_sample_paper(title="E2E Paper 2", score=None),
    ]

    # Import to register the arxiv retriever
    import zotero_arxiv_daily.retriever.arxiv_retriever  # noqa: F401

    from zotero_arxiv_daily.retriever.base import registered_retrievers

    monkeypatch.setattr(
        registered_retrievers["arxiv"],
        "retrieve_papers",
        lambda self: retrieved,
    )

    # 4. Stub SMTP
    sent = []
    monkeypatch.setattr(smtplib, "SMTP", make_stub_smtp(sent))

    # 5. Stub sleep (reranker/retriever)
    monkeypatch.setattr("zotero_arxiv_daily.retriever.base.sleep", lambda _: None)

    # 6. Run
    executor = Executor(config)
    executor.run()

    # Assertions
    assert len(sent) == 1, "Email should have been sent"
    _, _, email_body = sent[0]
    assert "text/html" in email_body

    import json
    from pathlib import Path

    snapshot = json.loads(Path(config.executor.digest_output_path).read_text(encoding="utf-8"))
    assert snapshot["sent_count"] == 2
    assert len(snapshot["papers"]) == 2
    assert {p["title"] for p in snapshot["papers"]} == {"E2E Paper 1", "E2E Paper 2"}


def test_run_no_papers_send_empty_false(config, monkeypatch):
    """When no papers are found and send_empty=false, no email is sent."""
    import smtplib

    from omegaconf import open_dict

    from tests.canned_responses import make_stub_openai_client, make_stub_smtp, make_stub_zotero_client

    with open_dict(config):
        config.executor.source = ["arxiv"]
        config.executor.reranker = "api"
        config.executor.send_empty = False

    stub_zot = make_stub_zotero_client()
    monkeypatch.setattr("zotero_arxiv_daily.executor.zotero.Zotero", lambda *a, **kw: stub_zot)

    stub_client = make_stub_openai_client()
    monkeypatch.setattr("zotero_arxiv_daily.executor.OpenAI", lambda **kw: stub_client)
    monkeypatch.setattr("zotero_arxiv_daily.reranker.api.OpenAI", lambda **kw: stub_client)

    import zotero_arxiv_daily.retriever.arxiv_retriever  # noqa: F401

    from zotero_arxiv_daily.retriever.base import registered_retrievers

    monkeypatch.setattr(registered_retrievers["arxiv"], "retrieve_papers", lambda self: [])

    sent = []
    monkeypatch.setattr(smtplib, "SMTP", make_stub_smtp(sent))
    monkeypatch.setattr("zotero_arxiv_daily.retriever.base.sleep", lambda _: None)

    executor = Executor(config)
    executor.run()

    assert len(sent) == 0, "No email should be sent when no papers and send_empty=false"


def test_run_no_papers_send_empty_true(config, monkeypatch):
    """When no papers are found and send_empty=true, empty email is sent."""
    import smtplib

    from omegaconf import open_dict

    from tests.canned_responses import make_stub_openai_client, make_stub_smtp, make_stub_zotero_client

    with open_dict(config):
        config.executor.source = ["arxiv"]
        config.executor.reranker = "api"
        config.executor.send_empty = True

    stub_zot = make_stub_zotero_client()
    monkeypatch.setattr("zotero_arxiv_daily.executor.zotero.Zotero", lambda *a, **kw: stub_zot)

    stub_client = make_stub_openai_client()
    monkeypatch.setattr("zotero_arxiv_daily.executor.OpenAI", lambda **kw: stub_client)
    monkeypatch.setattr("zotero_arxiv_daily.reranker.api.OpenAI", lambda **kw: stub_client)

    import zotero_arxiv_daily.retriever.arxiv_retriever  # noqa: F401

    from zotero_arxiv_daily.retriever.base import registered_retrievers

    monkeypatch.setattr(registered_retrievers["arxiv"], "retrieve_papers", lambda self: [])

    sent = []
    monkeypatch.setattr(smtplib, "SMTP", make_stub_smtp(sent))
    monkeypatch.setattr("zotero_arxiv_daily.retriever.base.sleep", lambda _: None)

    executor = Executor(config)
    executor.run()

    assert len(sent) == 1, "Email should be sent even with no papers when send_empty=true"
    _, _, body = sent[0]
    assert "text/html" in body


def test_run_returns_has_failures_flag(config, monkeypatch):
    from zotero_arxiv_daily.executor import Executor
    from tests.canned_responses import make_stub_zotero_client
    from zotero_arxiv_daily.retriever.base import registered_retrievers
    
    stub_zot = make_stub_zotero_client()
    import time
    monkeypatch.setattr(time, "sleep", lambda _: None)
    monkeypatch.setattr("zotero_arxiv_daily.executor.zotero.Zotero", lambda *a, **kw: stub_zot)
    
    def mock_retrieve(self):
        self.has_failures = True
        from tests.canned_responses import make_sample_paper
        return [make_sample_paper(title="E2E Paper 1", score=None)]
        
    monkeypatch.setattr(registered_retrievers["arxiv"], "retrieve_papers", mock_retrieve)
    
    # We must patch render_email and send_email to not crash since we're producing a fake paper
    monkeypatch.setattr("zotero_arxiv_daily.executor.render_email", lambda *a, **kw: "dummy email")
    monkeypatch.setattr("zotero_arxiv_daily.executor.send_email", lambda *a, **kw: None)

    # We must patch get_similarity_score on api reranker since it makes LLM calls
    from zotero_arxiv_daily.reranker.api import ApiReranker
    import numpy as np
    monkeypatch.setattr(ApiReranker, "get_similarity_score", lambda *a, **kw: np.zeros((1,1)))
    
    # Patch OpenAI client for generate_tldr
    from tests.canned_responses import make_stub_openai_client
    stub_client = make_stub_openai_client()
    monkeypatch.setattr("zotero_arxiv_daily.executor.OpenAI", lambda **kw: stub_client)

    executor = Executor(config)
    has_failures = executor.run()
    assert has_failures is True


def test_fetch_zotero_corpus_enriches_blogpost_notes_and_filters_boilerplate(config, monkeypatch):
    collections = [
        {"key": "C1", "data": {"name": "Research", "parentCollection": False}},
    ]
    bib_items = [
        {
            "key": "ZPAP0001",
            "data": {
                "itemType": "preprint",
                "title": "KV Cache Compression",
                "abstractNote": "INT4 KV cache quantization for serving.",
                "dateAdded": "2026-10-01T10:00:00Z",
                "collections": ["C1"],
                "url": "https://arxiv.org/abs/2610.00001",
                "DOI": "10.48550/arXiv.2610.00001",
                "tags": [
                    {"tag": "Computer Science - Machine Learning"},
                    {"tag": "quantization"},
                    {"tag": "kv-cache"},
                ],
            },
        },
        {
            "key": "ZBLG0002",
            "data": {
                "itemType": "blogPost",
                "title": "Serving Speculative Decoding at Scale",
                "abstractNote": "",
                "dateAdded": "2026-10-02T12:00:00Z",
                "collections": ["C1"],
                "url": "https://blog.vllm.ai/spec-decode/",
                "tags": [{"tag": "vllm"}],
            },
        },
        {
            "key": "ZEMP0003",
            "data": {
                "itemType": "preprint",
                "title": "Paper Without Abstract",
                "abstractNote": "",
                "dateAdded": "2026-10-03T12:00:00Z",
                "collections": ["C1"],
                "tags": [],
            },
        },
    ]
    note_items = [
        {
            "key": "N1",
            "data": {
                "itemType": "note",
                "parentItem": "ZPAP0001",
                "note": "<p>Comment: 14 pages, 6 figures</p>",
            },
        },
        {
            "key": "N2",
            "data": {
                "itemType": "note",
                "parentItem": "ZPAP0001",
                "note": "<p>12 pages, 5 figures</p>",
            },
        },
        {
            "key": "N3",
            "data": {
                "itemType": "note",
                "parentItem": "ZPAP0001",
                "note": "<p>Key insight: INT4 KV-cache cuts latency 2.3x.</p>",
            },
        },
    ]

    class RichZotStub:
        def everything(self, x):
            return x

        def collections(self):
            return collections

        def items(self, **kwargs):
            if kwargs.get("itemType") == "note":
                return note_items
            return bib_items

    monkeypatch.setattr("zotero_arxiv_daily.executor.zotero.Zotero", lambda *a, **kw: RichZotStub())
    executor = Executor.__new__(Executor)
    executor.config = config
    corpus = executor.fetch_zotero_corpus()

    assert len(corpus) == 2
    by_key = {c.key: c for c in corpus}
    paper_item = by_key["ZPAP0001"]
    assert paper_item.item_type == "preprint"
    assert paper_item.url == "https://arxiv.org/abs/2610.00001"
    assert paper_item.doi == "10.48550/arXiv.2610.00001"
    assert paper_item.tags == ["kv-cache", "quantization"]
    assert paper_item.notes == ["Key insight: INT4 KV-cache cuts latency 2.3x."]

    blog_item = by_key["ZBLG0002"]
    assert blog_item.item_type == "blogPost"
    assert blog_item.title == "Serving Speculative Decoding at Scale"
    assert blog_item.abstract == ""
    assert blog_item.tags == ["vllm"]

    class FailingNotesZotStub(RichZotStub):
        def items(self, **kwargs):
            if kwargs.get("itemType") == "note":
                raise RuntimeError("note API unavailable")
            return bib_items

    monkeypatch.setattr("zotero_arxiv_daily.executor.zotero.Zotero", lambda *a, **kw: FailingNotesZotStub())
    degraded_corpus = executor.fetch_zotero_corpus()
    assert len(degraded_corpus) == 2
    assert degraded_corpus[0].notes == []


def test_run_radar_mode_merges_companion_pair_renders_prototype_c_and_limits_llm_calls(
    config, monkeypatch, tmp_path
):
    import json
    from pathlib import Path
    import smtplib
    from types import SimpleNamespace

    import numpy as np

    from tests.canned_responses import make_sample_paper, make_stub_smtp
    from zotero_arxiv_daily import digest_cli
    from zotero_arxiv_daily.protocol import Paper
    from zotero_arxiv_daily.reranker.api import ApiReranker
    from zotero_arxiv_daily.retriever.base import registered_retrievers

    with open_dict(config):
        config.executor.source = ["arxiv", "blog"]
        config.executor.reranker = "api"
        config.executor.brief_format = "radar"
        config.executor.max_paper_num = 10
        config.executor.radar_max_deep_cards = 2
        config.executor.radar_max_quick_radar = 2
        config.executor.quiet_day_max_items = 2
        config.executor.send_empty = False
        config.zotero.ignore_path = ["Inbox", "Inbox/**"]
        config.zotero.write_back.enabled = False
        config.zotero.write_back.mode = "confirm"

    zot_items = [
        {
            "key": "ZKEY0001",
            "data": {
                "itemType": "preprint",
                "title": "LoRA Scaling Laws",
                "abstractNote": "Analysis of LoRA rank scaling and learning rate transfer.",
                "dateAdded": "2026-10-01T10:00:00Z",
                "collections": ["C1"],
                "tags": [{"tag": "lora"}],
            },
        },
        {
            "key": "ZKEY0002",
            "data": {
                "itemType": "conferencePaper",
                "title": "KV Cache Serving",
                "abstractNote": "Efficient paged attention and INT4 KV cache serving.",
                "dateAdded": "2026-09-01T10:00:00Z",
                "collections": ["C1"],
                "tags": [{"tag": "inference"}],
            },
        },
    ]

    class StubZot:
        def everything(self, x):
            return x

        def collections(self):
            return [{"key": "C1", "data": {"name": "Research", "parentCollection": False}}]

        def items(self, **kwargs):
            if kwargs.get("itemType") == "note":
                return []
            return zot_items

    monkeypatch.setattr("zotero_arxiv_daily.executor.zotero.Zotero", lambda *a, **kw: StubZot())

    arxiv_papers = [
        make_sample_paper(
            title="LoRA Without Regret: Theory",
            abstract="Formal derivation of LoRA scaling achieving 2.1x faster convergence.",
            url="https://arxiv.org/abs/2612.07246v1",
            pdf_url="https://arxiv.org/pdf/2612.07246v1",
            full_text="Section 1: LoRA scaling achieves 2.1x faster convergence on 4B models.",
        ),
        *[
            make_sample_paper(
                title=f"Core ArXiv Paper {i}",
                abstract=f"Abstract for core paper {i} with 15% lower latency.",
                url=f"https://arxiv.org/abs/2612.0000{i}",
                pdf_url=f"https://arxiv.org/pdf/2612.0000{i}",
                full_text=f"Full text for core paper {i} showing 15% lower latency.",
            )
            for i in range(2, 7)
        ],
    ]
    blog_posts = [
        Paper(
            source="blog",
            item_kind="blog",
            source_id="thinking_machines",
            source_name="Thinking Machines Lab",
            trust_tier=1,
            title="LoRA Without Regret",
            authors=["Thinking Machines Team"],
            abstract="Practical takeaways from our LoRA scaling study linking https://arxiv.org/abs/2612.07246v2.",
            url="https://thinkingmachines.ai/blog/lora/",
            full_text="Full blog walkthrough citing https://arxiv.org/abs/2612.07246v2 with 2.1x faster convergence.",
            published="2026-12-14",
            canonical_id="url:https://thinkingmachines.ai/blog/lora",
            linked_arxiv_ids=["2612.07246"],
            lane="blog",
        ),
        Paper(
            source="blog",
            item_kind="blog",
            source_id="vllm_blog",
            source_name="vLLM Blog",
            trust_tier=2,
            title="FP8 KV Cache Kernels in vLLM",
            authors=["vLLM Team"],
            abstract="Kernel benchmarks showing 38% throughput gain on Hopper GPUs.",
            url="https://blog.vllm.ai/fp8-kv-cache/",
            full_text="FP8 KV cache kernels deliver 38% throughput gain with zero accuracy loss.",
            published="2026-12-14",
            canonical_id="url:https://blog.vllm.ai/fp8-kv-cache",
            lane="blog",
        ),
    ]

    monkeypatch.setattr(registered_retrievers["arxiv"], "retrieve_papers", lambda self: arxiv_papers)
    monkeypatch.setattr(registered_retrievers["blog"], "retrieve_papers", lambda self: blog_posts)

    def deterministic_sim(self, s1, s2):
        n1, n2 = len(s1), len(s2)
        base = np.linspace(0.85, 0.35, num=n1, dtype=np.float64)[:, None]
        col_offsets = np.linspace(0.05, 0.0, num=n2, dtype=np.float64)[None, :]
        return np.clip(base + col_offsets, 0.0, 0.99)

    monkeypatch.setattr(ApiReranker, "get_similarity_score", deterministic_sim)

    tldr_calls = []

    def fake_chat_create(**kwargs):
        messages = kwargs.get("messages", [])
        sys_msg = messages[0]["content"] if messages else ""
        if "extracts affiliations" in sys_msg:
            content = '["Stanford University"]'
        elif "synthesize daily research radar summaries strictly in English as valid JSON" in sys_msg:
            content = json.dumps(
                {
                    "synthesis_bullets": [
                        "Companion LoRA analysis and FP8 serving kernels lead today's research radar."
                    ],
                    "items": [
                        {
                            "index": 1,
                            "theme": "RL Post-Training",
                            "action": "Deep-Read",
                            "mechanism": "Unified LoRA rank and learning-rate scaling across blog and paper.",
                            "evidence_and_caveats": "Achieves 2.1x faster convergence in primary experiments.",
                            "zotero_delta": "[ZKEY0001] *LoRA Scaling Laws*",
                            "one_line_summary": "LoRA scaling analysis with 2.1x faster convergence.",
                        }
                    ],
                }
            )
        else:
            tldr_calls.append(messages[1]["content"])
            content = "Grounded concise TLDR from primary abstract."
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )

    fake_openai = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_chat_create))
    )
    monkeypatch.setattr("zotero_arxiv_daily.executor.OpenAI", lambda **kw: fake_openai)
    monkeypatch.setattr("zotero_arxiv_daily.reranker.api.OpenAI", lambda **kw: fake_openai)

    zotero_write_called = []
    monkeypatch.setattr(
        "zotero_arxiv_daily.executor.SafeZoteroWriter.from_config",
        lambda *a, **kw: zotero_write_called.append((a, kw)),
    )

    sent = []
    monkeypatch.setattr(smtplib, "SMTP", make_stub_smtp(sent))

    executor = Executor(config)
    has_failures = executor.run()

    assert has_failures is False
    assert len(tldr_calls) == 4
    assert zotero_write_called == [], "Default confirm mode must never auto-write to Zotero"

    import email

    assert len(sent) == 1
    _, _, raw_mime = sent[0]
    raw_bytes = email.message_from_string(raw_mime).get_payload(decode=True)
    assert isinstance(raw_bytes, bytes)
    email_html = raw_bytes.decode("utf-8")
    assert "Daily Research Radar" in email_html
    assert "Layer 1" in email_html
    assert "thinkingmachines.ai/blog/lora" in email_html
    assert "arXiv:2612.07246" in email_html
    assert "ZKEY0001" in email_html

    snapshot_path = Path(config.executor.digest_output_path)
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    assert snapshot["brief_format"] == "radar"
    assert snapshot["sent_count"] == len(snapshot["papers"])
    assert len(snapshot["radar_items"]) == 4
    assert [it["index"] for it in snapshot["radar_items"]] == [1, 2, 3, 4]
    assert any(it["item_kind"] == "companion_pair" for it in snapshot["radar_items"])
    assert "arxiv_score_percentiles" in snapshot
    assert "tail_rescues" in snapshot
    assert "blog_posts" in snapshot
    assert "radar_markdown" in snapshot

    md_path = tmp_path / "cloud_radar.md"
    md_path.write_text(snapshot["radar_markdown"], encoding="utf-8")
    rc, report = digest_cli.run_verify_summary(summary_path=md_path, snapshot_path=snapshot_path)
    assert rc == 0, f"Unexpected grounding failures: {report['failures']}"
    assert report["passed"] is True
    assert report["companion_pairs_merged"] == 1


def test_run_legacy_mode_renders_flat_email_without_radar_fields(config, monkeypatch):
    import json
    from pathlib import Path
    import smtplib

    from tests.canned_responses import (
        make_sample_paper,
        make_stub_openai_client,
        make_stub_smtp,
        make_stub_zotero_client,
    )
    from zotero_arxiv_daily.retriever.base import registered_retrievers

    with open_dict(config):
        config.executor.source = ["arxiv"]
        config.executor.reranker = "api"
        config.executor.brief_format = "legacy"
        config.executor.send_empty = False

    monkeypatch.setattr("zotero_arxiv_daily.executor.zotero.Zotero", lambda *a, **kw: make_stub_zotero_client())
    stub_client = make_stub_openai_client()
    monkeypatch.setattr("zotero_arxiv_daily.executor.OpenAI", lambda **kw: stub_client)
    monkeypatch.setattr("zotero_arxiv_daily.reranker.api.OpenAI", lambda **kw: stub_client)
    monkeypatch.setattr(
        registered_retrievers["arxiv"],
        "retrieve_papers",
        lambda self: [make_sample_paper(title="Legacy Paper 1", url="https://arxiv.org/abs/2612.11111")],
    )

    sent = []
    monkeypatch.setattr(smtplib, "SMTP", make_stub_smtp(sent))

    executor = Executor(config)
    has_failures = executor.run()

    import email

    assert has_failures is False
    assert len(sent) == 1
    _, _, raw_mime = sent[0]
    raw_bytes = email.message_from_string(raw_mime).get_payload(decode=True)
    assert isinstance(raw_bytes, bytes)
    email_html = raw_bytes.decode("utf-8")
    assert "Relevance:" in email_html
    assert "Daily Research Radar" not in email_html

    snapshot = json.loads(Path(config.executor.digest_output_path).read_text(encoding="utf-8"))
    assert snapshot["brief_format"] == "legacy"
    assert "radar_items" not in snapshot
    assert [p["title"] for p in snapshot["papers"]] == ["Legacy Paper 1"]


def test_render_email_dispatches_radar_digest_and_preserves_paper_list():
    from tests.canned_responses import make_sample_paper
    from zotero_arxiv_daily.construct_email import render_email
    from zotero_arxiv_daily.protocol import RankedDigest
    from zotero_arxiv_daily.summary import build_radar_digest

    paper = make_sample_paper(title="Dispatch Paper", score=7.2, tldr="Short summary.")
    legacy_html = render_email([paper])
    assert "Relevance:" in legacy_html
    assert "Dispatch Paper" in legacy_html

    ranked = RankedDigest(
        core_papers=[paper],
        tail_rescues=[],
        blog_posts=[],
        all_ranked=[paper],
        arxiv_score_percentiles={"p50": 7.2},
    )
    radar_digest = build_radar_digest(ranked, date_str="2026-12-15")
    radar_html = render_email(radar_digest)
    assert "Layer 1 &mdash; Triage Table" in radar_html
    assert "Dispatch Paper" in radar_html
