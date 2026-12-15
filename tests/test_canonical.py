from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
import pytest

from zotero_arxiv_daily.canonical import (
    canonical_key,
    canonicalize_url,
    deduplicate_corpus,
    extract_arxiv_id,
    extract_linked_arxiv_ids,
    is_generic_arxiv_tag,
    is_substantive_zotero_note,
    merge_companion_items,
    normalize_doi,
    normalize_title,
)
from zotero_arxiv_daily.protocol import (
    CorpusPaper,
    Paper,
    RankedDigest,
    ZoteroNeighbor,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2612.07246", "2612.07246"),
        ("2612.07246v1", "2612.07246"),
        ("2612.07246v12", "2612.07246"),
        ("0704.0001", "0704.0001"),
        ("1412.6980v9", "1412.6980"),
        ("hep-th/9901001", "hep-th/9901001"),
        ("hep-th/9901001v2", "hep-th/9901001"),
        ("math.GT/0309136v1", "math.gt/0309136"),
        ("http://arxiv.org/abs/2612.07246", "2612.07246"),
        ("https://arxiv.org/abs/2612.07246v3", "2612.07246"),
        ("https://export.arxiv.org/abs/2612.07246v1", "2612.07246"),
        ("https://www.arxiv.org/pdf/2612.07246.pdf", "2612.07246"),
        ("https://arxiv.org/pdf/2612.07246v2.pdf", "2612.07246"),
        ("https://arxiv.org/html/2612.07246v1", "2612.07246"),
        ("https://arxiv.org/html/2612.07246v1#S3", "2612.07246"),
        ("http://export.arxiv.org/abs/hep-th/9901001v1", "hep-th/9901001"),
        ("arXiv:2612.07246", "2612.07246"),
        ("ARXIV:2612.07246v4", "2612.07246"),
        ("arXiv:hep-th/9901001v2", "hep-th/9901001"),
        ("oai:arXiv.org:2612.07246v1", "2612.07246"),
        ("oai:arXiv.org:hep-th/9901001", "hep-th/9901001"),
        ("10.48550/arXiv.2612.07246", "2612.07246"),
        ("https://doi.org/10.48550/arXiv.2612.07246v2", "2612.07246"),
        ("http://dx.doi.org/10.48550/ARXIV.0704.0001", "0704.0001"),
        ("doi:10.48550/arXiv.hep-th/9901001v1", "hep-th/9901001"),
    ],
)
def test_extract_arxiv_id_valid_variants(raw: str, expected: str):
    assert extract_arxiv_id(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        None,
        "",
        "   ",
        "https://lilianweng.github.io/posts/2025-01-01-agents/",
        "https://example.com/posts/2612.07246",
        "10.1101/2026.03.01.000001",
        "10.26434/chemrxiv.15007618/v1",
        "https://arxiv.org/list/cs.AI/recent",
        "2612.072467",
        "https://arxiv.org/abs/2612.072467",
        "See version 2612.07246 in the changelog",
    ],
)
def test_extract_arxiv_id_rejects_non_arxiv(raw: str | None):
    assert extract_arxiv_id(raw) is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("10.1145/12345.67890", "10.1145/12345.67890"),
        ("https://doi.org/10.1145/ABC.DEF", "10.1145/abc.def"),
        ("http://dx.doi.org/10.1101/2026.03.01.000001", "10.1101/2026.03.01.000001"),
        ("  DOI: 10.48550/arXiv.2612.07246  ", "10.48550/arxiv.2612.07246"),
        ("doi:https://doi.org/10.1000/XYZ", "10.1000/xyz"),
        (None, None),
        ("", None),
        ("   ", None),
        ("https://doi.org/", None),
        ("doi:", None),
    ],
)
def test_normalize_doi(raw: str | None, expected: str | None):
    assert normalize_doi(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("https://lilianweng.github.io/", "https://lilianweng.github.io"),
        ("HTTPS://WWW.Interconnects.AI/p/post-slug/", "https://interconnects.ai/p/post-slug"),
        (
            "https://huyenchip.com//2025///01/07/agents.html/",
            "https://huyenchip.com/2025/01/07/agents.html",
        ),
        (
            "https://www.anthropic.com/research/alignment?utm_source=twitter&b=2&fbclid=xyz&a=1&ref=hn&si=99#section-2",
            "https://anthropic.com/research/alignment?a=1&b=2",
        ),
        (
            "https://example.com/post?utm_campaign=x&ref_src=tw&gclid=1&mc_cid=2&mc_eid=3&s=4&source=rss&igshid=5",
            "https://example.com/post",
        ),
        ("http://arxiv.org/abs/2612.07246v2", "https://arxiv.org/abs/2612.07246"),
        (
            "http://export.arxiv.org/pdf/2612.07246v1.pdf?download=1#page=2",
            "https://arxiv.org/abs/2612.07246",
        ),
        ("https://arxiv.org/html/2612.07246v3/", "https://arxiv.org/abs/2612.07246"),
        ("http://export.arxiv.org/list/cs.AI/recent/", "https://arxiv.org/list/cs.AI/recent"),
        ("http://localhost:8080/api/items/", "http://localhost:8080/api/items"),
        ("https://example.com:443/path/", "https://example.com/path"),
        (None, ""),
        ("", ""),
        ("   ", ""),
    ],
)
def test_canonicalize_url(raw: str | None, expected: str):
    assert canonicalize_url(raw) == expected


def test_normalize_title_handles_punctuation_and_unicode():
    assert normalize_title("Attention Is All You Need!") == "attention is all you need"
    assert normalize_title("  One-Step_Video: A Survey (2026)  ") == "one step video a survey 2026"
    assert normalize_title("Transformer升级之路：18、RoPE") == "transformer升级之路 18 rope"
    assert normalize_title(None) == ""
    assert normalize_title("---") == ""


def test_canonical_key_precedence():
    assert (
        canonical_key(
            arxiv_id="2612.07246v2",
            url="https://example.com/post",
            doi="10.1145/1234",
            title="Some Title",
        )
        == "arxiv:2612.07246"
    )
    assert (
        canonical_key(
            url="http://export.arxiv.org/pdf/2612.07246v1.pdf",
            doi="10.1145/1234",
            title="Some Title",
        )
        == "arxiv:2612.07246"
    )
    assert (
        canonical_key(
            url="https://mirror.example.org/paper",
            doi="https://doi.org/10.48550/arXiv.2612.07246v1",
            title="Some Title",
        )
        == "arxiv:2612.07246"
    )
    assert (
        canonical_key(
            url="https://www.biorxiv.org/content/10.1101/2026.03.01.000001v1",
            doi="https://doi.org/10.1101/2026.03.01.000001",
            title="Some Bio Paper",
        )
        == "doi:10.1101/2026.03.01.000001"
    )
    assert (
        canonical_key(
            url="https://www.interconnects.ai/p/post/?utm_source=rss",
            title="Post Title",
        )
        == "url:https://interconnects.ai/p/post"
    )
    assert canonical_key(title="Fallback Title Only!") == "title:fallback title only"
    assert canonical_key() == ""


def test_extract_linked_arxiv_ids_unique_and_order_preserving():
    blog_content = """
    <p>We introduce <a href="https://arxiv.org/abs/2612.07246v2">our paper</a>,
    building on arXiv:2501.00123v1 and comparing against
    https://export.arxiv.org/pdf/2612.07246.pdf (duplicate of first).</p>
    See also the HTML view https://arxiv.org/html/2502.09999v1#S4,
    DOI 10.48550/arXiv.2503.04567, and classic work arXiv:hep-th/9901001v2.
    Bare version 2025.0101 in prose should not be extracted.
    """
    assert extract_linked_arxiv_ids(blog_content) == [
        "2612.07246",
        "2501.00123",
        "2502.09999",
        "2503.04567",
        "hep-th/9901001",
    ]
    assert extract_linked_arxiv_ids(None) == []
    assert extract_linked_arxiv_ids("No paper links here.") == []


@pytest.mark.parametrize(
    ("note", "expected"),
    [
        ("", False),
        ("   ", False),
        ("<p>   </p><br/>", False),
        ("<p>Comment: 15 pages, 8 figures, CVPR 2026</p>", False),
        ("comment: Accepted at NeurIPS 2025", False),
        ("Comments: Camera ready version", False),
        ("12 pages", False),
        ("<p>12 pages, 5 figures</p>", False),
        ("9+4 pages, 6 figs., 2 tables.", False),
        ("15 pp. and 3 figs.", False),
        ("<p>Key insight: INT4 KV-cache quantization cuts latency 2.3x.</p>", True),
        ("12 pages, strong ablation on speculative decoding", True),
        ("<p>See Table 2 &amp; Figure 3 for NPU memory numbers.</p>", True),
    ],
)
def test_is_substantive_zotero_note(note: str, expected: bool):
    assert is_substantive_zotero_note(note) is expected


@pytest.mark.parametrize(
    ("tag", "expected"),
    [
        ("Computer Science - Machine Learning", True),
        ("Computer Science - Computer Vision and Pattern Recognition", True),
        ("Electrical Engineering and Systems Science - Image and Video Processing", True),
        ("Statistics - Machine Learning", True),
        ("Mathematics - Optimization and Control", True),
        ("Physics - Optics", True),
        ("Quantitative Biology - Neurons and Cognition", True),
        ("quantization", False),
        ("kv-cache", False),
        ("diffusion", False),
        ("Computer Science", False),
        ("", False),
    ],
)
def test_is_generic_arxiv_tag(tag: str, expected: bool):
    assert is_generic_arxiv_tag(tag) is expected


def test_deduplicate_corpus_merges_variants_and_filters_noise():
    newer_dup = CorpusPaper(
        title="Fast Video Restoration",
        abstract="",
        added_date=datetime(2026, 3, 10, 12, 0, tzinfo=timezone.utc),
        paths=["Vision/Video"],
        key="",
        url="http://arxiv.org/abs/2612.07246v1",
        doi="",
        tags=["Computer Science - Computer Vision and Pattern Recognition", "vsr"],
        notes=[
            "<p>Comment: 12 pages, 6 figures</p>",
            "<p>Compare with our one-step baseline.</p>",
        ],
    )
    older_dup = CorpusPaper(
        title="Fast Video Restoration",
        abstract="We propose a one-step diffusion restoration model.",
        added_date=datetime(2026, 1, 5, 8, 30),
        paths=["Research/Diffusion"],
        key="KEY001",
        url="https://export.arxiv.org/pdf/2612.07246v2.pdf",
        doi="10.48550/arXiv.2612.07246",
        tags=["Electrical Engineering and Systems Science - Image and Video Processing", "diffusion"],
        notes=[
            "12 pages, 6 figures",
            "Compare with our one-step baseline.",
            "<p>Strong results on 4K inputs.</p>",
        ],
    )
    distinct_no_url_a = CorpusPaper(
        title="Offline Reading Alpha",
        abstract="Alpha abstract.",
        added_date=datetime(2026, 2, 1),
        paths=["Reading"],
        tags=["Statistics - Machine Learning", "rl"],
        notes=["<p>Comment: 8 pages</p>"],
    )
    distinct_no_url_b = CorpusPaper(
        title="Offline Reading Beta",
        abstract="Beta abstract.",
        added_date=datetime(2026, 2, 2),
        paths=["Reading"],
    )

    result = deduplicate_corpus([newer_dup, older_dup, distinct_no_url_a, distinct_no_url_b])

    assert len(result) == 3

    merged = result[0]
    assert merged.added_date == datetime(2026, 1, 5, 8, 30)
    assert merged.abstract == "We propose a one-step diffusion restoration model."
    assert merged.key == "KEY001"
    assert merged.url == "http://arxiv.org/abs/2612.07246v1"
    assert merged.doi == "10.48550/arXiv.2612.07246"
    assert merged.paths == ["Research/Diffusion", "Vision/Video"]
    assert merged.tags == ["diffusion", "vsr"]
    assert merged.notes == [
        "Compare with our one-step baseline.",
        "Strong results on 4K inputs.",
    ]

    assert [c.title for c in result[1:]] == ["Offline Reading Alpha", "Offline Reading Beta"]
    assert result[1].tags == ["rl"]
    assert result[1].notes == []

    assert deduplicate_corpus(result) == result


def test_merge_companion_items_pairs_blog_and_matching_arxiv():
    arxiv_paper = Paper(
        source="arxiv",
        title="LoRA Without Regret: Theory and Scaling",
        authors=["Alice Smith", "Bob Jones"],
        abstract="Formal analysis of LoRA rank and learning-rate scaling.",
        url="https://arxiv.org/abs/2612.07246v1",
        pdf_url="https://arxiv.org/pdf/2612.07246v1",
        full_text="Section 1: Full paper derivation and Theorem 1.",
        score=0.71,
        item_kind="paper",
        lane="core",
        zotero_neighbors=[
            ZoteroNeighbor(key="Z1", title="LoRA Paper", date_added="2025-05-01", similarity=0.78)
        ],
    )
    blog_post = Paper(
        source="blog",
        title="LoRA Without Regret",
        authors=["Thinking Machines Team"],
        abstract="Practical takeaways from our LoRA scaling experiments.",
        url="https://thinkingmachines.ai/blog/lora/",
        full_text="Blog walkthrough linking https://arxiv.org/abs/2612.07246v2 with intuition.",
        score=0.84,
        item_kind="blog",
        source_id="thinking_machines",
        source_name="Thinking Machines Lab",
        trust_tier=1,
        published="2026-12-07",
        lane="blog",
        zotero_neighbors=[
            ZoteroNeighbor(key="Z2", title="PEFT Survey", date_added="2025-08-01", similarity=0.65)
        ],
    )
    unmatched_arxiv = Paper(
        source="arxiv",
        title="Unrelated Vision Paper",
        authors=["Carol Wu"],
        abstract="Independent vision paper.",
        url="https://arxiv.org/abs/2612.99999",
        pdf_url="https://arxiv.org/pdf/2612.99999",
        score=0.60,
    )
    unmatched_blog = Paper(
        source="blog",
        title="Standalone Engineering Post",
        authors=["Dan Lee"],
        abstract="No matching paper today.",
        url="https://eugeneyan.com/writing/evals/",
        item_kind="blog",
        source_id="eugene_yan",
        source_name="Eugene Yan",
        trust_tier=2,
        lane="blog",
        score=0.55,
    )

    merged_list = merge_companion_items([arxiv_paper, unmatched_arxiv, blog_post, unmatched_blog])

    assert len(merged_list) == 3
    pair = merged_list[0]
    assert pair.item_kind == "companion_pair"
    assert pair.url == "https://thinkingmachines.ai/blog/lora/"
    assert pair.title == "LoRA Without Regret"
    assert pair.companion_url == "https://arxiv.org/abs/2612.07246"
    assert pair.companion_title == "LoRA Without Regret: Theory and Scaling"
    assert pair.pdf_url == "https://arxiv.org/pdf/2612.07246v1"
    assert pair.canonical_id == "arxiv:2612.07246"
    assert pair.score == pytest.approx(0.84)
    assert pair.lane == "core"
    assert pair.source_id == "thinking_machines"
    assert pair.source_name == "Thinking Machines Lab"
    assert pair.trust_tier == 1
    assert pair.full_text is not None
    assert "Blog walkthrough" in pair.full_text
    assert "Theorem 1" in pair.full_text
    assert [n.key for n in pair.zotero_neighbors] == ["Z1", "Z2"]
    assert "2612.07246" in pair.linked_arxiv_ids

    assert merged_list[1] is unmatched_arxiv
    assert merged_list[2] is unmatched_blog

    assert merge_companion_items(merged_list) == merged_list


def test_merge_companion_items_fallback_url_and_no_double_consume():
    arxiv_paper = Paper(
        source="arxiv",
        title="Paper One",
        authors=["A"],
        abstract="Abs 1",
        url="https://arxiv.org/abs/2612.01111",
        pdf_url="https://arxiv.org/pdf/2612.01111",
        score=0.80,
        lane="tail_rescue",
    )
    blog_without_url = Paper(
        source="blog",
        title="Blog One",
        authors=["B"],
        abstract="Refers to 2612.01111",
        url="",
        item_kind="blog",
        linked_arxiv_ids=["2612.01111v3"],
        lane="blog",
        score=0.50,
    )
    second_blog_citing_same = Paper(
        source="blog",
        title="Roundup Post",
        authors=["C"],
        abstract="Also mentions arXiv:2612.01111",
        url="https://example.com/roundup",
        item_kind="blog",
        lane="blog",
        score=0.45,
    )

    out = merge_companion_items([blog_without_url, arxiv_paper, second_blog_citing_same])
    assert len(out) == 2
    assert out[0].item_kind == "companion_pair"
    assert out[0].url == "https://arxiv.org/abs/2612.01111"
    assert out[0].lane == "tail_rescue"
    assert out[0].score == pytest.approx(0.80)
    assert out[1] is second_blog_citing_same


def test_corpus_paper_embedding_text_cleans_and_caps_notes():
    long_note = "A" * 2000
    cp = CorpusPaper(
        title="KV Cache Quantization",
        abstract="We compress KV caches to INT4.",
        added_date=datetime(2026, 4, 1),
        paths=["Inference"],
        key="K9",
        item_type="conferencePaper",
        url="https://arxiv.org/abs/2612.00001",
        doi="10.48550/arXiv.2612.00001",
        tags=[
            "Computer Science - Machine Learning",
            "quantization",
            "kv-cache",
            "quantization",
        ],
        notes=[
            "<p>Comment: 14 pages, 5 figures</p>",
            "14 pages, 5 figures",
            f"<p>{long_note}</p>",
        ],
    )
    text = cp.embedding_text()
    assert text.startswith("KV Cache Quantization\n\nWe compress KV caches to INT4.")
    assert "Comment:" not in text
    assert "Computer Science - Machine Learning" not in text
    assert "Tags: quantization, kv-cache" in text
    notes_line = [line for line in text.splitlines() if line.startswith("Notes: ")][0]
    assert len(notes_line.removeprefix("Notes: ")) == 1500

    minimal = CorpusPaper(
        title="Only Title",
        abstract="",
        added_date=datetime(2026, 1, 1),
        paths=[],
    )
    assert minimal.embedding_text() == "Only Title"


def test_protocol_dataclasses_and_blog_prompts():
    neighbor = ZoteroNeighbor(key="Z1", title="Anchor", date_added="2026-01-01", similarity=0.88)
    blog = Paper(
        source="blog",
        title="Inside FlashAttention-4",
        authors=["Author"],
        abstract="How warp specialization speeds up attention.",
        url="https://example.com/fa4",
        full_text="Detailed kernel notes.",
        item_kind="blog",
        source_id="vllm_blog",
        source_name="vLLM Blog",
        trust_tier=2,
        lane="blog",
        zotero_neighbors=[neighbor],
    )
    digest = RankedDigest(
        core_papers=[],
        tail_rescues=[],
        blog_posts=[blog],
        all_ranked=[blog],
        arxiv_score_percentiles={"p65": 0.52, "p85": 0.64},
    )
    assert digest.blog_posts == [blog]
    assert digest.arxiv_score_percentiles["p65"] == pytest.approx(0.52)

    captured_messages = []

    def fake_create(**kwargs):
        captured_messages.append(kwargs["messages"])
        text = str(kwargs["messages"])
        if "extracts affiliations" in text:
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="[]"))]
            )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Concise blog summary."))]
        )

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
    )
    params = {"api_mode": "chat_completion", "language": "English", "generation_kwargs": {"model": "gpt-4o-mini"}}

    tldr = blog.generate_tldr(client, params)
    affs = blog.generate_affiliations(client, params)

    assert tldr == "Concise blog summary."
    assert affs == []
    assert blog.has_failures is False
    assert "an article" in captured_messages[0][1]["content"]
    assert "an article" in captured_messages[1][1]["content"]


def test_base_yaml_composes_with_19_blog_sources_and_new_blocks():
    config_dir = str(Path(__file__).resolve().parent.parent / "config")
    GlobalHydra.instance().clear()
    try:
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            cfg = compose(config_name="base")
    finally:
        GlobalHydra.instance().clear()

    assert list(cfg.zotero.ignore_path) == ["Inbox", "Inbox/**"]
    assert cfg.zotero.write_back.enabled is False
    assert cfg.zotero.write_back.mode == "confirm"
    assert cfg.zotero.write_back.intake_collection == "Inbox/Daily-Digest"
    assert cfg.zotero.write_back.attach_summary_note is True

    sources = list(cfg.source.blog.sources)
    assert len(sources) == 19
    assert len({s.id for s in sources}) == 19
    tier_counts = {t: sum(1 for s in sources if s.tier == t) for t in (1, 2, 3)}
    assert tier_counts == {1: 5, 2: 8, 3: 6}

    by_id = {s.id: s for s in sources}
    assert by_id["jianlin_su"].pace_seconds == pytest.approx(3.5)
    assert by_id["thinking_machines"].format == "sitemap"
    assert by_id["thinking_machines"].date_index_url == "https://thinkingmachines.ai/blog/"
    assert list(by_id["thinking_machines"].exclude_patterns) == ["/blog$", "/blog/$"]
    assert list(by_id["lmsys_blog"].exclude_patterns) == ["/blog$", "/blog/$"]
    assert list(by_id["anthropic_research"].exclude_patterns) == ["/research$", "/engineering$"]

    assert cfg.reranker.multi_lane.core_mode == "baseline"
    assert len(cfg.reranker.multi_lane.secondary_tracks) == 3
    assert cfg.reranker.multi_lane.blog_tier_cutoffs.tier1_always_surface is True
    assert cfg.reranker.multi_lane.blog_tier_cutoffs.tier2_arxiv_percentile == 65
    assert cfg.reranker.multi_lane.blog_tier_cutoffs.tier3_arxiv_percentile == 85

    assert list(cfg.executor.source) == ["arxiv", "blog"]
    assert cfg.executor.brief_format == "radar"
    assert cfg.executor.radar_max_deep_cards == 4
    assert cfg.executor.radar_max_quick_radar == 4
    assert cfg.executor.quiet_day_max_items == 2


def test_canonicalize_url_keeps_export_on_non_arxiv_hosts_and_companion_merge_omits_blog_source_author():
    assert canonicalize_url("https://export.example.com/post/1") == "https://export.example.com/post/1"
    assert canonicalize_url("http://export.arxiv.org/abs/2612.00001v2") == "https://arxiv.org/abs/2612.00001"

    arxiv_p = Paper(
        source="arxiv",
        title="Formal Paper Title",
        authors=["Alice Smith", "Bob Jones"],
        abstract="Paper abstract.",
        url="https://arxiv.org/abs/2512.12345",
        pdf_url="https://arxiv.org/pdf/2512.12345",
    )
    blog_p = Paper(
        source="blog",
        item_kind="blog",
        source_id="thinking_machines",
        source_name="Thinking Machines Lab",
        title="Blog Notes",
        authors=["Thinking Machines Lab"],
        abstract="See https://arxiv.org/abs/2512.12345",
        url="https://thinkingmachines.ai/blog/notes/",
        linked_arxiv_ids=["2512.12345"],
    )
    merged = merge_companion_items([arxiv_p, blog_p])
    assert len(merged) == 1
    assert merged[0].item_kind == "companion_pair"
    assert merged[0].authors == ["Alice Smith", "Bob Jones"]
    assert merged[0].companion_title == "Formal Paper Title"

