from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import math
import re
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
from omegaconf import open_dict
import pytest

from tests.canned_responses import make_sample_corpus, make_sample_paper
from zotero_arxiv_daily.protocol import CorpusPaper, Paper, ZoteroNeighbor
from zotero_arxiv_daily.reranker.base import BaseReranker, chunk_text


class KeywordCosineReranker(BaseReranker):
    def __init__(self, config: Any = None):
        self.config = config
        self.calls: list[tuple[list[str], list[str]]] = []

    @staticmethod
    def _tokens(text: str) -> Counter[str]:
        return Counter(re.findall(r"[a-z0-9_]+", (text or "").lower()))

    @classmethod
    def _cosine(cls, a: Counter[str], b: Counter[str]) -> float:
        if not a or not b:
            return 0.0
        dot = sum(v * b[k] for k, v in a.items() if k in b)
        if dot == 0:
            return 0.0
        norm_a = math.sqrt(sum(v * v for v in a.values()))
        norm_b = math.sqrt(sum(v * v for v in b.values()))
        return dot / (norm_a * norm_b)

    def get_similarity_score(self, s1: list[str], s2: list[str]) -> np.ndarray:
        self.calls.append((list(s1), list(s2)))
        vecs_1 = [self._tokens(t) for t in s1]
        vecs_2 = [self._tokens(t) for t in s2]
        mat = np.zeros((len(s1), len(s2)), dtype=np.float64)
        for i, v1 in enumerate(vecs_1):
            for j, v2 in enumerate(vecs_2):
                mat[i, j] = self._cosine(v1, v2)
        return mat


class MatrixReranker(BaseReranker):
    def __init__(self, fn: Callable[[list[str], list[str]], np.ndarray], config: Any = None):
        self.config = config
        self._fn = fn
        self.calls: list[tuple[int, int]] = []

    def get_similarity_score(self, s1: list[str], s2: list[str]) -> np.ndarray:
        self.calls.append((len(s1), len(s2)))
        return self._fn(s1, s2)


def _make_ml_config(multi_lane_dict: dict) -> SimpleNamespace:
    return SimpleNamespace(reranker=SimpleNamespace(multi_lane=multi_lane_dict))


def _make_blog(
    *,
    title: str = "Blog Post",
    abstract: str = "Blog summary.",
    full_text: str | None = None,
    url: str = "https://example.org/blog/post-1",
    trust_tier: int | None = 2,
    linked_arxiv_ids: list[str] | None = None,
    source_id: str = "example_blog",
) -> Paper:
    return Paper(
        source="blog",
        item_kind="blog",
        source_id=source_id,
        source_name="Example Blog",
        title=title,
        authors=["Blog Author"],
        abstract=abstract,
        full_text=full_text,
        url=url,
        trust_tier=trust_tier,
        linked_arxiv_ids=list(linked_arxiv_ids or []),
    )


def test_chunk_text_empty_short_overlapping_and_evenly_sampled():
    assert chunk_text("") == []
    assert chunk_text("   \n\t  ") == []

    assert chunk_text("  short blog intro  ", chunk_words=10, stride_words=6) == [
        "short blog intro"
    ]

    words_15 = [f"w{i}" for i in range(15)]
    chunks = chunk_text(" ".join(words_15), chunk_words=6, stride_words=4)
    assert chunks == [
        "w0 w1 w2 w3 w4 w5",
        "w4 w5 w6 w7 w8 w9",
        "w8 w9 w10 w11 w12 w13",
        "w12 w13 w14",
    ]

    long_words = [f"tok{i}" for i in range(12000)]
    capped = chunk_text(" ".join(long_words), chunk_words=350, stride_words=220, max_chunks=40)
    assert len(capped) == 40
    assert capped[0].startswith("tok0 ")
    assert capped[-1].endswith("tok11999")
    assert len(chunk_text(" ".join(long_words), chunk_words=350, stride_words=220, max_chunks=1)) == 1

    with pytest.raises(ValueError):
        chunk_text("hello", chunk_words=0)
    with pytest.raises(ValueError):
        chunk_text("hello", stride_words=0)
    with pytest.raises(ValueError):
        chunk_text("hello", max_chunks=0)


def test_corpus_deduplication_runs_before_recency_weighting_with_mixed_timezones():
    unique_corpus = [
        CorpusPaper(
            key="KEY_NEW",
            title="Alpha Diffusion",
            abstract="alpha_tok diffusion_tok",
            url="https://arxiv.org/abs/2603.00001",
            added_date=datetime(2026, 3, 10, 12, 0, tzinfo=timezone.utc),
            paths=["core"],
        ),
        CorpusPaper(
            key="KEY_OLD",
            title="Beta Retrieval",
            abstract="beta_tok retrieval_tok",
            url="https://arxiv.org/abs/2501.00002v1",
            added_date=datetime(2025, 1, 5, 8, 0),
            paths=["core"],
        ),
    ]

    duplicated_corpus = [
        *unique_corpus,
        CorpusPaper(
            key="KEY_OLD_DUP1",
            title="Beta Retrieval",
            abstract="beta_tok retrieval_tok",
            url="https://arxiv.org/pdf/2501.00002v2.pdf",
            added_date=datetime(2026, 3, 12, tzinfo=timezone.utc),
            paths=["dup"],
        ),
        CorpusPaper(
            key="KEY_OLD_DUP2",
            title="Beta Retrieval",
            abstract="beta_tok",
            doi="10.48550/arXiv.2501.00002",
            added_date=datetime(2026, 3, 14, tzinfo=timezone.utc),
            paths=["dup2"],
        ),
        CorpusPaper(
            key="KEY_OLD_DUP3",
            title="Beta Retrieval",
            abstract="beta_tok retrieval_tok",
            url="https://export.arxiv.org/abs/2501.00002",
            added_date=datetime(2026, 3, 15),
            paths=["dup3"],
        ),
    ]

    candidates = [
        make_sample_paper(title="Alpha Candidate", abstract="alpha_tok diffusion_tok"),
        make_sample_paper(title="Beta Candidate", abstract="beta_tok retrieval_tok"),
    ]

    reranker_clean = KeywordCosineReranker()
    reranker_dups = KeywordCosineReranker()

    digest_clean = reranker_clean.rerank_multi_lane(candidates, unique_corpus)
    digest_dups = reranker_dups.rerank_multi_lane(candidates, duplicated_corpus)

    assert len(reranker_dups.calls[0][1]) == 2
    scores_clean = {p.title: float(p.score) for p in digest_clean.core_papers if p.score is not None}
    scores_dups = {p.title: float(p.score) for p in digest_dups.core_papers if p.score is not None}
    assert scores_dups["Alpha Candidate"] == pytest.approx(scores_clean["Alpha Candidate"])
    assert scores_dups["Beta Candidate"] == pytest.approx(scores_clean["Beta Candidate"])
    assert scores_dups["Alpha Candidate"] > scores_dups["Beta Candidate"]


def test_e2_clean_embeds_substantive_notes_and_user_tags_ignoring_boilerplate():
    corpus = [
        CorpusPaper(
            key="Z1",
            title="Speculative Serving",
            abstract="base_serving_token",
            added_date=datetime(2026, 3, 1, tzinfo=timezone.utc),
            paths=["systems"],
            notes=[
                "<p>Comment: 18 pages, 9 figures, accepted at NeurIPS</p>",
                "12 pages, 4 tables",
                "<p>Key insight: quantized_kv_cache_kernel reduces decode stall</p>",
            ],
            tags=[
                "Computer Science - Machine Learning",
                "Statistics - Machine Learning",
                "decode_latency_tag",
            ],
        )
    ]

    note_tag_match = make_sample_paper(
        title="Kernel Paper",
        abstract="quantized_kv_cache_kernel decode_latency_tag",
        url="https://arxiv.org/abs/2604.00001",
    )
    boilerplate_only = make_sample_paper(
        title="Boilerplate Paper",
        abstract="comment accepted neurips computer science machine learning statistics",
        url="https://arxiv.org/abs/2604.00002",
    )

    reranker = KeywordCosineReranker()
    digest = reranker.rerank_multi_lane([boilerplate_only, note_tag_match], corpus)

    assert digest.core_papers[0].title == "Kernel Paper"
    assert digest.core_papers[0].score is not None
    assert digest.core_papers[0].score > 0.0
    assert digest.core_papers[1].title == "Boilerplate Paper"
    assert digest.core_papers[1].score == 0.0


def test_hybrid_core_mode_rescues_older_cluster_with_gentle_recency():
    corpus = [
        CorpusPaper(
            key=f"Z{i}",
            title=f"Corpus {i}",
            abstract=f"Abstract {i}",
            added_date=datetime(2026, 1, 1 + i, tzinfo=timezone.utc),
            paths=["ml"],
        )
        for i in range(10)
    ]
    sim = np.zeros((2, 10), dtype=np.float64)
    sim[0, 8:10] = 0.9
    sim[1, 0:2] = 0.9

    papers = [
        make_sample_paper(title="Old Cluster Match", url="https://arxiv.org/abs/2604.10001"),
        make_sample_paper(title="New Cluster Match", url="https://arxiv.org/abs/2604.10002"),
    ]

    base_reranker = MatrixReranker(
        lambda s1, s2: sim,
        config=_make_ml_config({"core_mode": "baseline"}),
    )
    hybrid_reranker = MatrixReranker(
        lambda s1, s2: sim,
        config=_make_ml_config({"core_mode": "hybrid", "hybrid_alpha": 0.3, "hybrid_k": 2}),
    )

    base_digest = base_reranker.rerank_multi_lane(papers, corpus)
    hybrid_digest = hybrid_reranker.rerank_multi_lane(papers, corpus)

    base_scores = {p.title: float(p.score) for p in base_digest.core_papers if p.score is not None}
    hybrid_scores = {p.title: float(p.score) for p in hybrid_digest.core_papers if p.score is not None}

    assert hybrid_scores["Old Cluster Match"] > base_scores["Old Cluster Match"] + 1.5
    assert hybrid_scores["New Cluster Match"] > hybrid_scores["Old Cluster Match"]

    ranks = np.arange(10, dtype=np.float64)
    raw_w = 1.0 / (1.0 + np.log10(ranks + 1.0))
    w = raw_w / raw_w.sum()
    rec_norm = (raw_w - raw_w.min()) / (raw_w.max() - raw_w.min())
    expected_base = float((sim[0] * w).sum() * 10.0)
    expected_topk = float(np.mean(sim[0, 8:10] * (0.85 + 0.15 * rec_norm[8:10])) * 10.0)
    expected_hybrid = 0.7 * expected_base + 0.3 * expected_topk
    assert base_scores["Old Cluster Match"] == pytest.approx(expected_base)
    assert hybrid_scores["Old Cluster Match"] == pytest.approx(expected_hybrid)


def test_top2_zotero_neighbors_exact_metadata_and_single_corpus_item():
    corpus = [
        CorpusPaper(
            key="K_OLD",
            title="Old High Match",
            abstract="old",
            added_date=datetime(2025, 4, 15, tzinfo=timezone.utc),
            paths=["a"],
        ),
        CorpusPaper(
            key="K_MID",
            title="Mid Runner Up",
            abstract="mid",
            added_date=datetime(2025, 11, 3, tzinfo=timezone.utc),
            paths=["b"],
        ),
        CorpusPaper(
            key="K_NEW",
            title="New Low Match",
            abstract="new",
            added_date=datetime(2026, 3, 22, tzinfo=timezone.utc),
            paths=["c"],
        ),
    ]
    sim = np.array([[0.10001, 0.76541, 0.91236]], dtype=np.float64)
    paper = make_sample_paper(title="Candidate", url="https://arxiv.org/abs/2604.20001")

    reranker = MatrixReranker(lambda s1, s2: sim)
    digest = reranker.rerank_multi_lane([paper], corpus)

    assert digest.core_papers[0].zotero_neighbors == [
        ZoteroNeighbor(
            key="K_OLD",
            title="Old High Match",
            date_added="2025-04-15",
            similarity=0.9124,
        ),
        ZoteroNeighbor(
            key="K_MID",
            title="Mid Runner Up",
            date_added="2025-11-03",
            similarity=0.7654,
        ),
    ]

    single_reranker = MatrixReranker(lambda s1, s2: np.array([[0.65432]]))
    single_digest = single_reranker.rerank_multi_lane([paper], [corpus[0]])
    assert len(single_digest.core_papers[0].zotero_neighbors) == 1
    assert single_digest.core_papers[0].zotero_neighbors[0].key == "K_OLD"


def test_quota_isolation_tail_rescues_never_displace_core_and_enforce_cap_and_threshold():
    corpus = [
        CorpusPaper(
            key="Z_CORE",
            title="Core Interest",
            abstract="core_interest",
            added_date=datetime(2026, 3, 1, tzinfo=timezone.utc),
            paths=["core"],
        )
    ]
    papers = [
        make_sample_paper(
            title=f"Paper {i}",
            abstract=f"body_{i}",
            url=f"https://arxiv.org/abs/2604.3000{i}",
        )
        for i in range(10)
    ]
    core_sims = np.array([[0.95], [0.90], [0.85], [0.80], [0.75], [0.30], [0.25], [0.20], [0.15], [0.10]])
    sec_sims = np.array([
        [0.419, 0.200],
        [0.550, 0.880],
        [0.920, 0.300],
        [0.420, 0.100],
        [0.700, 0.600],
    ])

    def _sim_fn(s1: list[str], s2: list[str]) -> np.ndarray:
        if len(s2) == 1:
            return core_sims
        return sec_sims

    ml_cfg = _make_ml_config(
        {
            "secondary_slots": 2,
            "secondary_min_similarity": 0.42,
            "secondary_tracks": [
                {"name": "AI Agents & Memory", "query": "agents memory"},
                {"name": "LLM Inference & Quantization", "query": "inference quantization"},
            ],
        }
    )

    no_sec_reranker = MatrixReranker(_sim_fn, config=_make_ml_config({"secondary_tracks": []}))
    with_sec_reranker = MatrixReranker(_sim_fn, config=ml_cfg)

    digest_no_sec = no_sec_reranker.rerank_multi_lane(papers, corpus, top_k_core=5)
    digest_with_sec = with_sec_reranker.rerank_multi_lane(papers, corpus, top_k_core=5)

    assert [p.title for p in digest_with_sec.core_papers[:5]] == [
        "Paper 0",
        "Paper 1",
        "Paper 2",
        "Paper 3",
        "Paper 4",
    ]
    assert [p.title for p in digest_with_sec.core_papers] == [
        p.title for p in digest_no_sec.core_papers
    ]

    assert [p.title for p in digest_with_sec.tail_rescues] == ["Paper 7", "Paper 6"]
    assert digest_with_sec.tail_rescues[0].lane == "tail_rescue"
    assert digest_with_sec.tail_rescues[0].theme == "AI Agents & Memory"
    assert digest_with_sec.tail_rescues[0].score == pytest.approx(9.2)
    assert digest_with_sec.tail_rescues[0].zotero_neighbors[0].key == "Z_CORE"
    assert digest_with_sec.tail_rescues[1].lane == "tail_rescue"
    assert digest_with_sec.tail_rescues[1].theme == "LLM Inference & Quantization"
    assert digest_with_sec.tail_rescues[1].score == pytest.approx(8.8)

    assert [p.title for p in digest_with_sec.all_ranked] == [f"Paper {i}" for i in range(10)]
    all_by_title = {p.title: p for p in digest_with_sec.all_ranked}
    assert all_by_title["Paper 7"].score == pytest.approx(2.0)
    assert all_by_title["Paper 6"].score == pytest.approx(2.5)

    wide_cfg = _make_ml_config(
        {
            "secondary_slots": 5,
            "secondary_min_similarity": 0.42,
            "secondary_tracks": [
                {"name": "AI Agents & Memory", "query": "agents memory"},
                {"name": "LLM Inference & Quantization", "query": "inference quantization"},
            ],
        }
    )
    wide_digest = MatrixReranker(_sim_fn, config=wide_cfg).rerank_multi_lane(
        papers, corpus, top_k_core=5
    )
    assert [p.title for p in wide_digest.tail_rescues] == [
        "Paper 7",
        "Paper 6",
        "Paper 9",
        "Paper 8",
    ]


def test_b1_chunk_top2_surfaces_deep_blog_section_and_batches_chunks():
    corpus = [
        CorpusPaper(
            key="Z_KV",
            title="KV Cache Quantization",
            abstract="kv_cache_quant fp8_attention speculative_kernel",
            added_date=datetime(2026, 3, 15, tzinfo=timezone.utc),
            paths=["inference"],
        ),
        CorpusPaper(
            key="Z_OTHER",
            title="Unrelated Biology",
            abstract="protein_folding genomics_assay",
            added_date=datetime(2026, 3, 10, tzinfo=timezone.utc),
            paths=["bio"],
        ),
    ]

    filler = " ".join(["general_intro_prose"] * 60)
    deep_tech = " ".join(["kv_cache_quant fp8_attention speculative_kernel"] * 20)
    long_blog_text = f"{filler} {filler} {filler} {deep_tech} {deep_tech}"

    deep_blog = _make_blog(
        title="Engineering Update",
        abstract="General overview.",
        full_text=long_blog_text,
        url="https://example.org/blog/deep-section",
        trust_tier=1,
    )
    short_blog = _make_blog(
        title="Short Note",
        abstract="kv_cache_quant fp8_attention",
        full_text="kv_cache_quant fp8_attention",
        url="https://example.org/blog/short-note",
        trust_tier=1,
    )

    cfg = _make_ml_config({"blog_chunk_words": 60, "blog_chunk_stride": 50})
    reranker = KeywordCosineReranker(config=cfg)
    digest = reranker.rerank_multi_lane([deep_blog, short_blog], corpus)

    assert len(reranker.calls) == 1
    sent_chunks, _ = reranker.calls[0]
    assert len(sent_chunks) >= 6

    by_url = {b.url: b for b in digest.blog_posts}
    deep_scored = by_url["https://example.org/blog/deep-section"]
    short_scored = by_url["https://example.org/blog/short-note"]

    lead_only_blog = _make_blog(
        title="Engineering Update",
        abstract="General overview.",
        full_text=filler,
        url="https://example.org/blog/lead-only",
        trust_tier=1,
    )
    lead_digest = KeywordCosineReranker(config=cfg).rerank_multi_lane([lead_only_blog], corpus)
    diluted_cfg = _make_ml_config({"blog_chunk_words": 5000, "blog_chunk_stride": 5000})
    diluted_digest = KeywordCosineReranker(config=diluted_cfg).rerank_multi_lane([deep_blog], corpus)

    assert lead_digest.blog_posts[0].score == 0.0
    assert deep_scored.score is not None
    assert diluted_digest.blog_posts[0].score is not None
    assert deep_scored.score > diluted_digest.blog_posts[0].score * 1.5
    assert deep_scored.score > 3.5
    assert deep_scored.lane == "blog"
    assert deep_scored.zotero_neighbors[0].key == "Z_KV"
    assert deep_scored.zotero_neighbors[0].similarity > 0.5

    ranks_2 = np.arange(2, dtype=np.float64)
    w_2 = 1.0 / (1.0 + np.log10(ranks_2 + 1.0))
    w_2 = w_2 / w_2.sum()
    expected_short = (2.0 / math.sqrt(4.0 * 6.0)) * float(w_2[0]) * 10.0
    assert short_scored.score == pytest.approx(expected_short)
    assert short_scored.zotero_neighbors[0].key == "Z_KV"

    exact_blog = _make_blog(
        title="Five Chunk Blog",
        full_text=" ".join(f"c{i}" for i in range(50)),
        url="https://example.org/blog/exact-five",
        trust_tier=1,
    )
    chunk_matrix = np.array(
        [
            [0.05, 0.05],
            [0.10, 0.10],
            [0.15, 0.15],
            [0.60, 0.20],
            [0.90, 0.30],
        ],
        dtype=np.float64,
    )
    exact_cfg = _make_ml_config({"blog_chunk_words": 10, "blog_chunk_stride": 10})
    exact_digest = MatrixReranker(lambda s1, s2: chunk_matrix, config=exact_cfg).rerank_multi_lane(
        [exact_blog], corpus
    )
    ranks = np.arange(2, dtype=np.float64)
    w = (1.0 / (1.0 + np.log10(ranks + 1.0)))
    w = w / w.sum()
    c_scores = (chunk_matrix * w).sum(axis=1) * 10.0
    expected_top2 = float(np.mean(sorted(c_scores, reverse=True)[:2]))
    assert exact_digest.blog_posts[0].score == pytest.approx(expected_top2)
    assert exact_digest.blog_posts[0].zotero_neighbors[0].key == "Z_KV"
    assert exact_digest.blog_posts[0].zotero_neighbors[0].similarity == 0.9
    assert exact_digest.blog_posts[0].zotero_neighbors[1].key == "Z_OTHER"
    assert exact_digest.blog_posts[0].zotero_neighbors[1].similarity == 0.3


def test_trust_tier_routing_with_arxiv_percentiles_and_quiet_day_fallbacks():
    corpus = [
        CorpusPaper(
            key="Z1",
            title="Anchor",
            abstract="anchor",
            added_date=datetime(2026, 3, 1, tzinfo=timezone.utc),
            paths=["core"],
        )
    ]
    papers = [
        make_sample_paper(title=f"ArXiv {i}", url=f"https://arxiv.org/abs/2604.4000{i}")
        for i in range(1, 11)
    ]
    paper_sims = np.array([[i / 10.0] for i in range(1, 11)], dtype=np.float64)

    blogs = [
        _make_blog(title="Tier1 Low", url="https://b.org/t1-low", trust_tier=1),
        _make_blog(title="Tier2 Pass", url="https://b.org/t2-pass", trust_tier=2),
        _make_blog(title="Tier2 Fail", url="https://b.org/t2-fail", trust_tier=2),
        _make_blog(title="Tier3 Pass", url="https://b.org/t3-pass", trust_tier=3),
        _make_blog(title="Tier3 Fail", url="https://b.org/t3-fail", trust_tier=3),
        _make_blog(title="Untiered Fail", url="https://b.org/none-fail", trust_tier=None),
    ]
    blog_sims = np.array([[0.10], [0.69], [0.68], [0.87], [0.85], [0.80]], dtype=np.float64)

    def _sim_fn(s1: list[str], s2: list[str]) -> np.ndarray:
        if len(s1) == len(papers):
            return paper_sims
        return blog_sims

    digest = MatrixReranker(_sim_fn).rerank_multi_lane([*papers, *blogs], corpus)

    assert set(digest.arxiv_score_percentiles.keys()) == {
        "p25",
        "p45",
        "p50",
        "p65",
        "p70",
        "p75",
        "p85",
        "p90",
    }
    assert digest.arxiv_score_percentiles["p65"] == pytest.approx(6.85)
    assert digest.arxiv_score_percentiles["p85"] == pytest.approx(8.65)

    assert [b.title for b in digest.blog_posts] == ["Tier3 Pass", "Tier2 Pass", "Tier1 Low"]
    assert all(b.lane == "blog" for b in digest.blog_posts)

    strict_cfg = _make_ml_config({"blog_tier_cutoffs": {"tier1_always_surface": False}})
    strict_digest = MatrixReranker(_sim_fn, config=strict_cfg).rerank_multi_lane(
        [*papers, *blogs], corpus
    )
    assert [b.title for b in strict_digest.blog_posts] == ["Tier3 Pass", "Tier2 Pass"]

    quiet_blogs = [
        _make_blog(title="Quiet T1", url="https://b.org/q-t1", trust_tier=1),
        _make_blog(title="Quiet T2 Pass", url="https://b.org/q-t2-pass", trust_tier=2),
        _make_blog(title="Quiet T2 Fail", url="https://b.org/q-t2-fail", trust_tier=2),
        _make_blog(title="Quiet T3 Pass", url="https://b.org/q-t3-pass", trust_tier=3),
        _make_blog(title="Quiet T3 Fail", url="https://b.org/q-t3-fail", trust_tier=3),
    ]
    quiet_sims = np.array([[0.05], [0.32], [0.319], [0.38], [0.379]], dtype=np.float64)
    quiet_digest = MatrixReranker(lambda s1, s2: quiet_sims).rerank_multi_lane(quiet_blogs, corpus)
    assert quiet_digest.arxiv_score_percentiles == {}
    assert [b.title for b in quiet_digest.blog_posts] == [
        "Quiet T3 Pass",
        "Quiet T2 Pass",
        "Quiet T1",
    ]


def test_companion_blog_and_arxiv_merge_into_single_item_with_zero_duplication():
    corpus = [
        CorpusPaper(
            key="Z1",
            title="Reasoning Models",
            abstract="reasoning_models",
            added_date=datetime(2026, 3, 1, tzinfo=timezone.utc),
            paths=["rl"],
        )
    ]
    core_paper = make_sample_paper(
        title="Core Companion Paper",
        abstract="core paper text",
        url="https://arxiv.org/abs/2604.12345",
        pdf_url="https://arxiv.org/pdf/2604.12345",
    )
    other_core = make_sample_paper(
        title="Standalone Core Paper",
        abstract="standalone text",
        url="https://arxiv.org/abs/2604.12346",
    )
    tail_paper = make_sample_paper(
        title="Tail Companion Paper",
        abstract="tail paper text",
        url="https://arxiv.org/abs/2604.99999",
    )

    core_blog = _make_blog(
        title="Core Companion Blog",
        abstract="Deep dive on https://arxiv.org/abs/2604.12345v2",
        full_text="Walkthrough of https://arxiv.org/abs/2604.12345v2",
        url="https://thinkingmachines.ai/blog/core-companion",
        trust_tier=1,
    )
    tail_blog = _make_blog(
        title="Tail Companion Blog",
        abstract="Companion post for tail rescue",
        full_text="Details on the agent harness.",
        url="https://thinkingmachines.ai/blog/tail-companion",
        trust_tier=1,
        linked_arxiv_ids=["2604.99999"],
    )
    standalone_blog = _make_blog(
        title="Standalone Blog",
        abstract="Independent engineering post",
        full_text="Independent engineering post",
        url="https://thinkingmachines.ai/blog/standalone",
        trust_tier=1,
    )

    def _sim_fn(s1: list[str], s2: list[str]) -> np.ndarray:
        if s2 == ["anchor_track_query"]:
            return np.array([[0.85]], dtype=np.float64)
        if s1[0].startswith("Core Companion Paper"):
            return np.array([[0.70], [0.80], [0.20]], dtype=np.float64)
        return np.array([[0.90], [0.50], [0.40]], dtype=np.float64)

    cfg = _make_ml_config(
        {
            "secondary_slots": 2,
            "secondary_min_similarity": 0.42,
            "secondary_tracks": [{"name": "AI Agents & Memory", "query": "anchor_track_query"}],
        }
    )
    digest = MatrixReranker(_sim_fn, config=cfg).rerank_multi_lane(
        [core_paper, other_core, tail_paper, core_blog, tail_blog, standalone_blog],
        corpus,
        top_k_core=2,
    )

    assert [p.title for p in digest.core_papers] == [
        "Core Companion Blog",
        "Standalone Core Paper",
    ]
    merged_core = digest.core_papers[0]
    assert merged_core.item_kind == "companion_pair"
    assert merged_core.lane == "core"
    assert merged_core.canonical_id == "arxiv:2604.12345"
    assert merged_core.companion_url == "https://arxiv.org/abs/2604.12345"
    assert merged_core.score == pytest.approx(9.0)

    assert len(digest.tail_rescues) == 1
    merged_tail = digest.tail_rescues[0]
    assert merged_tail.item_kind == "companion_pair"
    assert merged_tail.lane == "tail_rescue"
    assert merged_tail.theme == "AI Agents & Memory"
    assert merged_tail.canonical_id == "arxiv:2604.99999"

    assert [b.title for b in digest.blog_posts] == ["Standalone Blog"]

    selected_urls = [
        item.url for item in (*digest.core_papers, *digest.tail_rescues, *digest.blog_posts)
    ]
    assert len(selected_urls) == len(set(selected_urls)) == 4
    all_urls = [item.url for item in digest.all_ranked]
    assert len(all_urls) == len(set(all_urls)) == 4


def test_edge_cases_empty_inputs_hydra_config_and_legacy_rerank(config):
    corpus = make_sample_corpus(3)

    reranker = KeywordCosineReranker(config=config)
    empty_digest = reranker.rerank_multi_lane([], corpus)
    assert empty_digest.core_papers == []
    assert empty_digest.tail_rescues == []
    assert empty_digest.blog_posts == []
    assert empty_digest.all_ranked == []
    assert empty_digest.arxiv_score_percentiles == {}
    assert reranker.calls == []

    p = make_sample_paper(title="Only Paper")
    t1_blog = _make_blog(title="T1 Blog", url="https://b.org/1", trust_tier=1)
    t2_blog = _make_blog(title="T2 Blog", url="https://b.org/2", trust_tier=2)
    empty_corpus_digest = KeywordCosineReranker(config=None).rerank_multi_lane(
        [p, t1_blog, t2_blog], []
    )
    assert len(empty_corpus_digest.core_papers) == 1
    assert empty_corpus_digest.core_papers[0].score == 0.0
    assert empty_corpus_digest.arxiv_score_percentiles == {}
    assert [b.title for b in empty_corpus_digest.blog_posts] == ["T1 Blog"]

    with open_dict(config):
        config.reranker.multi_lane.core_mode = "hybrid"
    hydra_digest = KeywordCosineReranker(config=config).rerank_multi_lane([p, t1_blog], corpus)
    assert len(hydra_digest.core_papers) == 1
    assert len(hydra_digest.blog_posts) == 1

    with pytest.raises(ValueError, match="top_k_core"):
        KeywordCosineReranker(config=config).rerank_multi_lane([p], corpus, top_k_core=-1)

    with open_dict(config):
        config.reranker.multi_lane.core_mode = "invalid_mode"
    with pytest.raises(ValueError, match="core_mode"):
        KeywordCosineReranker(config=config).rerank_multi_lane([p], corpus)

    p0 = make_sample_paper(title="P0", abstract="abs_zero")
    p1 = make_sample_paper(title="P1", abstract="abs_one")
    recorded_inputs: list[tuple[list[str], list[str]]] = []

    def _legacy_sim(s1: list[str], s2: list[str]) -> np.ndarray:
        recorded_inputs.append((list(s1), list(s2)))
        return np.array([[0.2, 0.2, 0.2], [0.8, 0.8, 0.8]])

    legacy_ranked = MatrixReranker(_legacy_sim).rerank([p0, p1], corpus)
    assert recorded_inputs == [(["abs_zero", "abs_one"], [c.abstract for c in sorted(corpus, key=lambda x: x.added_date, reverse=True)])]
    assert [x.title for x in legacy_ranked] == ["P1", "P0"]
    assert p1.score == pytest.approx(8.0)
    assert p0.score == pytest.approx(2.0)


class _DeterministicVectorMixin:
    _VOCAB: tuple[str, ...] = (
        "kv_cache",
        "quantization",
        "fp8",
        "speculative",
        "agent",
        "memory",
        "tool",
        "rl",
        "grpo",
        "biology",
    )

    @classmethod
    def _embed_matrix(cls, texts: list[str]) -> np.ndarray:
        mat = np.zeros((len(texts), len(cls._VOCAB)), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = re.findall(r"[a-z0-9_]+", (text or "").lower())
            counts = Counter(tokens)
            for col_idx, word in enumerate(cls._VOCAB):
                mat[row_idx, col_idx] = float(counts.get(word, 0))
            if not np.any(mat[row_idx]):
                mat[row_idx, -1] = 0.25
        return mat

    @classmethod
    def _cosine_matrix(cls, s1: list[str], s2: list[str]) -> np.ndarray:
        e1 = cls._embed_matrix(s1).astype(np.float64)
        e2 = cls._embed_matrix(s2).astype(np.float64)
        n1 = np.linalg.norm(e1, axis=1, keepdims=True)
        n2 = np.linalg.norm(e2, axis=1, keepdims=True)
        u1 = np.divide(e1, n1, out=np.zeros_like(e1), where=n1 != 0)
        u2 = np.divide(e2, n2, out=np.zeros_like(e2), where=n2 != 0)
        return np.dot(u1, u2.T)


class _PreencodingVectorReranker(_DeterministicVectorMixin, BaseReranker):
    def __init__(self, config: Any = None):
        self.config = config
        self.encode_calls: list[list[str]] = []
        self.sim_calls: list[tuple[list[str], list[str]]] = []

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        self.encode_calls.append(list(texts))
        return self._embed_matrix(texts)

    def get_similarity_score(self, s1: list[str], s2: list[str]) -> np.ndarray:
        self.sim_calls.append((list(s1), list(s2)))
        return self._cosine_matrix(s1, s2)


class _FallbackOnlyVectorReranker(_DeterministicVectorMixin, BaseReranker):
    def __init__(self, config: Any = None):
        self.config = config
        self.sim_calls: list[tuple[list[str], list[str]]] = []

    def get_similarity_score(self, s1: list[str], s2: list[str]) -> np.ndarray:
        self.sim_calls.append((list(s1), list(s2)))
        return self._cosine_matrix(s1, s2)


def test_rerank_multi_lane_encodes_corpus_once_and_matches_get_similarity_score():
    corpus = [
        CorpusPaper(
            key="Z_INF",
            title="KV Cache Quantization",
            abstract="kv_cache quantization fp8 speculative",
            added_date=datetime(2026, 3, 20, tzinfo=timezone.utc),
            paths=["inference"],
        ),
        CorpusPaper(
            key="Z_RL",
            title="GRPO Post-Training",
            abstract="rl grpo speculative",
            added_date=datetime(2026, 3, 10, tzinfo=timezone.utc),
            paths=["rl"],
        ),
        CorpusPaper(
            key="Z_BIO",
            title="Cell Biology",
            abstract="biology",
            added_date=datetime(2026, 2, 1, tzinfo=timezone.utc),
            paths=["bio"],
        ),
    ]
    papers = [
        make_sample_paper(
            title="FP8 KV Cache Kernel",
            abstract="kv_cache quantization fp8",
            url="https://arxiv.org/abs/2604.50001",
        ),
        make_sample_paper(
            title="GRPO Scaling",
            abstract="rl grpo",
            url="https://arxiv.org/abs/2604.50002",
        ),
        make_sample_paper(
            title="Persistent Agent Memory",
            abstract="agent memory tool",
            url="https://arxiv.org/abs/2604.50003",
        ),
        make_sample_paper(
            title="Unrelated Biology Note",
            abstract="biology",
            url="https://arxiv.org/abs/2604.50004",
        ),
    ]
    blogs = [
        _make_blog(
            title="Deep Serving Blog",
            abstract="Overview of serving",
            full_text=" ".join(["intro"] * 20 + ["kv_cache quantization fp8 speculative"] * 15),
            url="https://example.org/blog/serving-fp8",
            trust_tier=1,
        ),
        _make_blog(
            title="RL Post-Training Notes",
            abstract="rl grpo kv_cache",
            full_text="rl grpo kv_cache speculative",
            url="https://example.org/blog/rl-notes",
            trust_tier=2,
        ),
    ]

    ml_cfg = _make_ml_config(
        {
            "core_mode": "hybrid",
            "hybrid_alpha": 0.3,
            "hybrid_k": 2,
            "secondary_slots": 2,
            "secondary_min_similarity": 0.42,
            "secondary_tracks": [
                {"name": "AI Agents & Memory", "query": "agent memory tool"},
                {"name": "LLM Inference", "query": "kv_cache quantization fp8"},
            ],
            "blog_chunk_words": 25,
            "blog_chunk_stride": 20,
        }
    )

    pre_reranker = _PreencodingVectorReranker(config=ml_cfg)
    fallback_reranker = _FallbackOnlyVectorReranker(config=ml_cfg)

    digest_pre = pre_reranker.rerank_multi_lane([*papers, *blogs], corpus, top_k_core=2)
    digest_fallback = fallback_reranker.rerank_multi_lane([*papers, *blogs], corpus, top_k_core=2)

    expected_corpus_texts = [c.embedding_text() or c.abstract for c in corpus]
    corpus_encode_count = sum(1 for call in pre_reranker.encode_calls if call == expected_corpus_texts)
    assert corpus_encode_count == 1
    assert pre_reranker.sim_calls == []
    assert len(pre_reranker.encode_calls) == 4  # corpus, papers, track queries, blog chunks

    assert [p.title for p in digest_pre.core_papers] == [p.title for p in digest_fallback.core_papers]
    for p_pre, p_fb in zip(digest_pre.core_papers, digest_fallback.core_papers):
        assert p_pre.score == pytest.approx(p_fb.score, abs=1e-5)
        assert p_pre.zotero_neighbors == p_fb.zotero_neighbors

    assert [p.title for p in digest_pre.tail_rescues] == [p.title for p in digest_fallback.tail_rescues]
    for p_pre, p_fb in zip(digest_pre.tail_rescues, digest_fallback.tail_rescues):
        assert p_pre.theme == p_fb.theme
        assert p_pre.score == pytest.approx(p_fb.score, abs=1e-5)

    assert [b.title for b in digest_pre.blog_posts] == [b.title for b in digest_fallback.blog_posts]
    for b_pre, b_fb in zip(digest_pre.blog_posts, digest_fallback.blog_posts):
        assert b_pre.score == pytest.approx(b_fb.score, abs=1e-5)
        assert b_pre.zotero_neighbors == b_fb.zotero_neighbors

    assert digest_pre.arxiv_score_percentiles == pytest.approx(
        digest_fallback.arxiv_score_percentiles, abs=1e-5
    )


def test_api_reranker_multi_lane_encodes_corpus_once_and_matches_get_similarity_score(
    config, monkeypatch
):
    from zotero_arxiv_daily.reranker.api import ApiReranker

    with open_dict(config):
        config.reranker.api.key = "test-key"
        config.reranker.api.base_url = "https://api.example.test/v1"
        config.reranker.api.model = "test-embed"
        config.reranker.api.batch_size = 64

    recorded_batches: list[list[str]] = []

    class _StubEmbeddings:
        def create(self, *, input, model):
            batch = list(input)
            recorded_batches.append(batch)
            vecs = _DeterministicVectorMixin._embed_matrix(batch)
            return SimpleNamespace(
                data=[SimpleNamespace(embedding=row.tolist()) for row in vecs]
            )

    class _StubOpenAI:
        def __init__(self, **kwargs):
            self.embeddings = _StubEmbeddings()

    monkeypatch.setattr("zotero_arxiv_daily.reranker.api.OpenAI", _StubOpenAI)

    corpus = [
        CorpusPaper(
            key="Z1",
            title="KV Cache Quantization",
            abstract="kv_cache quantization fp8",
            added_date=datetime(2026, 3, 20, tzinfo=timezone.utc),
            paths=["inference"],
        ),
        CorpusPaper(
            key="Z2",
            title="RL Post-Training",
            abstract="rl grpo",
            added_date=datetime(2026, 3, 10, tzinfo=timezone.utc),
            paths=["rl"],
        ),
    ]
    papers = [
        make_sample_paper(
            title="FP8 Kernel",
            abstract="kv_cache quantization fp8",
            url="https://arxiv.org/abs/2604.60001",
        ),
        make_sample_paper(
            title="Agent Memory",
            abstract="agent memory tool",
            url="https://arxiv.org/abs/2604.60002",
        ),
    ]
    blogs = [
        _make_blog(
            title="Serving Blog",
            abstract="kv_cache fp8 speculative",
            full_text="kv_cache fp8 speculative quantization",
            url="https://example.org/blog/api-serving",
            trust_tier=1,
        )
    ]

    api_reranker = ApiReranker(config)
    digest_pre = api_reranker.rerank_multi_lane([*papers, *blogs], corpus, top_k_core=1)

    expected_corpus_texts = [c.embedding_text() or c.abstract for c in corpus]
    corpus_batch_count = sum(1 for batch in recorded_batches if batch == expected_corpus_texts)
    assert corpus_batch_count == 1

    # Compare against forcing ApiReranker's get_similarity_score path directly
    fallback_api = ApiReranker(config)
    monkeypatch.setattr(fallback_api, "_supports_preencoded_corpus", lambda: False)
    digest_fb = fallback_api.rerank_multi_lane([*papers, *blogs], corpus, top_k_core=1)

    assert [p.title for p in digest_pre.core_papers] == [p.title for p in digest_fb.core_papers]
    assert digest_pre.core_papers[0].score == pytest.approx(digest_fb.core_papers[0].score, abs=1e-5)
    assert [b.title for b in digest_pre.blog_posts] == [b.title for b in digest_fb.blog_posts]
    assert digest_pre.blog_posts[0].score == pytest.approx(digest_fb.blog_posts[0].score, abs=1e-5)
