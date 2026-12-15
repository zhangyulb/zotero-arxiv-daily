"""Tests for LocalReranker — requires sentence-transformers, marked slow."""

import sys
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from zotero_arxiv_daily.reranker.local import LocalReranker


@pytest.mark.slow
def test_local_reranker(config):
    reranker = LocalReranker(config)
    score = reranker.get_similarity_score(["hello", "world"], ["ping"])
    assert score.shape == (2, 1)


def test_local_reranker_casts_cpu_model_to_float32(config, monkeypatch):
    """On CPU, bfloat16 models must be cast to float32 to avoid 15x software BF16 slowdown."""
    cast_dtypes = []

    class FakeEncoder:
        def __init__(self, model_name, **kwargs):
            self.device = SimpleNamespace(type="cpu")

        def to(self, dtype):
            cast_dtypes.append(dtype)
            return self

        def encode(self, texts, **kwargs):
            return np.ones((len(texts), 4), dtype=np.float32)

        def similarity(self, f1, f2):
            return torch.ones((len(f1), len(f2)), dtype=torch.float32)

    fake_st_mod = SimpleNamespace(SentenceTransformer=FakeEncoder)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st_mod)

    reranker = LocalReranker(config)
    score = reranker.get_similarity_score(["paper 1", "paper 2"], ["corpus 1"])
    assert score.shape == (2, 1)
    assert cast_dtypes == [torch.float32]


def test_local_reranker_caches_sentence_transformer_across_calls(config, monkeypatch):
    init_calls = []

    class FakeEncoder:
        def __init__(self, model_name, **kwargs):
            init_calls.append(model_name)
            self.device = SimpleNamespace(type="cpu")

        def to(self, dtype):
            return self

        def encode(self, texts, **kwargs):
            return np.ones((len(texts), 4), dtype=np.float32)

        def similarity(self, f1, f2):
            return torch.ones((len(f1), len(f2)), dtype=torch.float32)

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=FakeEncoder))

    reranker = LocalReranker(config)
    reranker.get_similarity_score(["a"], ["b"])
    reranker.get_similarity_score(["c"], ["d"])
    reranker.get_similarity_score(["e"], ["f"])
    assert len(init_calls) == 1


def test_local_reranker_multi_lane_encodes_corpus_once_with_score_parity(config, monkeypatch):
    from datetime import datetime, timezone
    import hashlib
    import re

    from tests.canned_responses import make_sample_paper
    from zotero_arxiv_daily.protocol import CorpusPaper, Paper

    init_calls: list[str] = []
    encode_calls: list[list[str]] = []

    def _deterministic_vec(text: str, dim: int = 8) -> np.ndarray:
        vec = np.zeros(dim, dtype=np.float32)
        for token in re.findall(r"[a-z0-9_]+", (text or "").lower()):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = digest[0] % dim
            sign = 1.0 if (digest[1] & 1) == 0 else -1.0
            vec[idx] += sign * (1.0 + (digest[2] / 255.0))
        if not np.any(vec):
            vec[0] = 1.0
        return vec

    class FakeEncoder:
        def __init__(self, model_name, **kwargs):
            init_calls.append(model_name)
            self.device = SimpleNamespace(type="cpu")

        def to(self, dtype):
            return self

        def encode(self, texts, **kwargs):
            encode_calls.append(list(texts))
            return np.stack([_deterministic_vec(t) for t in texts], axis=0)

        def similarity(self, f1, f2):
            a1 = torch.as_tensor(f1, dtype=torch.float32)
            a2 = torch.as_tensor(f2, dtype=torch.float32)
            n1 = a1 / torch.clamp(torch.linalg.norm(a1, dim=1, keepdim=True), min=1e-12)
            n2 = a2 / torch.clamp(torch.linalg.norm(a2, dim=1, keepdim=True), min=1e-12)
            return n1 @ n2.T

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=FakeEncoder),
    )

    corpus = [
        CorpusPaper(
            key="Z1",
            title="KV Cache Quantization",
            abstract="kv_cache fp8 attention serving",
            added_date=datetime(2026, 3, 20, tzinfo=timezone.utc),
            paths=["inference"],
        ),
        CorpusPaper(
            key="Z2",
            title="GRPO Reasoning",
            abstract="grpo reinforcement learning reasoning",
            added_date=datetime(2026, 3, 10, tzinfo=timezone.utc),
            paths=["rl"],
        ),
    ]
    papers = [
        make_sample_paper(
            title="Speculative KV Compression",
            abstract="kv_cache fp8 attention serving",
            url="https://arxiv.org/abs/2604.70001",
        ),
        make_sample_paper(
            title="Verifier-Guided GRPO",
            abstract="grpo reinforcement learning reasoning",
            url="https://arxiv.org/abs/2604.70002",
        ),
        make_sample_paper(
            title="Persistent Agent Harness",
            abstract="AI coding and research agents tool use persistent agent memory",
            url="https://arxiv.org/abs/2604.70003",
        ),
    ]
    blogs = [
        Paper(
            source="blog",
            item_kind="blog",
            source_id="vllm_blog",
            source_name="vLLM Blog",
            trust_tier=1,
            title="FP8 Serving Deep Dive",
            authors=["vLLM Team"],
            abstract="kv_cache fp8 attention serving",
            full_text="kv_cache fp8 attention serving kernels",
            url="https://blog.vllm.ai/fp8-deep-dive",
        ),
        Paper(
            source="blog",
            item_kind="blog",
            source_id="rl_blog",
            source_name="RL Blog",
            trust_tier=1,
            title="RL Post-Training Notes",
            authors=["RL Team"],
            abstract="grpo reinforcement learning",
            full_text="grpo reinforcement learning reasoning rollouts",
            url="https://example.org/blog/rl-post-training",
        ),
    ]

    reranker = LocalReranker(config)
    assert reranker.encode_texts([]).shape == (0, 0)

    digest_pre = reranker.rerank_multi_lane([*papers, *blogs], corpus, top_k_core=2)
    expected_corpus_texts = [c.embedding_text() or c.abstract for c in corpus]
    corpus_encode_count = sum(1 for batch in encode_calls if batch == expected_corpus_texts)

    assert len(init_calls) == 1
    assert corpus_encode_count == 1

    # Compare against forcing the get_similarity_score path (encode_texts returns None)
    fallback_reranker = LocalReranker(config)
    monkeypatch.setattr(fallback_reranker, "encode_texts", lambda texts: None)
    digest_fb = fallback_reranker.rerank_multi_lane([*papers, *blogs], corpus, top_k_core=2)

    assert [p.title for p in digest_pre.core_papers] == [p.title for p in digest_fb.core_papers]
    for p_pre, p_fb in zip(digest_pre.core_papers, digest_fb.core_papers):
        assert p_pre.score == pytest.approx(p_fb.score, abs=1e-5)
        assert p_pre.zotero_neighbors == p_fb.zotero_neighbors

    assert [p.title for p in digest_pre.tail_rescues] == [p.title for p in digest_fb.tail_rescues]
    for p_pre, p_fb in zip(digest_pre.tail_rescues, digest_fb.tail_rescues):
        assert p_pre.score == pytest.approx(p_fb.score, abs=1e-5)

    assert [b.title for b in digest_pre.blog_posts] == [b.title for b in digest_fb.blog_posts]
    for b_pre, b_fb in zip(digest_pre.blog_posts, digest_fb.blog_posts):
        assert b_pre.score == pytest.approx(b_fb.score, abs=1e-5)
        assert b_pre.zotero_neighbors == b_fb.zotero_neighbors


