from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Type

import numpy as np
from omegaconf import DictConfig

from ..canonical import deduplicate_corpus, merge_companion_items
from ..protocol import CorpusPaper, Paper, RankedDigest, ZoteroNeighbor
from ..utils import normalize_bool

_PERCENTILE_KEYS: tuple[int, ...] = (25, 45, 50, 65, 70, 75, 85, 90)


def chunk_text(
    text: str,
    *,
    chunk_words: int = 350,
    stride_words: int = 220,
    max_chunks: int = 40,
) -> list[str]:
    """Split long-form text into overlapping word windows, evenly sampled if exceeding max_chunks."""
    if chunk_words <= 0:
        raise ValueError("chunk_words must be > 0")
    if stride_words <= 0:
        raise ValueError("stride_words must be > 0")
    if max_chunks <= 0:
        raise ValueError("max_chunks must be > 0")
    if not text or not isinstance(text, str):
        return []
    stripped = text.strip()
    if not stripped:
        return []

    words = stripped.split()
    if len(words) <= chunk_words:
        return [stripped]

    chunks: list[str] = []
    start = 0
    n_words = len(words)
    while start < n_words:
        end = min(start + chunk_words, n_words)
        chunks.append(" ".join(words[start:end]))
        if end >= n_words:
            break
        start += stride_words

    if len(chunks) <= max_chunks:
        return chunks
    if max_chunks == 1:
        return [chunks[0]]

    last_idx = len(chunks) - 1
    sampled_indices = [
        int(round(i * last_idx / (max_chunks - 1))) for i in range(max_chunks)
    ]
    return [chunks[i] for i in sampled_indices]


@dataclass(frozen=True)
class _MultiLaneSettings:
    core_mode: str = "baseline"
    hybrid_alpha: float = 0.3
    hybrid_k: int = 5
    secondary_slots: int = 4
    secondary_min_similarity: float = 0.42
    secondary_tracks: tuple[tuple[str, str], ...] = ()
    blog_chunk_words: int = 350
    blog_chunk_stride: int = 220
    blog_max_chunks: int = 40
    tier1_always_surface: bool = True
    tier2_arxiv_percentile: int = 65
    tier3_arxiv_percentile: int = 85
    tier2_fallback_score: float = 3.2
    tier3_fallback_score: float = 3.8


def _cfg_get(mapping: Any, key: str, default: Any = None) -> Any:
    if mapping is None:
        return default
    if hasattr(mapping, "get"):
        val = mapping.get(key, default)
    else:
        val = getattr(mapping, key, default)
    return default if val is None else val


def _load_multi_lane_settings(config: Any) -> _MultiLaneSettings:
    reranker_cfg = _cfg_get(config, "reranker", None)
    ml_cfg = _cfg_get(reranker_cfg, "multi_lane", None)
    if ml_cfg is None:
        return _MultiLaneSettings()

    core_mode = str(_cfg_get(ml_cfg, "core_mode", "baseline")).strip().lower()
    if core_mode not in ("baseline", "hybrid"):
        raise ValueError(
            f"Unsupported reranker.multi_lane.core_mode: {core_mode!r}. "
            "Expected 'baseline' or 'hybrid'."
        )

    hybrid_alpha = float(_cfg_get(ml_cfg, "hybrid_alpha", 0.3))
    if not 0.0 <= hybrid_alpha <= 1.0:
        raise ValueError(f"hybrid_alpha must be in [0, 1], got {hybrid_alpha}")

    hybrid_k = int(_cfg_get(ml_cfg, "hybrid_k", 5))
    if hybrid_k < 1:
        raise ValueError(f"hybrid_k must be >= 1, got {hybrid_k}")

    raw_tracks = _cfg_get(ml_cfg, "secondary_tracks", ())
    parsed_tracks: list[tuple[str, str]] = []
    for track in raw_tracks:
        name = str(_cfg_get(track, "name", "")).strip()
        query = str(_cfg_get(track, "query", "")).strip()
        if query:
            parsed_tracks.append((name or query[:40], query))

    cutoffs = _cfg_get(ml_cfg, "blog_tier_cutoffs", None)
    return _MultiLaneSettings(
        core_mode=core_mode,
        hybrid_alpha=hybrid_alpha,
        hybrid_k=hybrid_k,
        secondary_slots=max(0, int(_cfg_get(ml_cfg, "secondary_slots", 4))),
        secondary_min_similarity=float(_cfg_get(ml_cfg, "secondary_min_similarity", 0.42)),
        secondary_tracks=tuple(parsed_tracks),
        blog_chunk_words=int(_cfg_get(ml_cfg, "blog_chunk_words", 350)),
        blog_chunk_stride=int(_cfg_get(ml_cfg, "blog_chunk_stride", 220)),
        blog_max_chunks=int(_cfg_get(ml_cfg, "blog_max_chunks", 40)),
        tier1_always_surface=normalize_bool(
            _cfg_get(cutoffs, "tier1_always_surface", True), default=True
        ),
        tier2_arxiv_percentile=int(_cfg_get(cutoffs, "tier2_arxiv_percentile", 65)),
        tier3_arxiv_percentile=int(_cfg_get(cutoffs, "tier3_arxiv_percentile", 85)),
        tier2_fallback_score=float(_cfg_get(cutoffs, "tier2_fallback_score", 3.2)),
        tier3_fallback_score=float(_cfg_get(cutoffs, "tier3_fallback_score", 3.8)),
    )


def _sortable_datetime(dt: datetime | None) -> datetime:
    if dt is None:
        return datetime.min.replace(tzinfo=timezone.utc)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _paper_candidate_text(paper: Paper) -> str:
    title = (paper.title or "").strip()
    abstract = (paper.abstract or "").strip()
    if title and abstract:
        return f"{title}\n\n{abstract}"
    if title:
        return title
    return paper.abstract or ""


def _score_against_corpus(
    sim_matrix: np.ndarray,
    recency_weights: np.ndarray,
    recency_norm: np.ndarray,
    settings: _MultiLaneSettings,
) -> np.ndarray:
    baseline = (sim_matrix * recency_weights).sum(axis=1) * 10.0
    if settings.core_mode == "baseline":
        return baseline
    n_corpus = sim_matrix.shape[1]
    k_eff = min(settings.hybrid_k, n_corpus)
    gentle_weights = 0.85 + 0.15 * recency_norm
    top_idx = np.argsort(sim_matrix, axis=1)[:, -k_eff:]
    row_idx = np.arange(sim_matrix.shape[0])[:, None]
    top_sims = sim_matrix[row_idx, top_idx]
    top_gentle = gentle_weights[top_idx]
    topk_recency_mean = (top_sims * top_gentle).mean(axis=1) * 10.0
    return (1.0 - settings.hybrid_alpha) * baseline + settings.hybrid_alpha * topk_recency_mean


def _top_zotero_neighbors(
    sim_row: np.ndarray,
    corpus: list[CorpusPaper],
    k: int = 2,
) -> list[ZoteroNeighbor]:
    if not corpus or sim_row.size == 0:
        return []
    top_k = min(k, len(corpus))
    top_indices = np.argsort(-sim_row, kind="stable")[:top_k]
    neighbors: list[ZoteroNeighbor] = []
    for idx in top_indices:
        item = corpus[int(idx)]
        date_str = item.added_date.strftime("%Y-%m-%d") if item.added_date is not None else ""
        neighbors.append(
            ZoteroNeighbor(
                key=item.key,
                title=item.title,
                date_added=date_str,
                similarity=round(float(sim_row[int(idx)]), 4),
            )
        )
    return neighbors


def _compute_percentiles(scores: np.ndarray) -> dict[str, float]:
    if scores.size == 0:
        return {}
    return {
        f"p{q}": round(float(np.percentile(scores, q)), 4)
        for q in _PERCENTILE_KEYS
    }


def _blog_passes_tier_gate(
    blog: Paper,
    score: float,
    settings: _MultiLaneSettings,
    percentiles: dict[str, float],
    paper_scores: np.ndarray | None,
) -> bool:
    tier = blog.trust_tier
    if tier == 1 and settings.tier1_always_surface:
        return True

    if tier in (1, 2):
        pct = settings.tier2_arxiv_percentile
        fallback = settings.tier2_fallback_score
    else:
        pct = settings.tier3_arxiv_percentile
        fallback = settings.tier3_fallback_score

    if percentiles:
        pct_key = f"p{pct}"
        if pct_key in percentiles:
            cutoff = percentiles[pct_key]
        elif paper_scores is not None and paper_scores.size > 0:
            cutoff = round(float(np.percentile(paper_scores, pct)), 4)
        else:
            cutoff = fallback
    else:
        cutoff = fallback

    return score >= cutoff


class BaseReranker(ABC):
    has_failures: bool = False

    def __init__(self, config: DictConfig):
        if hasattr(config, "executor") and hasattr(config.executor, "debug"):
            config.executor.debug = normalize_bool(config.executor.debug, default=False)
        self.config = config

    def encode_texts(self, texts: list[str]) -> np.ndarray | None:
        """Optionally encode texts into a 2D embedding matrix for cross-lane reuse."""
        return None

    def _compute_similarity_from_embeddings(
        self,
        f1: np.ndarray,
        f2: np.ndarray,
    ) -> np.ndarray:
        if (
            f1.ndim != 2
            or f2.ndim != 2
            or f1.shape[0] == 0
            or f2.shape[0] == 0
            or f1.shape[1] == 0
            or f2.shape[1] == 0
        ):
            return np.zeros((f1.shape[0], f2.shape[0]), dtype=np.float64)
        arr1 = np.asarray(f1, dtype=np.float64)
        arr2 = np.asarray(f2, dtype=np.float64)
        norm1 = np.linalg.norm(arr1, axis=1, keepdims=True)
        norm2 = np.linalg.norm(arr2, axis=1, keepdims=True)
        n1 = np.divide(arr1, norm1, out=np.zeros_like(arr1), where=norm1 != 0)
        n2 = np.divide(arr2, norm2, out=np.zeros_like(arr2), where=norm2 != 0)
        return np.dot(n1, n2.T)

    def _supports_preencoded_corpus(self) -> bool:
        if "get_similarity_score" in self.__dict__:
            return False
        default_fn = getattr(type(self), "_default_get_similarity_score", None)
        if default_fn is not None and getattr(type(self), "get_similarity_score", None) is not default_fn:
            return False
        return True

    def rerank(self, candidates: list[Paper], corpus: list[CorpusPaper]) -> list[Paper]:
        corpus = sorted(corpus, key=lambda x: x.added_date, reverse=True)
        time_decay_weight = 1 / (1 + np.log10(np.arange(len(corpus)) + 1))
        time_decay_weight: np.ndarray = time_decay_weight / time_decay_weight.sum()
        sim = self.get_similarity_score([c.abstract for c in candidates], [c.abstract for c in corpus])
        assert sim.shape == (len(candidates), len(corpus))
        scores = (sim * time_decay_weight).sum(axis=1) * 10
        for s, c in zip(scores, candidates):
            c.score = float(s)
        candidates = sorted(
            candidates,
            key=lambda x: x.score if x.score is not None else float("-inf"),
            reverse=True,
        )
        return candidates

    def rerank_multi_lane(
        self,
        candidates: list[Paper],
        corpus: list[CorpusPaper],
        *,
        top_k_core: int | None = None,
    ) -> RankedDigest:
        """Rank papers and blogs into 3 quota-isolated lanes with companion merging."""
        if top_k_core is not None and top_k_core < 0:
            raise ValueError("top_k_core must be >= 0")

        if not candidates:
            return RankedDigest(
                core_papers=[],
                tail_rescues=[],
                blog_posts=[],
                all_ranked=[],
                arxiv_score_percentiles={},
            )

        settings = _load_multi_lane_settings(self.config)

        dedup_corpus = sorted(
            deduplicate_corpus(corpus),
            key=lambda c: _sortable_datetime(c.added_date),
            reverse=True,
        )
        corpus_texts = [c.embedding_text() or c.abstract for c in dedup_corpus]
        if dedup_corpus:
            ranks = np.arange(len(dedup_corpus), dtype=np.float64)
            raw_weights = 1.0 / (1.0 + np.log10(ranks + 1.0))
            recency_weights = raw_weights / raw_weights.sum()
            if len(raw_weights) > 1:
                weight_span = float(raw_weights.max() - raw_weights.min())
                recency_norm = (
                    (raw_weights - raw_weights.min()) / weight_span
                    if weight_span > 0
                    else np.ones_like(raw_weights)
                )
            else:
                recency_norm = np.ones_like(raw_weights)
        else:
            recency_weights = np.empty(0, dtype=np.float64)
            recency_norm = np.empty(0, dtype=np.float64)

        paper_candidates: list[Paper] = []
        blog_candidates: list[Paper] = []
        for item in candidates:
            if item.item_kind == "blog" or item.source == "blog":
                blog_candidates.append(item)
            else:
                paper_candidates.append(item)

        corpus_embs: np.ndarray | None = None
        corpus_embs_computed = False
        use_preencoded = bool(dedup_corpus) and self._supports_preencoded_corpus()

        def _get_corpus_embs() -> np.ndarray | None:
            nonlocal corpus_embs, corpus_embs_computed
            if not use_preencoded:
                return None
            if not corpus_embs_computed:
                corpus_embs_computed = True
                corpus_embs = self.encode_texts(corpus_texts)
            return corpus_embs

        scored_papers: list[Paper] = []
        paper_embs: np.ndarray | None = None
        paper_scores_arr: np.ndarray | None = None
        arxiv_percentiles: dict[str, float] = {}
        if paper_candidates:
            if dedup_corpus:
                paper_texts = [_paper_candidate_text(p) for p in paper_candidates]
                preencoded_corpus = _get_corpus_embs()
                if preencoded_corpus is not None:
                    paper_embs = self.encode_texts(paper_texts)
                if preencoded_corpus is not None and paper_embs is not None:
                    sim_papers = np.asarray(
                        self._compute_similarity_from_embeddings(paper_embs, preencoded_corpus),
                        dtype=np.float64,
                    )
                else:
                    sim_papers = np.asarray(
                        self.get_similarity_score(paper_texts, corpus_texts),
                        dtype=np.float64,
                    )
                assert sim_papers.shape == (len(paper_candidates), len(dedup_corpus))
                paper_scores_arr = _score_against_corpus(
                    sim_papers, recency_weights, recency_norm, settings
                )
                arxiv_percentiles = _compute_percentiles(paper_scores_arr)
                for idx, paper in enumerate(paper_candidates):
                    scored_papers.append(
                        replace(
                            paper,
                            score=float(paper_scores_arr[idx]),
                            lane="core",
                            zotero_neighbors=_top_zotero_neighbors(
                                sim_papers[idx], dedup_corpus, k=2
                            ),
                        )
                    )
            else:
                for paper in paper_candidates:
                    scored_papers.append(
                        replace(paper, score=0.0, lane="core", zotero_neighbors=[])
                    )
            scored_order = sorted(
                range(len(scored_papers)),
                key=lambda i: scored_papers[i].score if scored_papers[i].score is not None else 0.0,
                reverse=True,
            )
            scored_papers = [scored_papers[i] for i in scored_order]
            if paper_embs is not None:
                paper_embs = paper_embs[scored_order]

        core_limit = top_k_core if top_k_core is not None else 20
        core_window = min(core_limit, len(scored_papers))
        core_papers = scored_papers[:core_window]

        tail_rescues: list[Paper] = []
        eligible_papers = scored_papers[core_window:]
        if eligible_papers and settings.secondary_tracks and settings.secondary_slots > 0:
            eligible_texts = [_paper_candidate_text(p) for p in eligible_papers]
            track_names = [name for name, _ in settings.secondary_tracks]
            track_queries = [query for _, query in settings.secondary_tracks]
            eligible_embs = (
                paper_embs[core_window:]
                if paper_embs is not None and paper_embs.ndim == 2 and paper_embs.shape[1] > 0
                else None
            )
            track_embs = self.encode_texts(track_queries) if eligible_embs is not None else None
            if eligible_embs is not None and track_embs is not None:
                sim_sec = np.asarray(
                    self._compute_similarity_from_embeddings(eligible_embs, track_embs),
                    dtype=np.float64,
                )
            else:
                sim_sec = np.asarray(
                    self.get_similarity_score(eligible_texts, track_queries),
                    dtype=np.float64,
                )
            assert sim_sec.shape == (len(eligible_papers), len(track_queries))

            rescued_candidates: list[tuple[float, float, Paper, str]] = []
            for idx, paper in enumerate(eligible_papers):
                row = sim_sec[idx]
                best_track_idx = int(np.argmax(row))
                max_sim = float(row[best_track_idx])
                if max_sim >= settings.secondary_min_similarity:
                    rescued_candidates.append(
                        (
                            max_sim,
                            paper.score if paper.score is not None else 0.0,
                            paper,
                            track_names[best_track_idx],
                        )
                    )

            rescued_candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
            for max_sim, _, paper, track_name in rescued_candidates[: settings.secondary_slots]:
                t_score = round(float(max_sim * 10.0), 4)
                tail_rescues.append(
                    replace(
                        paper,
                        lane="tail_rescue",
                        theme=track_name,
                        score=t_score,
                        track_score=t_score,
                    )
                )

        surviving_blogs: list[Paper] = []
        if blog_candidates:
            all_blog_chunks: list[str] = []
            chunk_slices: list[tuple[int, int]] = []
            for blog in blog_candidates:
                body = (
                    blog.full_text
                    if (blog.full_text and blog.full_text.strip())
                    else (blog.abstract or "")
                )
                raw_chunks = chunk_text(
                    body,
                    chunk_words=settings.blog_chunk_words,
                    stride_words=settings.blog_chunk_stride,
                    max_chunks=settings.blog_max_chunks,
                )
                title = (blog.title or "").strip()
                if raw_chunks:
                    anchored = [f"{title}\n\n{chunk}" if title else chunk for chunk in raw_chunks]
                elif title:
                    anchored = [title]
                else:
                    anchored = []
                start = len(all_blog_chunks)
                all_blog_chunks.extend(anchored)
                chunk_slices.append((start, len(all_blog_chunks)))

            if dedup_corpus and all_blog_chunks:
                preencoded_corpus = _get_corpus_embs()
                blog_embs = (
                    self.encode_texts(all_blog_chunks)
                    if preencoded_corpus is not None
                    else None
                )
                if preencoded_corpus is not None and blog_embs is not None:
                    sim_blogs = np.asarray(
                        self._compute_similarity_from_embeddings(blog_embs, preencoded_corpus),
                        dtype=np.float64,
                    )
                else:
                    sim_blogs = np.asarray(
                        self.get_similarity_score(all_blog_chunks, corpus_texts),
                        dtype=np.float64,
                    )
                assert sim_blogs.shape == (len(all_blog_chunks), len(dedup_corpus))
                chunk_scores = _score_against_corpus(
                    sim_blogs, recency_weights, recency_norm, settings
                )
            else:
                sim_blogs = np.empty((0, len(dedup_corpus)), dtype=np.float64)
                chunk_scores = np.empty(0, dtype=np.float64)

            for blog, (start, end) in zip(blog_candidates, chunk_slices):
                if dedup_corpus and end > start:
                    blog_chunk_scores = chunk_scores[start:end]
                    if blog_chunk_scores.size == 1:
                        blog_score = float(blog_chunk_scores[0])
                        best_offset = 0
                    else:
                        order = np.argsort(-blog_chunk_scores, kind="stable")
                        blog_score = float(blog_chunk_scores[order[:2]].mean())
                        best_offset = int(order[0])
                    neighbors = _top_zotero_neighbors(
                        sim_blogs[start + best_offset], dedup_corpus, k=2
                    )
                else:
                    blog_score = 0.0
                    neighbors = []

                if _blog_passes_tier_gate(
                    blog, blog_score, settings, arxiv_percentiles, paper_scores_arr
                ):
                    surviving_blogs.append(
                        replace(
                            blog,
                            score=blog_score,
                            lane="blog",
                            zotero_neighbors=neighbors,
                        )
                    )

            surviving_blogs.sort(
                key=lambda b: (
                    -(b.score if b.score is not None else 0.0),
                    b.trust_tier if b.trust_tier is not None else 3,
                )
            )

        merged_selected = merge_companion_items([*core_papers, *tail_rescues, *surviving_blogs])
        final_core = [item for item in merged_selected if item.lane == "core"]
        final_tail = [item for item in merged_selected if item.lane == "tail_rescue"]
        final_blogs = [item for item in merged_selected if item.lane == "blog"]

        final_core.sort(key=lambda p: p.score if p.score is not None else 0.0, reverse=True)
        final_tail.sort(key=lambda p: p.score if p.score is not None else 0.0, reverse=True)
        final_blogs.sort(
            key=lambda b: (
                -(b.score if b.score is not None else 0.0),
                b.trust_tier if b.trust_tier is not None else 3,
            )
        )

        all_ranked = merge_companion_items([*scored_papers, *surviving_blogs])
        all_ranked.sort(key=lambda p: p.score if p.score is not None else 0.0, reverse=True)

        return RankedDigest(
            core_papers=final_core,
            tail_rescues=final_tail,
            blog_posts=final_blogs,
            all_ranked=all_ranked,
            arxiv_score_percentiles=arxiv_percentiles,
        )

    @abstractmethod
    def get_similarity_score(self, s1: list[str], s2: list[str]) -> np.ndarray:
        raise NotImplementedError


registered_rerankers = {}


def register_reranker(name: str):
    def decorator(cls):
        registered_rerankers[name] = cls
        return cls
    return decorator


def get_reranker_cls(name: str) -> Type[BaseReranker]:
    if name not in registered_rerankers:
        raise ValueError(f"Reranker {name} not found")
    return registered_rerankers[name]