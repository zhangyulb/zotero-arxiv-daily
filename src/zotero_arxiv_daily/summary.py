"""Prototype C Action-First Tiered Radar summary builder, Markdown renderer, and grounding verifier."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import json
import re
from typing import Any, Mapping, Sequence

from loguru import logger
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential
import tiktoken

from .canonical import (
    canonical_key,
    canonicalize_url,
    extract_arxiv_id,
    extract_linked_arxiv_ids,
    merge_companion_items,
    normalize_title,
)
from .protocol import (
    Paper,
    RankedDigest,
    ZoteroNeighbor,
    _is_retryable_llm_error,
    _request_llm,
)

VALID_ACTIONS = frozenset({"Deep-Read", "Save-to-Inbox", "Skim"})
_PROMPT_TOKEN_LIMIT = 6000
_UNIT_PROXIMITY_WINDOW = 60
_SIM_TOLERANCE = 0.001 + 1e-9
_READ_WPM = 220.0

_SOURCE_LABELS: dict[str, str] = {
    "arxiv": "arXiv",
    "biorxiv": "bioRxiv",
    "medrxiv": "medRxiv",
    "chemrxiv": "chemRxiv",
    "blog": "Blog",
}

_THEME_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "Vision & Restoration",
        re.compile(
            r"\b(?:"
            r"super[- ]resolution|restoration|deblur\w*|denois\w*|vsr|"
            r"image\s+editing|video\s+editing|inpaint\w*|upsampl\w*|derain\w*|dehaz\w*|"
            r"low[- ]light|camera\s+isp|raw\s+image"
            r")\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "Generative & Flow",
        re.compile(
            r"\b(?:"
            r"flow\s+matching|rectified\s+flow|diffusion|video\s+generation|image\s+generation|"
            r"visual\s+tokeniz\w*|tokeniz\w*|vae|autoencoder|"
            r"gaussian\s+splatting|3d\s+gaussian|neural\s+rendering|world\s+models?"
            r")\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "Inference & Systems",
        re.compile(
            r"\b(?:"
            r"quantiz\w*|kv[- ]cache|speculative\s+decoding|attention\s+kernels?|"
            r"prefill|disaggregated|inference\s+serving|vllm|sglang|tensorrt|fp8|int4|int8|"
            r"serving\s+systems?|cuda\s+kernels?|flashattention|throughput|latency"
            r")\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "RL Post-Training",
        re.compile(
            r"\b(?:"
            r"reinforcement\s+learning|rl\s+post[- ]training|post[- ]training|"
            r"grpo|ppo|dpo|rlhf|rlvr|reward\s+model\w*|policy\s+distillation|"
            r"verifier[- ]guided|rollouts?"
            r")\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "Agents & Memory",
        re.compile(
            r"\b(?:"
            r"coding\s+agents?|ai\s+agents?|agentic|multi[- ]agent|tool\s+use|"
            r"agent\s+memory|persistent\s+memory|memory\s+graphs?|orchestration|"
            r"verification\s+harness|workflow\s+automation|self[- ]verifying\s+agents?|agents?"
            r")\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "Multimodal & Vision",
        re.compile(
            r"\b(?:"
            r"multimodal|vlms?|vision[- ]language|3d\s+vision|visual\s+reasoning|"
            r"object\s+detection|segmentation|video\s+understanding"
            r")\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "Interpretability",
        re.compile(
            r"\b(?:"
            r"mechanistic\s+interpretability|interpretability|circuit\s+tracing|"
            r"sparse\s+autoencoder|feature\s+steering|monosemantic"
            r")\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "Retrieval & Search",
        re.compile(
            r"\b(?:"
            r"retrieval[- ]augmented|rag|dense\s+retrieval|rerank\w*|"
            r"vector\s+search|embedding\s+models?"
            r")\b",
            flags=re.IGNORECASE,
        ),
    ),
)


@dataclass
class RadarItem:
    index: int
    title: str
    url: str
    canonical_id: str
    item_kind: str
    source_label: str
    lane: str
    score: float | None
    theme: str
    action: str
    pdf_url: str | None
    companion_url: str | None
    companion_arxiv_id: str | None
    published: str | None
    authors: list[str]
    affiliations: list[str] | None
    mechanism: str
    evidence_and_caveats: str
    zotero_delta: str
    one_line_summary: str
    zotero_neighbors: list[ZoteroNeighbor] = field(default_factory=list)


@dataclass
class RadarDigest:
    date: str
    total_arxiv_screened: int
    total_blogs_screened: int
    is_quiet_day: bool
    synthesis_bullets: list[str]
    deep_cards: list[RadarItem]
    quick_radar: list[RadarItem]
    all_items: list[RadarItem]
    companion_pairs: list[tuple[str, str]]
    has_failures: bool = False


@dataclass
class GroundingReport:
    passed: bool
    layer1_readable_words: int
    total_readable_words: int
    estimated_scan_min: float
    urls_verified: int
    urls_total: int
    arxiv_ids_verified: int
    arxiv_ids_total: int
    zotero_keys_verified: int
    zotero_keys_total: int
    zotero_titles_verified: int
    quant_claims_verified: int
    quant_claims_total: int
    layer1_quant_checked: int
    companion_pairs_merged: int
    companion_pairs_total: int
    failures: list[str] = field(default_factory=list)


def _paper_key(paper: Paper) -> str:
    if paper.canonical_id and paper.canonical_id.strip():
        return paper.canonical_id.strip().lower()
    computed = canonical_key(url=paper.url, doi=paper.doi, title=paper.title)
    return computed or (paper.url or paper.title or "").strip().lower()


def _is_blog_paper(paper: Paper) -> bool:
    return paper.item_kind == "blog" or paper.source == "blog"


def _extract_companion_info(paper: Paper) -> tuple[str | None, str | None, str | None]:
    if paper.item_kind != "companion_pair" and not paper.companion_url:
        return None, None, None

    url_aid = extract_arxiv_id(paper.url)
    comp_aid = extract_arxiv_id(paper.companion_url)
    canon_aid = extract_arxiv_id(paper.canonical_id)
    linked_aid = next((aid for raw in paper.linked_arxiv_ids if (aid := extract_arxiv_id(raw))), None)

    bare_aid = comp_aid or url_aid or canon_aid or linked_aid

    if url_aid and paper.companion_url and not comp_aid:
        blog_url = paper.companion_url
        companion_url = paper.companion_url
    else:
        blog_url = paper.url if (paper.url and not url_aid) else None
        companion_url = paper.companion_url or (f"https://arxiv.org/abs/{bare_aid}" if bare_aid else None)

    return blog_url, companion_url, bare_aid


def _format_source_label(paper: Paper) -> str:
    if paper.item_kind == "companion_pair":
        base = (paper.source_name or _SOURCE_LABELS.get(paper.source.lower(), paper.source) or "Blog").strip()
        if "arxiv" in base.lower():
            return base
        return f"{base} + arXiv"
    if _is_blog_paper(paper):
        return (paper.source_name or paper.source_id or "Blog").strip()
    if paper.source_name and paper.source_name.strip():
        return paper.source_name.strip()
    return _SOURCE_LABELS.get((paper.source or "").lower(), paper.source or "Paper")


def _type_label(item: RadarItem) -> str:
    if item.item_kind == "companion_pair":
        return "Companion"
    if item.item_kind == "blog":
        return "Blog"
    return "Paper"


def _normalize_whitespace(text: str | None) -> str:
    if not text:
        return ""
    return " ".join(text.split())


def _split_sentences(text: str) -> list[str]:
    cleaned = _normalize_whitespace(text)
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", cleaned)
    return [p.strip() for p in parts if p.strip()]


def _trim_words(text: str, max_words: int) -> str:
    cleaned = _normalize_whitespace(text)
    words = cleaned.split()
    if len(words) <= max_words:
        return cleaned
    trimmed = " ".join(words[:max_words]).rstrip(",;:")
    if trimmed and trimmed[-1] not in ".!?":
        trimmed += "..."
    return trimmed


def _trim_title_words(title: str, max_words: int) -> str:
    cleaned = _normalize_whitespace(title)
    words = cleaned.split()
    if len(words) <= max_words:
        return cleaned
    trimmed = " ".join(words[:max_words]).rstrip(",;:.!?")
    return f"{trimmed}..."


def _truncate_zotero_titles_in_delta(delta: str, max_title_words: int) -> str:
    if not delta or max_title_words <= 0:
        return delta

    return re.sub(
        r"(?P<prefix>\[[A-Z0-9]{4,16}\]\s*(?:[:,-]\s*)?)"
        r"(?:(?P<open_q>\*)(?P<title>[^*\n]+)(?P<close_q>\*)"
        r"|(?P<open_u>_)(?P<title_u>[^_\n]+)(?P<close_u>_)"
        r"|(?P<open_d>\")(?P<title_d>[^\"\n]+)(?P<close_d>\")"
        r"|(?P<open_c>“)(?P<title_c>[^”\n]+)(?P<close_c>”))",
        lambda m: (
            f"{m.group('prefix')}"
            f"{m.group('open_q') or m.group('open_u') or m.group('open_d') or m.group('open_c')}"
            f"{_trim_title_words(m.group('title') or m.group('title_u') or m.group('title_d') or m.group('title_c'), max_title_words)}"
            f"{m.group('close_q') or m.group('close_u') or m.group('close_d') or m.group('close_c')}"
        ),
        delta,
    )


def _sanitize_table_cell(text: str) -> str:
    return _normalize_whitespace(text).replace("|", "/")


def _infer_theme(paper: Paper) -> str:
    if paper.theme and paper.theme.strip():
        return _trim_words(paper.theme.strip(), 4)
    title_text = (paper.title or "").strip()
    for theme, pattern in _THEME_PATTERNS:
        if title_text and pattern.search(title_text):
            return theme
    haystack = f"{title_text} {paper.abstract or ''}".strip()
    for theme, pattern in _THEME_PATTERNS:
        if haystack and pattern.search(haystack):
            return theme
    if paper.lane == "tail_rescue":
        return "Tail-Rescue Topic"
    if _is_blog_paper(paper):
        return "Technical Essay"
    return "Core Research"


def _derive_action(paper: Paper, *, is_deep: bool, index: int) -> str:
    if paper.action in VALID_ACTIONS:
        return paper.action
    if is_deep:
        if (
            paper.lane == "core"
            or paper.item_kind == "companion_pair"
            or paper.trust_tier == 1
            or index <= 2
        ):
            return "Deep-Read"
        return "Save-to-Inbox"
    if paper.lane == "tail_rescue" or paper.trust_tier == 1 or paper.item_kind == "companion_pair":
        return "Save-to-Inbox"
    return "Skim"


def _format_zotero_delta(
    paper: Paper,
    *,
    is_quiet_day: bool,
    max_title_words: int | None = None,
) -> str:
    if paper.zotero_delta and paper.zotero_delta.strip():
        delta = _normalize_whitespace(paper.zotero_delta)
        if max_title_words is not None:
            return _truncate_zotero_titles_in_delta(delta, max_title_words)
        return delta
    if paper.zotero_neighbors:
        top = paper.zotero_neighbors[0]
        clean_title = _normalize_whitespace(top.title).replace("*", "")
        if max_title_words is not None:
            clean_title = _trim_title_words(clean_title, max_title_words)
        return f"[{top.key}] *{clean_title}* (sim {top.similarity:.4f})"
    if is_quiet_day:
        return "No close Zotero neighbor."
    return "No close Zotero library neighbor recorded."


def _build_fallback_item(
    paper: Paper,
    *,
    index: int,
    is_deep: bool,
    is_quiet_day: bool,
) -> RadarItem:
    _, companion_url, companion_arxiv_id = _extract_companion_info(paper)
    canon_id = _paper_key(paper)
    source_label = _format_source_label(paper)
    theme = _infer_theme(paper)
    action = _derive_action(paper, is_deep=is_deep, index=index)

    max_field_words = 12 if is_quiet_day else 26
    max_oneline_words = 10 if is_quiet_day else 18

    primary_blurb = _normalize_whitespace(paper.abstract) or _normalize_whitespace(paper.full_text)
    sentences = _split_sentences(primary_blurb)

    if paper.mechanism and paper.mechanism.strip():
        mechanism = _trim_words(paper.mechanism, max_field_words)
    elif sentences:
        mechanism = _trim_words(sentences[0], max_field_words)
    else:
        mechanism = _trim_words(paper.title, max_field_words)

    if paper.evidence_and_caveats and paper.evidence_and_caveats.strip():
        evidence = _trim_words(paper.evidence_and_caveats, max_field_words)
    else:
        evidence_sentence = ""
        evidence_markers = (
            "result",
            "evaluat",
            "benchmark",
            "achiev",
            "outperform",
            "improv",
            "reduc",
            "speedup",
            "limit",
            "caveat",
            "however",
            "demonstrat",
            "show",
        )
        for sent in sentences[1:]:
            lower = sent.lower()
            if any(m in lower for m in evidence_markers):
                evidence_sentence = sent
                break
        if not evidence_sentence and len(sentences) > 1:
            evidence_sentence = sentences[1]
        if evidence_sentence:
            evidence = _trim_words(evidence_sentence, max_field_words)
        elif is_quiet_day:
            evidence = "Verify experimental details in primary source."
        else:
            evidence = "Source summary provides high-level claims only; verify experimental details in primary text."

    zotero_delta = _format_zotero_delta(paper, is_quiet_day=is_quiet_day)

    if sentences:
        one_line = _trim_words(sentences[0], max_oneline_words)
    else:
        one_line = _trim_words(paper.title, max_oneline_words)

    return RadarItem(
        index=index,
        title=_normalize_whitespace(paper.title) or "Untitled",
        url=paper.url,
        canonical_id=canon_id,
        item_kind=paper.item_kind,
        source_label=source_label,
        lane=paper.lane,
        score=paper.score,
        theme=theme,
        action=action,
        pdf_url=paper.pdf_url,
        companion_url=companion_url,
        companion_arxiv_id=companion_arxiv_id,
        published=paper.published,
        authors=list(paper.authors),
        affiliations=list(paper.affiliations) if paper.affiliations is not None else None,
        mechanism=mechanism,
        evidence_and_caveats=evidence,
        zotero_delta=zotero_delta,
        one_line_summary=one_line,
        zotero_neighbors=list(paper.zotero_neighbors),
    )


def _build_fallback_synthesis(items: list[RadarItem], *, is_quiet_day: bool) -> list[str]:
    if not items:
        return []

    bullets: list[str] = []
    themes: list[str] = []
    for item in items:
        if item.theme and item.theme not in themes:
            themes.append(item.theme)
    sources: list[str] = []
    for item in items:
        if item.source_label and item.source_label not in sources:
            sources.append(item.source_label)

    if themes:
        theme_text = ", ".join(themes[:3])
        source_text = ", ".join(sources[:3])
        bullets.append(f"Primary focus spans {theme_text} across {source_text}.")

    if is_quiet_day:
        return bullets[:1]

    companion_items = [i for i in items if i.item_kind == "companion_pair"]
    tail_items = [i for i in items if i.lane == "tail_rescue"]
    if companion_items:
        titles = ", ".join(f"#{i.index} {_trim_words(i.title, 8)}" for i in companion_items[:2])
        bullets.append(f"Companion blog and arXiv coverage merged for {titles}.")
    elif tail_items:
        titles = ", ".join(f"#{i.index} ({i.theme})" for i in tail_items[:2])
        bullets.append(f"Tail-rescue picks widen coverage via {titles}.")

    anchored = next((i for i in items if i.zotero_neighbors), None)
    if anchored is not None:
        top_n = anchored.zotero_neighbors[0]
        bullets.append(
            f"Strongest Zotero overlap links #{anchored.index} to [{top_n.key}] (sim {top_n.similarity:.4f})."
        )

    return bullets[:3]


def _score_sort_key(paper: Paper) -> tuple[bool, float]:
    return (paper.score is not None, paper.score if paper.score is not None else -1.0)


def _dedupe_papers(papers: Sequence[Paper]) -> list[Paper]:
    by_key: dict[str, Paper] = {}
    order: list[str] = []
    for idx, paper in enumerate(papers):
        key = _paper_key(paper) or f"__anon_{idx}"
        existing = by_key.get(key)
        if existing is None:
            by_key[key] = paper
            order.append(key)
        else:
            existing_rank = (existing.item_kind == "companion_pair", *_score_sort_key(existing))
            new_rank = (paper.item_kind == "companion_pair", *_score_sort_key(paper))
            if new_rank > existing_rank:
                by_key[key] = paper
    return [by_key[k] for k in order]


def select_radar_papers(
    ranked: RankedDigest,
    *,
    max_deep_cards: int,
    max_quick_radar: int,
) -> tuple[list[Paper], list[Paper]]:
    deep_cap = max(0, max_deep_cards)
    quick_cap = max(0, max_quick_radar)
    if deep_cap + quick_cap == 0:
        return [], []

    lane_union = [*ranked.core_papers, *ranked.tail_rescues, *ranked.blog_posts]
    raw_pool = lane_union if lane_union else list(ranked.all_ranked)
    if not raw_pool:
        return [], []

    core_keys = {_paper_key(p) for p in ranked.core_papers}
    tail_keys = {_paper_key(p) for p in ranked.tail_rescues}
    blog_keys = {_paper_key(p) for p in ranked.blog_posts}

    merged_pool = merge_companion_items(_dedupe_papers(raw_pool))

    tier1_blogs: list[Paper] = []
    core_pool: list[Paper] = []
    tail_pool: list[Paper] = []
    other_blogs: list[Paper] = []
    remainder_pool: list[Paper] = []

    for p in merged_pool:
        key = _paper_key(p)
        is_blog_or_comp = p.item_kind in ("blog", "companion_pair") or p.source == "blog"
        if is_blog_or_comp and p.trust_tier == 1:
            tier1_blogs.append(p)
        if p.lane == "core" or key in core_keys:
            core_pool.append(p)
        elif p.lane == "tail_rescue" or key in tail_keys:
            tail_pool.append(p)
        elif is_blog_or_comp or key in blog_keys:
            other_blogs.append(p)
        else:
            remainder_pool.append(p)

    tier1_blogs.sort(key=lambda p: (p.item_kind == "companion_pair", *_score_sort_key(p)), reverse=True)
    core_pool.sort(key=_score_sort_key, reverse=True)
    tail_pool.sort(key=_score_sort_key, reverse=True)
    other_blogs.sort(key=lambda p: (-(p.trust_tier or 99), *_score_sort_key(p)), reverse=True)
    remainder_pool.sort(key=_score_sort_key, reverse=True)

    picked_keys: set[str] = set()

    def _take_next(pool: list[Paper]) -> Paper | None:
        for item in pool:
            k = _paper_key(item)
            if k not in picked_keys:
                picked_keys.add(k)
                return item
        return None

    deep_selected: list[Paper] = []
    deep_plan = (core_pool, tier1_blogs, core_pool, tail_pool)
    for pool in deep_plan:
        if len(deep_selected) >= deep_cap:
            break
        nxt = _take_next(pool)
        if nxt is not None:
            deep_selected.append(nxt)

    for pool in (tier1_blogs, core_pool, tail_pool, other_blogs, remainder_pool):
        while len(deep_selected) < deep_cap:
            nxt = _take_next(pool)
            if nxt is None:
                break
            deep_selected.append(nxt)

    quick_selected: list[Paper] = []
    quick_plan = (tier1_blogs, tail_pool, other_blogs, core_pool)
    for pool in quick_plan:
        if len(quick_selected) >= quick_cap:
            break
        nxt = _take_next(pool)
        if nxt is not None:
            quick_selected.append(nxt)

    for pool in (core_pool, other_blogs, tail_pool, tier1_blogs, remainder_pool):
        while len(quick_selected) < quick_cap:
            nxt = _take_next(pool)
            if nxt is None:
                break
            quick_selected.append(nxt)

    return deep_selected, quick_selected


def _count_screened(ranked: RankedDigest) -> tuple[int, int]:
    pool = _dedupe_papers(
        ranked.all_ranked
        if ranked.all_ranked
        else [*ranked.core_papers, *ranked.tail_rescues, *ranked.blog_posts]
    )
    arxiv_count = 0
    blog_count = 0
    for p in pool:
        if p.item_kind == "companion_pair":
            arxiv_count += 1
            blog_count += 1
        elif _is_blog_paper(p):
            blog_count += 1
        else:
            arxiv_count += 1
    return arxiv_count, blog_count


def _collect_companion_pairs(papers: Sequence[Paper]) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for p in papers:
        if p.item_kind != "companion_pair":
            continue
        blog_url, _, bare_aid = _extract_companion_info(p)
        if blog_url and bare_aid:
            key = (canonicalize_url(blog_url), bare_aid)
            if key not in seen:
                seen.add(key)
                pairs.append((blog_url, bare_aid))
    return pairs


def _has_usable_llm(openai_client: Any, llm_params: Mapping[str, Any] | None) -> bool:
    if openai_client is None:
        return False
    if llm_params is None:
        return True
    api_cfg = llm_params.get("api") if hasattr(llm_params, "get") else None
    if api_cfg is not None and hasattr(api_cfg, "get"):
        key = api_cfg.get("key")
        if key is None or (isinstance(key, str) and not key.strip()):
            return False
    return True


def _get_encoding() -> tiktoken.Encoding:
    try:
        return tiktoken.encoding_for_model("gpt-4o")
    except KeyError:
        return tiktoken.get_encoding("cl100k_base")


def _build_synthesis_messages(
    papers: Sequence[Paper],
    *,
    is_quiet_day: bool,
    repair_failures: Sequence[str] | None = None,
) -> list[dict[str, str]]:
    enc = _get_encoding()
    quiet_rule = (
        "This is a QUIET DAY: output at most 1 concise synthesis bullet, and keep every item field <= 14 words so the full brief stays <= 250 readable words."
        if is_quiet_day
        else "Keep Layer 1 triage fields concise (theme 2-4 words, zotero_delta <= 14 words, up to 3 concise synthesis bullets) so Layer 1 stays <= 300 readable words."
    )
    system_content = (
        "You synthesize daily research radar summaries strictly in English as valid JSON. "
        "GROUNDING RULES (STRICTLY ENFORCED):\n"
        "1. Never invent or guess any URL, arXiv ID, Zotero [KEY], or number/metric.\n"
        "2. Only cite numbers and units that appear verbatim with the same unit in that item's supplied primary_text. "
        "Whenever a synthesis bullet mentions an item's metric, explicitly cite its #N index (e.g. #1, #3).\n"
        "3. Cite Zotero neighbors ONLY using the exact supplied format: [KEY] *Exact Neighbor Title* (sim 0.xxxx).\n"
        "4. action must be one of: Deep-Read, Save-to-Inbox, Skim.\n"
        f"5. {quiet_rule}\n"
        "Return ONLY a JSON object with keys 'synthesis_bullets' (list of strings) and 'items' "
        "(list of objects with keys: index, theme, action, mechanism, evidence_and_caveats, zotero_delta, one_line_summary)."
    )

    system_tokens = len(enc.encode(system_content))
    repair_section = ""
    if repair_failures:
        joined = "\n".join(f"- {f}" for f in repair_failures[:10])
        repair_section = (
            "\nPREVIOUS DRAFT FAILED GROUNDING CHECKS. Fix every issue below and remove any ungrounded claims:\n"
            f"{joined}\n\n"
        )

    header = f"{repair_section}Synthesize these {len(papers)} selected items:\n\n"
    overhead_tokens = system_tokens + len(enc.encode(header)) + 120
    remaining_tokens = max(500, _PROMPT_TOKEN_LIMIT - overhead_tokens)
    per_item_budget = max(120, remaining_tokens // max(1, len(papers)))

    item_blocks: list[str] = []
    for idx, p in enumerate(papers, start=1):
        neighbors_payload = [
            {"key": n.key, "title": n.title, "similarity": round(float(n.similarity), 4)}
            for n in p.zotero_neighbors[:2]
        ]
        raw_primary = "\n".join(
            part for part in (p.abstract or "", p.full_text or "") if part and part.strip()
        )
        meta_prefix = (
            f"Item {idx}:\n"
            f"- title: {p.title}\n"
            f"- kind: {p.item_kind} | source: {_format_source_label(p)} | lane: {p.lane} | tier: {p.trust_tier}\n"
            f"- url: {p.url}\n"
            f"- companion_url: {p.companion_url or 'none'}\n"
            f"- zotero_neighbors: {json.dumps(neighbors_payload, ensure_ascii=False)}\n"
            f"- primary_text: "
        )
        prefix_tokens = len(enc.encode(meta_prefix))
        text_budget = max(40, per_item_budget - prefix_tokens)
        primary_tokens = enc.encode(raw_primary)[:text_budget]
        truncated_primary = enc.decode(primary_tokens)
        item_blocks.append(f"{meta_prefix}{truncated_primary}\n")

    user_content = header + "\n".join(item_blocks)
    user_budget = max(256, _PROMPT_TOKEN_LIMIT - system_tokens)
    user_tokens = enc.encode(user_content)
    if len(user_tokens) > user_budget:
        user_content = enc.decode(user_tokens[:user_budget])

    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
    ]


@retry(
    retry=retry_if_exception(_is_retryable_llm_error),
    wait=wait_exponential(multiplier=1, min=4, max=30),
    stop=stop_after_attempt(3),
    reraise=True,
)
def _call_radar_llm(
    openai_client: Any,
    llm_params: dict[str, Any],
    messages: list[dict[str, str]],
) -> str:
    return _request_llm(openai_client, llm_params, messages)


def _parse_llm_json(raw_response: str) -> dict[str, Any]:
    if not raw_response or not isinstance(raw_response, str):
        raise ValueError("Empty LLM response")
    cleaned = raw_response.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("LLM synthesis response must be a JSON object")
    return parsed


def _apply_llm_payload(
    fallback_digest: RadarDigest,
    payload: Mapping[str, Any],
    *,
    is_quiet_day: bool,
) -> RadarDigest:
    raw_items = payload.get("items")
    by_index: dict[int, Mapping[str, Any]] = {}
    if isinstance(raw_items, list):
        for entry in raw_items:
            if isinstance(entry, Mapping):
                idx = entry.get("index")
                if isinstance(idx, int):
                    by_index[idx] = entry

    def _merge_item(base: RadarItem) -> RadarItem:
        llm_item = by_index.get(base.index)
        if llm_item is None:
            return base
        theme = _normalize_whitespace(str(llm_item.get("theme") or "")) or base.theme
        action_raw = _normalize_whitespace(str(llm_item.get("action") or ""))
        action = action_raw if action_raw in VALID_ACTIONS else base.action
        mechanism = _normalize_whitespace(str(llm_item.get("mechanism") or "")) or base.mechanism
        evidence = _normalize_whitespace(str(llm_item.get("evidence_and_caveats") or "")) or base.evidence_and_caveats
        zotero_delta = _normalize_whitespace(str(llm_item.get("zotero_delta") or "")) or base.zotero_delta
        one_line = _normalize_whitespace(str(llm_item.get("one_line_summary") or "")) or base.one_line_summary
        return replace(
            base,
            theme=_trim_words(theme, 5),
            action=action,
            mechanism=mechanism,
            evidence_and_caveats=evidence,
            zotero_delta=zotero_delta,
            one_line_summary=one_line,
        )

    new_deep = [_merge_item(item) for item in fallback_digest.deep_cards]
    new_quick = [_merge_item(item) for item in fallback_digest.quick_radar]
    new_all = [*new_deep, *new_quick]

    max_bullets = 2 if is_quiet_day else 3
    raw_bullets = payload.get("synthesis_bullets")
    bullets: list[str] = []
    if isinstance(raw_bullets, list):
        for b in raw_bullets:
            text = _normalize_whitespace(str(b or ""))
            if text:
                bullets.append(text)
    if not bullets:
        bullets = list(fallback_digest.synthesis_bullets)
    bullets = bullets[:max_bullets]

    return replace(
        fallback_digest,
        synthesis_bullets=bullets,
        deep_cards=new_deep,
        quick_radar=new_quick,
        all_items=new_all,
    )


def _neighbors_by_key(papers: Sequence[Paper]) -> dict[str, ZoteroNeighbor]:
    mapping: dict[str, ZoteroNeighbor] = {}
    for p in papers:
        for n in p.zotero_neighbors:
            if n.key and n.key not in mapping:
                mapping[n.key] = n
    return mapping


def _build_deterministic_digest(
    deep_papers: list[Paper],
    quick_papers: list[Paper],
    *,
    date_str: str,
    total_arxiv_screened: int,
    total_blogs_screened: int,
    is_quiet_day: bool,
    has_failures: bool = False,
) -> RadarDigest:
    deep_cards = [
        _build_fallback_item(p, index=i, is_deep=True, is_quiet_day=is_quiet_day)
        for i, p in enumerate(deep_papers, start=1)
    ]
    quick_radar = [
        _build_fallback_item(p, index=len(deep_cards) + i, is_deep=False, is_quiet_day=is_quiet_day)
        for i, p in enumerate(quick_papers, start=1)
    ]
    all_items = [*deep_cards, *quick_radar]
    synthesis_bullets = _build_fallback_synthesis(all_items, is_quiet_day=is_quiet_day)
    companion_pairs = _collect_companion_pairs([*deep_papers, *quick_papers])
    return RadarDigest(
        date=date_str,
        total_arxiv_screened=total_arxiv_screened,
        total_blogs_screened=total_blogs_screened,
        is_quiet_day=is_quiet_day,
        synthesis_bullets=synthesis_bullets,
        deep_cards=deep_cards,
        quick_radar=quick_radar,
        all_items=all_items,
        companion_pairs=companion_pairs,
        has_failures=has_failures,
    )


def build_radar_digest(
    ranked: RankedDigest,
    *,
    openai_client: Any = None,
    llm_params: dict | None = None,
    date_str: str | None = None,
    total_arxiv_screened: int | None = None,
    total_blogs_screened: int | None = None,
    max_deep_cards: int = 4,
    max_quick_radar: int = 4,
    quiet_day_max_items: int = 2,
) -> RadarDigest:
    """Select top items across all 3 lanes and synthesize a grounded Prototype C RadarDigest."""
    resolved_date = date_str or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    inferred_arxiv, inferred_blogs = _count_screened(ranked)
    arxiv_screened = inferred_arxiv if total_arxiv_screened is None else total_arxiv_screened
    blogs_screened = inferred_blogs if total_blogs_screened is None else total_blogs_screened

    deep_papers, quick_papers = select_radar_papers(
        ranked,
        max_deep_cards=max_deep_cards,
        max_quick_radar=max_quick_radar,
    )
    selected_papers = [*deep_papers, *quick_papers]
    is_quiet_day = 0 < len(selected_papers) <= quiet_day_max_items

    fallback_digest = _build_deterministic_digest(
        deep_papers,
        quick_papers,
        date_str=resolved_date,
        total_arxiv_screened=arxiv_screened,
        total_blogs_screened=blogs_screened,
        is_quiet_day=is_quiet_day,
        has_failures=False,
    )

    if not selected_papers or not _has_usable_llm(openai_client, llm_params):
        return fallback_digest

    params_dict: dict[str, Any] = dict(llm_params) if llm_params is not None else {}
    zotero_map = _neighbors_by_key(selected_papers)

    try:
        messages = _build_synthesis_messages(selected_papers, is_quiet_day=is_quiet_day)
        raw = _call_radar_llm(openai_client, params_dict, messages)
        payload = _parse_llm_json(raw)
        candidate = _apply_llm_payload(fallback_digest, payload, is_quiet_day=is_quiet_day)
    except Exception as exc:
        logger.warning(f"Radar LLM synthesis failed, falling back to deterministic summary: {exc}")
        return replace(fallback_digest, has_failures=True)

    candidate_md = render_radar_markdown(candidate)
    report = verify_radar_grounding(
        candidate_md,
        selected_papers,
        zotero_by_key=zotero_map,
        companion_pairs=candidate.companion_pairs,
        is_quiet_day=is_quiet_day,
        total_arxiv_screened=arxiv_screened,
        total_blogs_screened=blogs_screened,
    )
    if report.passed:
        return candidate

    logger.warning(
        f"Radar LLM synthesis failed grounding ({len(report.failures)} issues); retrying once with feedback: {report.failures}"
    )

    try:
        repair_messages = _build_synthesis_messages(
            selected_papers,
            is_quiet_day=is_quiet_day,
            repair_failures=report.failures,
        )
        repaired_raw = _call_radar_llm(openai_client, params_dict, repair_messages)
        repaired_payload = _parse_llm_json(repaired_raw)
        repaired_candidate = _apply_llm_payload(fallback_digest, repaired_payload, is_quiet_day=is_quiet_day)
        repaired_md = render_radar_markdown(repaired_candidate)
        repaired_report = verify_radar_grounding(
            repaired_md,
            selected_papers,
            zotero_by_key=zotero_map,
            companion_pairs=repaired_candidate.companion_pairs,
            is_quiet_day=is_quiet_day,
            total_arxiv_screened=arxiv_screened,
            total_blogs_screened=blogs_screened,
        )
        if repaired_report.passed:
            return repaired_candidate
        logger.warning(
            f"Radar LLM repair still failed grounding ({len(repaired_report.failures)} issues); falling back cleanly: {repaired_report.failures}"
        )
    except Exception as exc:
        logger.warning(f"Radar LLM grounding repair call failed: {exc}")

    return replace(fallback_digest, has_failures=True)


def _item_link_markdown(item: RadarItem, *, max_title_words: int | None = None) -> str:
    title = _sanitize_table_cell(item.title)
    if max_title_words is not None:
        title = _trim_words(title, max_title_words)
    base = f"[{title}]({item.url})"
    if item.companion_url:
        label = f"arXiv:{item.companion_arxiv_id}" if item.companion_arxiv_id else "arXiv"
        base = f"{base} ([{label}]({item.companion_url}))"
    return base


def render_radar_markdown(digest: RadarDigest) -> str:
    """Render Prototype C Action-First Tiered Radar in English Markdown."""
    lines: list[str] = []

    if digest.is_quiet_day:
        lines.append(f"# Daily Research Brief — Quiet Day ({digest.date})")
        lines.append("")
        lines.append(
            f"Quiet day: screened {digest.total_arxiv_screened} arXiv papers and "
            f"{digest.total_blogs_screened} blog posts; {len(digest.all_items)} surfaced."
        )
    else:
        lines.append(f"# Daily Research Radar — {digest.date}")
        lines.append("")
        lines.append(
            f"Screened {digest.total_arxiv_screened} arXiv papers and "
            f"{digest.total_blogs_screened} blog posts."
        )

    if not digest.all_items:
        lines.append("")
        lines.append("No high-signal items surfaced today.")
        return "\n".join(lines) + "\n"

    lines.append("")
    lines.append("## Layer 1 — Triage Table")
    lines.append("")
    lines.append("| # | Item | Type | Theme | Delta vs. Zotero [KEY] | Action |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    table_title_cap = 8 if (digest.is_quiet_day or len(digest.all_items) >= 5) else None
    for item in digest.all_items:
        item_cell = _item_link_markdown(item, max_title_words=table_title_cap)
        type_cell = _type_label(item)
        theme_cell = _sanitize_table_cell(item.theme)
        delta_cell = _sanitize_table_cell(_truncate_zotero_titles_in_delta(item.zotero_delta, 8))
        action_cell = _sanitize_table_cell(item.action)
        lines.append(
            f"| {item.index} | {item_cell} | {type_cell} | {theme_cell} | {delta_cell} | {action_cell} |"
        )

    if digest.synthesis_bullets:
        lines.append("")
        lines.append("**Cross-Source Synthesis:**")
        for bullet in digest.synthesis_bullets[:3]:
            lines.append(f"- {_normalize_whitespace(bullet)}")

    if digest.deep_cards:
        lines.append("")
        lines.append("## Layer 2 — Deep-Read Cards")
        for item in digest.deep_cards:
            lines.append("")
            lines.append(f"### {item.index}. [{item.title}]({item.url})")
            meta_parts = [
                f"**Source:** {item.source_label}",
                f"**Action:** {item.action}",
            ]
            if not digest.is_quiet_day:
                meta_parts.insert(1, f"**Lane:** {item.lane}")
            links: list[str] = []
            if item.companion_url:
                comp_label = f"Companion arXiv:{item.companion_arxiv_id}" if item.companion_arxiv_id else "Companion arXiv"
                links.append(f"[{comp_label}]({item.companion_url})")
            if item.pdf_url:
                links.append(f"[PDF]({item.pdf_url})")
            if links:
                meta_parts.append("**Links:** " + " · ".join(links))
            lines.append("- " + " | ".join(meta_parts))
            lines.append(f"- **Mechanism:** {_normalize_whitespace(item.mechanism)}")
            lines.append(f"- **Verified Evidence & Caveats:** {_normalize_whitespace(item.evidence_and_caveats)}")
            lines.append(f"- **Zotero Delta:** {_normalize_whitespace(item.zotero_delta)}")

    if digest.quick_radar:
        lines.append("")
        lines.append("## Quick Radar")
        lines.append("")
        for item in digest.quick_radar:
            link_md = _item_link_markdown(item)
            summary = _normalize_whitespace(item.one_line_summary)
            delta = _normalize_whitespace(item.zotero_delta)
            lines.append(
                f"- **{item.index}. {link_md}** ({item.source_label} · {item.theme} · {item.action}): "
                f"{summary} {delta}"
            )

    lines.append("")
    lines.append("---")
    lines.append(
        "*Reply with item numbers to save to Zotero `Inbox/Daily-Digest`, e.g. `1, 2, 4`, `all`, or `none`.*"
    )
    return "\n".join(lines) + "\n"


_LAYER2_SPLIT_RE = re.compile(
    r"^##\s+(?:Layer\s*2\b|Deep-Read\b|Quick\s+Radar\b)",
    flags=re.IGNORECASE | re.MULTILINE,
)
_MD_LINK_RE = re.compile(r"\[([^\]]*)\]\((https?://[^)\s]+)\)")
_ANGLE_URL_RE = re.compile(r"<(https?://[^>\s]+)>")
_BARE_URL_RE = re.compile(r"https?://[^\s)\]><\"']+")
_BARE_ARXIV_RE = re.compile(
    r"(?<![A-Za-z0-9./-])((?:0[7-9]|[123]\d)(?:0[1-9]|1[0-2])\.\d{4,5})(?:v\d+)?(?![A-Za-z0-9.])"
)
_ZOTERO_KEY_RE = re.compile(r"\[([A-Z0-9]{4,16})\](?!\()")
_AFTER_KEY_TITLE_RE = re.compile(
    r"^\s*(?:[:,-]\s*)?(?:\*([^*\n]+)\*|_([^_\n]+)_|\"([^\"\n]+)\"|“([^”\n]+)”)"
)
_AFTER_KEY_SIM_RE = re.compile(
    r"\(\s*sim(?:ilarity)?\s*[:=]?\s*(0?\.\d+|1(?:\.0+)?)\s*\)",
    flags=re.IGNORECASE,
)

_UNIT_FAMILIES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "percent": (("%",), ("%", "percent", "percentage", "pct")),
    "multiplier": (("x", "×"), ("times", "fold", "speedup", "faster", "slower")),
    "db": ((), ("db", "decibel", "decibels")),
    "ms": ((), ("ms", "millisecond", "milliseconds", "msec")),
    "sec": (("s",), ("sec", "secs", "second", "seconds")),
    "min": ((), ("min", "mins", "minute", "minutes")),
    "hour": (("h",), ("hr", "hrs", "hour", "hours")),
    "gb": ((), ("gb", "gib", "gigabyte", "gigabytes")),
    "mb": ((), ("mb", "mib", "megabyte", "megabytes")),
    "kb": ((), ("kb", "kib", "kilobyte", "kilobytes")),
    "tb": ((), ("tb", "tib", "terabyte", "terabytes")),
    "steps": ((), ("step", "steps", "nfe", "iteration", "iterations", "iter", "iters")),
    "tokens": ((), ("token", "tokens", "tok", "tok/s", "tokens/s")),
    "points": ((), ("point", "points", "pt", "pts", "pp")),
    "params_b": (("b",), ("billion", "params", "parameters", "parameter")),
    "params_m": (("m",), ("million", "params", "parameters", "parameter")),
    "params_k": (("k",), ("thousand",)),
    "fid": ((), ("fid",)),
    "psnr": ((), ("psnr",)),
    "ssim": ((), ("ssim",)),
    "lpips": ((), ("lpips",)),
    "fps": ((), ("fps", "frames/s", "frames per second")),
    "epochs": ((), ("epoch", "epochs")),
    "layers": ((), ("layer", "layers")),
    "gpus": ((), ("gpu", "gpus")),
}

_SUFFIX_TO_FAMILY: dict[str, str] = {
    "%": "percent",
    "percent": "percent",
    "percentage": "percent",
    "pct": "percent",
    "x": "multiplier",
    "×": "multiplier",
    "times": "multiplier",
    "fold": "multiplier",
    "db": "db",
    "decibel": "db",
    "decibels": "db",
    "ms": "ms",
    "msec": "ms",
    "millisecond": "ms",
    "milliseconds": "ms",
    "s": "sec",
    "sec": "sec",
    "secs": "sec",
    "second": "sec",
    "seconds": "sec",
    "min": "min",
    "mins": "min",
    "minute": "min",
    "minutes": "min",
    "hr": "hour",
    "hrs": "hour",
    "hour": "hour",
    "hours": "hour",
    "gb": "gb",
    "gib": "gb",
    "gigabyte": "gb",
    "gigabytes": "gb",
    "mb": "mb",
    "mib": "mb",
    "megabyte": "mb",
    "megabytes": "mb",
    "kb": "kb",
    "kib": "kb",
    "tb": "tb",
    "tib": "tb",
    "step": "steps",
    "steps": "steps",
    "nfe": "steps",
    "token": "tokens",
    "tokens": "tokens",
    "tok/s": "tokens",
    "tokens/s": "tokens",
    "point": "points",
    "points": "points",
    "pt": "points",
    "pts": "points",
    "pp": "points",
    "b": "params_b",
    "billion": "params_b",
    "m": "params_m",
    "million": "params_m",
    "k": "params_k",
    "fps": "fps",
    "epoch": "epochs",
    "epochs": "epochs",
    "layer": "layers",
    "layers": "layers",
    "gpu": "gpus",
    "gpus": "gpus",
    "fid": "fid",
    "psnr": "psnr",
    "ssim": "ssim",
    "lpips": "lpips",
}

_METRIC_PREFIX_RE = r"(?:FID|PSNR|SSIM|LPIPS)"
_NUM_CORE_RE = r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
_ATTACHED_UNIT_RE = (
    r"(?:%|×|(?:[xX]|[BMK]|dB|ms|msec|GB|GiB|MB|MiB|KB|KiB|TB|TiB|fps|s)(?![A-Za-z0-9]))"
)
_SPACED_UNIT_RE = (
    r"(?:%|×|dB|decibels?|ms|msec|milliseconds?|seconds?|secs?|steps?|NFE|"
    r"minutes?|mins?|hours?|hrs?|GB|GiB|gigabytes?|MB|MiB|megabytes?|KB|KiB|TB|TiB|"
    r"tokens?/s|tok/s|tokens?|points?|pts?|pp|billion|million|fps|epochs?|layers?|GPUs?|times|fold|s(?![A-Za-z0-9]))"
)

_QUANT_CLAIM_RE = re.compile(
    rf"(?:"
    rf"(?P<metric_prefix>\b{_METRIC_PREFIX_RE}\b)\s*(?:of\s+|[:=]\s*)?[+-]?(?P<m_num>{_NUM_CORE_RE})(?:[\s-]*(?P<m_unit>{_SPACED_UNIT_RE})(?![A-Za-z0-9]))?"
    rf"|(?<![A-Za-z0-9./-])(?<![A-Za-z]-)[+-]?(?P<u_num>{_NUM_CORE_RE})(?:(?P<a_unit>{_ATTACHED_UNIT_RE})|[\s-]+(?P<s_unit>{_SPACED_UNIT_RE})(?![A-Za-z0-9]))"
    rf"|(?<![A-Za-z0-9./-])(?<![A-Za-z]-)[+-]?(?P<b_num>\d{{1,3}}(?:,\d{{3}})+(?:\.\d+)?|\d+\.\d+|\d{{2,}})(?![A-Za-z0-9.,])"
    rf")",
    flags=re.IGNORECASE,
)

_ISO_DATE_RE = re.compile(r"\b(?:19|20)\d{2}[-/](?:0?[1-9]|1[0-2])[-/](?:0?[1-9]|[12]\d|3[01])\b")
_WRITTEN_DATE_RE = re.compile(
    r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}(?:,\s*(?:19|20)\d{2})?\b",
    flags=re.IGNORECASE,
)
_STRUCTURAL_NUM_RE = re.compile(
    r"\b(?:Layer|Tier)\s*[-]?\s*\d+\b|#\d+\b",
    flags=re.IGNORECASE,
)


@dataclass
class _ZoteroEntry:
    key: str
    title: str
    url: str
    doi: str
    arxiv_id: str | None
    similarities: set[float]


@dataclass
class _QuantClaim:
    raw: str
    number: str
    unit_families: tuple[str, ...]


def _extract_zotero_lookup(
    snapshot_items: Sequence[Paper],
    zotero_by_key: Mapping[str, Any] | None,
) -> tuple[dict[str, _ZoteroEntry], dict[str, dict[str, set[float]]]]:
    lookup: dict[str, _ZoteroEntry] = {}
    per_item_sims: dict[str, dict[str, set[float]]] = {}

    if zotero_by_key is not None:
        for raw_key, raw_val in zotero_by_key.items():
            key = str(raw_key).strip()
            if not key:
                continue
            if isinstance(raw_val, Mapping):
                title = str(raw_val.get("title") or "")
                url = str(raw_val.get("url") or "")
                doi = str(raw_val.get("doi") or "")
                arxiv_raw = raw_val.get("arxiv_id")
                sim = raw_val.get("similarity")
            else:
                title = str(getattr(raw_val, "title", "") or "")
                url = str(getattr(raw_val, "url", "") or "")
                doi = str(getattr(raw_val, "doi", "") or "")
                arxiv_raw = getattr(raw_val, "arxiv_id", None)
                sim = getattr(raw_val, "similarity", None)
            aid = (
                extract_arxiv_id(str(arxiv_raw)) if arxiv_raw else None
            ) or extract_arxiv_id(url) or extract_arxiv_id(doi)
            sims: set[float] = set()
            if isinstance(sim, (int, float)):
                sims.add(float(sim))
            lookup[key] = _ZoteroEntry(
                key=key,
                title=title,
                url=url,
                doi=doi,
                arxiv_id=aid,
                similarities=sims,
            )

    for item in snapshot_items:
        ikey = _paper_key(item)
        item_sim_map = per_item_sims.setdefault(ikey, {})
        for n in item.zotero_neighbors:
            if not n.key:
                continue
            item_sim_map.setdefault(n.key, set()).add(float(n.similarity))
            if n.key in lookup:
                lookup[n.key].similarities.add(float(n.similarity))
                if not lookup[n.key].title and n.title:
                    lookup[n.key].title = n.title
            elif zotero_by_key is None:
                lookup[n.key] = _ZoteroEntry(
                    key=n.key,
                    title=n.title,
                    url="",
                    doi="",
                    arxiv_id=None,
                    similarities={float(n.similarity)},
                )

    return lookup, per_item_sims


def _count_readable_words(text: str) -> int:
    cleaned = _MD_LINK_RE.sub(r"\1", text)
    cleaned = _ANGLE_URL_RE.sub(" ", cleaned)
    cleaned = _BARE_URL_RE.sub(" ", cleaned)
    cleaned = re.sub(r"[#*_`|~>]+", " ", cleaned)
    words = re.findall(r"[A-Za-z0-9]+(?:[-'.][A-Za-z0-9]+)*", cleaned)
    return len(words)


def _extract_urls(markdown: str) -> list[str]:
    urls: list[str] = []
    seen: set[str] = set()

    def _add(raw_url: str) -> None:
        cleaned = raw_url.strip().rstrip(".,;:!?")
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            urls.append(cleaned)

    for m in _MD_LINK_RE.finditer(markdown):
        _add(m.group(2))
    for m in _ANGLE_URL_RE.finditer(markdown):
        _add(m.group(1))
    stripped = _MD_LINK_RE.sub(r"\1", markdown)
    stripped = _ANGLE_URL_RE.sub(" ", stripped)
    for m in _BARE_URL_RE.finditer(stripped):
        _add(m.group(0))
    return urls


def _extract_all_arxiv_ids(markdown: str) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []

    def _add(aid: str | None) -> None:
        if aid and aid not in seen:
            seen.add(aid)
            ordered.append(aid)

    for aid in extract_linked_arxiv_ids(markdown):
        _add(aid)
    for m in _BARE_ARXIV_RE.finditer(markdown):
        _add(m.group(1).lower())
    return ordered


def _item_primary_source_text(item: Paper) -> str:
    parts = [item.title or "", item.abstract or "", item.full_text or ""]
    if item.companion_title:
        parts.append(item.companion_title)
    return "\n".join(p for p in parts if p)


def _discover_companion_pairs(snapshot_items: Sequence[Paper]) -> list[tuple[str, str]]:
    pairs = _collect_companion_pairs(snapshot_items)
    seen = {(canonicalize_url(u), aid) for u, aid in pairs}

    arxiv_ids_present: set[str] = set()
    for item in snapshot_items:
        if item.item_kind != "companion_pair" and not _is_blog_paper(item):
            for cand in (item.canonical_id, item.url, item.pdf_url, item.doi):
                aid = extract_arxiv_id(cand)
                if aid:
                    arxiv_ids_present.add(aid)
                    break

    for item in snapshot_items:
        if not _is_blog_paper(item) or item.item_kind == "companion_pair":
            continue
        refs: list[str] = []
        for raw in item.linked_arxiv_ids:
            aid = extract_arxiv_id(raw)
            if aid:
                refs.append(aid)
        refs.extend(extract_linked_arxiv_ids(item.full_text))
        refs.extend(extract_linked_arxiv_ids(item.abstract))
        for aid in refs:
            if aid in arxiv_ids_present and item.url:
                key = (canonicalize_url(item.url), aid)
                if key not in seen:
                    seen.add(key)
                    pairs.append((item.url, aid))
                break
    return pairs


def _mask_verified_zotero_citations(
    text: str,
    zotero_lookup: Mapping[str, _ZoteroEntry],
) -> str:
    chars = list(text)
    for m in _ZOTERO_KEY_RE.finditer(text):
        key = m.group(1)
        if not any(ch.isalpha() for ch in key) and key not in zotero_lookup:
            continue
        span_end = m.end()
        tail = text[span_end:]
        title_match = _AFTER_KEY_TITLE_RE.match(tail)
        if title_match:
            span_end += title_match.end()
        for idx in range(m.start(), min(span_end, len(chars))):
            chars[idx] = " "
    return "".join(chars)


def _strip_structural_tokens(text: str, zotero_lookup: Mapping[str, _ZoteroEntry]) -> str:
    cleaned = _MD_LINK_RE.sub(r"\1", text)
    cleaned = _ANGLE_URL_RE.sub(" ", cleaned)
    cleaned = _BARE_URL_RE.sub(" ", cleaned)
    cleaned = _mask_verified_zotero_citations(cleaned, zotero_lookup)
    cleaned = _AFTER_KEY_SIM_RE.sub(" ", cleaned)
    cleaned = re.sub(
        r"\barxiv:\s*(?:\d{4}\.\d{4,5}|[a-z]+(?:-[a-z]+)*(?:\.[a-z-]+)?/\d{7})(?:v\d+)?",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = _BARE_ARXIV_RE.sub(" ", cleaned)
    cleaned = _ISO_DATE_RE.sub(" ", cleaned)
    cleaned = _WRITTEN_DATE_RE.sub(" ", cleaned)
    cleaned = _STRUCTURAL_NUM_RE.sub(" ", cleaned)
    return cleaned


def _extract_quant_claims(text: str, zotero_lookup: Mapping[str, _ZoteroEntry]) -> list[_QuantClaim]:
    cleaned = _strip_structural_tokens(text, zotero_lookup)
    claims: list[_QuantClaim] = []
    for m in _QUANT_CLAIM_RE.finditer(cleaned):
        if m.group("metric_prefix"):
            num = m.group("m_num")
            families: list[str] = []
            pref_fam = _SUFFIX_TO_FAMILY.get(m.group("metric_prefix").lower())
            if pref_fam:
                families.append(pref_fam)
            m_unit = m.group("m_unit")
            if m_unit:
                u_fam = _SUFFIX_TO_FAMILY.get(m_unit.lower())
                if u_fam and u_fam not in families:
                    families.append(u_fam)
            claims.append(_QuantClaim(raw=m.group(0).strip(), number=num, unit_families=tuple(families)))
        elif m.group("u_num"):
            num = m.group("u_num")
            unit_tok = (m.group("a_unit") or m.group("s_unit") or "").lower()
            fam = _SUFFIX_TO_FAMILY.get(unit_tok)
            families = [fam] if fam else []
            claims.append(_QuantClaim(raw=m.group(0).strip(), number=num, unit_families=tuple(families)))
        elif m.group("b_num"):
            num = m.group("b_num")
            if re.fullmatch(r"(?:19|20)\d{2}", num):
                continue
            claims.append(_QuantClaim(raw=m.group(0).strip(), number=num, unit_families=()))
    return claims


def _number_variants_regex(number: str) -> re.Pattern[str]:
    plain = number.replace(",", "")
    variants = {re.escape(number), re.escape(plain)}
    if "." not in plain and len(plain) >= 4 and plain.isdigit():
        variants.add(re.escape(f"{int(plain):,}"))
    inner = "|".join(sorted(variants, key=len, reverse=True))
    return re.compile(rf"(?<!\d)(?<!\d\.)(?<!\d,)(?:{inner})(?!\d|\.\d|,\d{{3}})")


def _unit_present_near_match(source_text: str, match: re.Match[str], family: str) -> bool:
    attached_tokens, word_aliases = _UNIT_FAMILIES.get(family, ((), ()))

    after = source_text[match.end() : match.end() + 4]
    after_stripped = after.lstrip(" -")
    for tok in attached_tokens:
        if tok == "%":
            if after.startswith("%") or after_stripped.startswith("%"):
                return True
        elif after_stripped.lower().startswith(tok):
            rest = after_stripped[len(tok) :]
            if not rest or not rest[0].isalnum():
                return True

    win_start = max(0, match.start() - _UNIT_PROXIMITY_WINDOW)
    win_end = min(len(source_text), match.end() + _UNIT_PROXIMITY_WINDOW)
    window = source_text[win_start:win_end].lower()

    for alias in word_aliases:
        if alias == "%":
            if "%" in window:
                return True
        elif "/" in alias:
            if alias in window:
                return True
        else:
            if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", window):
                return True
    return False


def _verify_quant_claim_in_sources(claim: _QuantClaim, source_texts: Sequence[str]) -> tuple[bool, str]:
    num_re = _number_variants_regex(claim.number)
    saw_number = False
    for src in source_texts:
        if not src:
            continue
        for match in num_re.finditer(src):
            saw_number = True
            if not claim.unit_families:
                return True, ""
            if all(_unit_present_near_match(src, match, fam) for fam in claim.unit_families):
                return True, ""
    if not saw_number:
        return False, f"number {claim.number!r} not found in primary source text"
    return (
        False,
        f"unit/metric {claim.unit_families} not found within ±{_UNIT_PROXIMITY_WINDOW} chars of {claim.number!r}",
    )


_HORIZONTAL_RULE_RE = re.compile(r"^-{3,}$")
_SAVE_PROMPT_LINE_RE = re.compile(
    r"^\s*(?:>\s*)?[*_]?Reply with item numbers to save to Zotero\s+"
    r"`?[A-Za-z0-9_/-]+`?"
    r"(?:,\s*e\.g\.|\s*\(e\.g\.)\s+"
    r"[`0-9,\s|a-zA-Z=-]+?\)?\.?[*_]?\s*$",
    flags=re.IGNORECASE,
)
_SCREENED_HEADER_RE = re.compile(
    r"^(?:Quiet day:\s*)?Screened\s+(\d+)\s+arXiv\s+papers?\s+and\s+(\d+)\s+blog\s+posts?\b",
    flags=re.IGNORECASE,
)
_ITEM_REF_INDEX_RE = re.compile(r"(?<![A-Za-z0-9])#(\d+)\b")


def _extract_non_boilerplate_trailing(text: str) -> list[str]:
    trailing: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _HORIZONTAL_RULE_RE.fullmatch(line):
            continue
        if _SAVE_PROMPT_LINE_RE.match(line):
            continue
        trailing.append(line)
    return trailing


def _segment_markdown_entries(
    markdown: str,
) -> tuple[list[str], list[str], list[str], list[str], list[str]]:
    split_match = _LAYER2_SPLIT_RE.search(markdown)
    if split_match:
        layer1_text = markdown[: split_match.start()]
        layer2_text = markdown[split_match.start() :]
    else:
        layer1_text = markdown
        layer2_text = ""

    table_rows: list[str] = []
    other_layer1: list[str] = []
    for raw_line in layer1_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            continue
        if re.match(r"^(?:Quiet day:\s*)?Screened\s+\d+", line, flags=re.IGNORECASE):
            continue
        if _HORIZONTAL_RULE_RE.fullmatch(line) or _SAVE_PROMPT_LINE_RE.match(line):
            continue
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if not cells:
                continue
            if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                continue
            if cells[0] == "#" or cells[0].lower() == "item":
                continue
            table_rows.append(line)
        else:
            other_layer1.append(line)

    layer2_cards: list[str] = []
    quick_bullets: list[str] = []
    trailing_segments: list[str] = []

    if layer2_text:
        quick_match = re.search(r"^##\s+Quick\s+Radar\b", layer2_text, flags=re.IGNORECASE | re.MULTILINE)
        cards_section = layer2_text[: quick_match.start()] if quick_match else layer2_text
        quick_section = layer2_text[quick_match.start() :] if quick_match else ""

        card_starts = [m.start() for m in re.finditer(r"^###\s+", cards_section, flags=re.MULTILINE)]
        if card_starts:
            preamble = cards_section[: card_starts[0]]
            for raw_line in preamble.splitlines():
                line = raw_line.strip()
                if not line or line.startswith("##") or _HORIZONTAL_RULE_RE.fullmatch(line) or _SAVE_PROMPT_LINE_RE.match(line):
                    continue
                trailing_segments.append(line)
            for i, start in enumerate(card_starts):
                end = card_starts[i + 1] if i + 1 < len(card_starts) else len(cards_section)
                block = cards_section[start:end]
                parts = re.split(r"\n-{3,}\s*(?:\n|$)", block, maxsplit=1)
                main_block = parts[0].strip()
                if main_block:
                    layer2_cards.append(main_block)
                if len(parts) > 1:
                    trailing_segments.extend(_extract_non_boilerplate_trailing(parts[1]))
        else:
            parts = re.split(r"\n-{3,}\s*(?:\n|$)", cards_section, maxsplit=1)
            body_lines = [
                ln.strip()
                for ln in parts[0].splitlines()
                if ln.strip()
                and not ln.strip().startswith("##")
                and not _HORIZONTAL_RULE_RE.fullmatch(ln.strip())
                and not _SAVE_PROMPT_LINE_RE.match(ln.strip())
            ]
            if body_lines:
                layer2_cards.append("\n".join(body_lines))
            if len(parts) > 1:
                trailing_segments.extend(_extract_non_boilerplate_trailing(parts[1]))

        if quick_section:
            parts = re.split(r"\n-{3,}\s*(?:\n|$)", quick_section, maxsplit=1)
            for raw_line in parts[0].splitlines():
                line = raw_line.strip()
                if (
                    not line
                    or line.startswith("##")
                    or _HORIZONTAL_RULE_RE.fullmatch(line)
                    or _SAVE_PROMPT_LINE_RE.match(line)
                ):
                    continue
                if line.startswith(("- ", "* ")) or re.match(r"^\d+\.\s+", line):
                    quick_bullets.append(line)
                else:
                    trailing_segments.append(line)
            if len(parts) > 1:
                trailing_segments.extend(_extract_non_boilerplate_trailing(parts[1]))

    return table_rows, other_layer1, layer2_cards, quick_bullets, trailing_segments


def _match_entry_to_items(
    entry_text: str,
    item_by_url: Mapping[str, Paper],
    item_by_arxiv: Mapping[str, Paper],
) -> list[Paper]:
    matched: list[Paper] = []
    seen_keys: set[str] = set()

    def _add(p: Paper | None) -> None:
        if p is None:
            return
        k = _paper_key(p)
        if k not in seen_keys:
            seen_keys.add(k)
            matched.append(p)

    for u in _extract_urls(entry_text):
        _add(item_by_url.get(canonicalize_url(u)))
    for aid in _extract_all_arxiv_ids(entry_text):
        _add(item_by_arxiv.get(aid))
    return matched


def _item_title_match_phrases(item: Paper) -> list[str]:
    phrases: list[str] = []
    seen: set[str] = set()

    def _add(raw: str | None, *, min_words: int = 2, min_chars: int = 5) -> None:
        norm = normalize_title(raw)
        if not norm or norm in seen:
            return
        words = norm.split()
        if len(words) >= min_words or len(norm) >= min_chars:
            seen.add(norm)
            phrases.append(norm)

    for raw_title in (item.title, item.companion_title):
        if not raw_title or not raw_title.strip():
            continue
        _add(raw_title, min_words=2, min_chars=5)
        head = re.split(r"\s*(?::|—|–|\s-\s)\s*", raw_title.strip(), maxsplit=1)[0].strip()
        if head and head != raw_title.strip():
            _add(head, min_words=2, min_chars=4)
        norm_words = normalize_title(raw_title).split()
        if len(norm_words) >= 3:
            _add(" ".join(norm_words[:3]), min_words=3, min_chars=10)
    return phrases


def _match_synthesis_items(
    seg_text: str,
    item_by_url: Mapping[str, Paper],
    item_by_arxiv: Mapping[str, Paper],
    item_by_index: Mapping[int, Paper],
    item_title_phrases: Sequence[tuple[Paper, list[str]]],
) -> list[Paper]:
    matched: list[Paper] = []
    seen_keys: set[str] = set()

    def _add(p: Paper | None) -> None:
        if p is None:
            return
        k = _paper_key(p)
        if k not in seen_keys:
            seen_keys.add(k)
            matched.append(p)

    for p in _match_entry_to_items(seg_text, item_by_url, item_by_arxiv):
        _add(p)

    for m in _ITEM_REF_INDEX_RE.finditer(seg_text):
        idx = int(m.group(1))
        _add(item_by_index.get(idx))

    norm_seg = normalize_title(seg_text)
    if norm_seg:
        padded_seg = f" {norm_seg} "
        for paper, phrases in item_title_phrases:
            if any(f" {phrase} " in padded_seg for phrase in phrases):
                _add(paper)

    return matched


def _verify_digest_count_claim(claim: _QuantClaim, allowed_counts: set[int]) -> tuple[bool, str]:
    if claim.unit_families:
        return (
            False,
            f"unattributed synthesis metric {claim.raw!r} cites no specific item",
        )
    plain = claim.number.replace(",", "")
    if plain.isdigit() and int(plain) in allowed_counts:
        return True, ""
    return (
        False,
        f"unattributed synthesis number {claim.number!r} is not a digest-level count and cites no specific item",
    )


def _zotero_title_matches(cited_title: str, expected_title: str) -> bool:
    norm_expected = normalize_title(expected_title)
    cleaned_cited = cited_title.strip()
    if cleaned_cited.endswith("...") or cleaned_cited.endswith("…"):
        prefix_raw = cleaned_cited.rstrip(".…").strip()
        norm_prefix = normalize_title(prefix_raw)
        if not norm_prefix:
            return False
        expected_words = norm_expected.split()
        prefix_words = norm_prefix.split()
        if not prefix_words or len(prefix_words) > len(expected_words):
            return False
        min_words = min(3, len(expected_words))
        if len(prefix_words) < min_words:
            return False
        return expected_words[: len(prefix_words)] == prefix_words
    return normalize_title(cleaned_cited) == norm_expected


def _check_zotero_citations(
    scoped_segments: Sequence[tuple[str, list[Paper]]],
    zotero_lookup: Mapping[str, _ZoteroEntry],
    per_item_sims: Mapping[str, Mapping[str, set[float]]],
    failures: list[str],
) -> tuple[int, int, int]:
    zotero_keys_total = 0
    zotero_keys_verified = 0
    zotero_titles_verified = 0

    for seg_text, seg_items in scoped_segments:
        for m in _ZOTERO_KEY_RE.finditer(seg_text):
            key = m.group(1)
            if not any(ch.isalpha() for ch in key) and key not in zotero_lookup:
                continue
            zotero_keys_total += 1
            entry = zotero_lookup.get(key)
            if entry is None:
                failures.append(f"Ungrounded Zotero key: [{key}]")
                continue
            zotero_keys_verified += 1

            tail = seg_text[m.end() :]
            title_match = _AFTER_KEY_TITLE_RE.match(tail)
            title_end_offset = 0
            if title_match:
                cited_title = next(g for g in title_match.groups() if g is not None)
                title_end_offset = title_match.end()
                if entry.title:
                    if _zotero_title_matches(cited_title, entry.title):
                        zotero_titles_verified += 1
                    else:
                        failures.append(
                            f"Zotero title mismatch for [{key}]: cited {cited_title!r}, expected {entry.title!r}"
                        )
                else:
                    zotero_titles_verified += 1

            sim_window = tail[title_end_offset : title_end_offset + 60].split("|", 1)[0].split("\n", 1)[0]
            next_key = _ZOTERO_KEY_RE.search(sim_window)
            if next_key:
                sim_window = sim_window[: next_key.start()]
            sim_match = _AFTER_KEY_SIM_RE.search(sim_window)
            if sim_match:
                cited_sim = float(sim_match.group(1))
                valid_sims: set[float] = set()
                for si in seg_items:
                    valid_sims.update(per_item_sims.get(_paper_key(si), {}).get(key, set()))
                if not valid_sims:
                    valid_sims = set(entry.similarities)
                if valid_sims and not any(abs(cited_sim - s) <= _SIM_TOLERANCE for s in valid_sims):
                    formatted = ", ".join(f"{s:.4f}" for s in sorted(valid_sims))
                    failures.append(
                        f"Zotero similarity mismatch for [{key}]: cited {cited_sim:.4f}, expected one of [{formatted}]"
                    )

    return zotero_keys_total, zotero_keys_verified, zotero_titles_verified


def _strip_leading_item_number(entry_text: str) -> str:
    lines = entry_text.splitlines()
    cleaned_lines: list[str] = []
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("|"):
            cells = stripped.strip("|").split("|")
            if len(cells) >= 2 and re.fullmatch(r"\s*\d+\s*", cells[0]):
                cleaned_lines.append(" | ".join(cells[1:]))
            else:
                cleaned_lines.append(stripped)
        elif idx == 0 and stripped.startswith("###"):
            cleaned_lines.append(re.sub(r"^###\s*\d+\.\s*", "", stripped))
        elif idx == 0 and stripped.startswith("- "):
            cleaned_lines.append(re.sub(r"^-\s*\**\d+\.\s*", "", stripped))
        else:
            cleaned_lines.append(stripped)
    return "\n".join(cleaned_lines)


def verify_radar_grounding(
    markdown: str,
    snapshot_items: Sequence[Paper],
    zotero_by_key: Mapping[str, Any] | None = None,
    companion_pairs: Sequence[tuple[str, str]] | None = None,
    *,
    is_quiet_day: bool = False,
    layer1_word_budget: int = 300,
    quiet_day_word_budget: int = 250,
    total_arxiv_screened: int | None = None,
    total_blogs_screened: int | None = None,
) -> GroundingReport:
    """Deterministically verify URLs, arXiv IDs, Zotero citations, quantitative claims (Layer 1 + Layer 2 with unit proximity), companion dedup, and word budgets."""
    failures: list[str] = []

    split_match = _LAYER2_SPLIT_RE.search(markdown)
    layer1_raw = markdown[: split_match.start()] if split_match else markdown
    layer1_readable_words = _count_readable_words(layer1_raw)
    total_readable_words = _count_readable_words(markdown)
    estimated_scan_min = round(total_readable_words / _READ_WPM, 2)

    if layer1_readable_words > layer1_word_budget:
        failures.append(
            f"Layer 1 word budget exceeded: {layer1_readable_words} > {layer1_word_budget}"
        )
    if is_quiet_day and total_readable_words > quiet_day_word_budget:
        failures.append(
            f"Quiet-day total word budget exceeded: {total_readable_words} > {quiet_day_word_budget}"
        )

    zotero_lookup, per_item_sims = _extract_zotero_lookup(snapshot_items, zotero_by_key)

    allowed_urls: set[str] = set()
    allowed_arxiv_ids: set[str] = set()
    item_by_url: dict[str, Paper] = {}
    item_by_arxiv: dict[str, Paper] = {}
    all_source_texts: list[str] = []
    item_title_phrases: list[tuple[Paper, list[str]]] = []

    for item in snapshot_items:
        all_source_texts.append(_item_primary_source_text(item))
        item_title_phrases.append((item, _item_title_match_phrases(item)))
        for raw_u in (item.url, item.pdf_url, item.companion_url):
            cu = canonicalize_url(raw_u)
            if cu:
                allowed_urls.add(cu)
                item_by_url.setdefault(cu, item)

        for text_blob in (item.abstract, item.full_text):
            if not text_blob:
                continue
            for raw_u in _extract_urls(text_blob):
                cu = canonicalize_url(raw_u)
                if cu:
                    allowed_urls.add(cu)

        item_aids: set[str] = set()
        for cand in (item.canonical_id, item.url, item.pdf_url, item.companion_url, item.doi):
            aid = extract_arxiv_id(cand)
            if aid:
                item_aids.add(aid)
        for raw_lid in item.linked_arxiv_ids:
            aid = extract_arxiv_id(raw_lid)
            if aid:
                item_aids.add(aid)
        for aid in item_aids:
            allowed_arxiv_ids.add(aid)
            canon_ax = f"https://arxiv.org/abs/{aid}"
            allowed_urls.add(canon_ax)
            item_by_arxiv.setdefault(aid, item)
            item_by_url.setdefault(canon_ax, item)

        for aid in extract_linked_arxiv_ids(item.abstract):
            allowed_arxiv_ids.add(aid)
        for aid in extract_linked_arxiv_ids(item.full_text):
            allowed_arxiv_ids.add(aid)

    for z_entry in zotero_lookup.values():
        if z_entry.arxiv_id:
            allowed_arxiv_ids.add(z_entry.arxiv_id)

    md_urls = _extract_urls(markdown)
    urls_total = len(md_urls)
    urls_verified = 0
    for u in md_urls:
        if canonicalize_url(u) in allowed_urls:
            urls_verified += 1
        else:
            failures.append(f"Ungrounded URL: {u}")

    md_arxiv_ids = _extract_all_arxiv_ids(markdown)
    arxiv_ids_total = len(md_arxiv_ids)
    arxiv_ids_verified = 0
    for aid in md_arxiv_ids:
        if aid in allowed_arxiv_ids:
            arxiv_ids_verified += 1
        else:
            failures.append(f"Ungrounded arXiv ID: {aid}")

    table_rows, other_layer1, layer2_cards, quick_bullets, trailing_segments = _segment_markdown_entries(markdown)

    item_by_index: dict[int, Paper] = {}
    for row in table_rows:
        cells = [c.strip() for c in row.strip("|").split("|")]
        if cells and cells[0].isdigit():
            row_matched = _match_entry_to_items(row, item_by_url, item_by_arxiv)
            if row_matched:
                item_by_index[int(cells[0])] = row_matched[0]
    for idx, item in enumerate(snapshot_items, start=1):
        item_by_index.setdefault(idx, item)

    resolved_pairs = (
        list(companion_pairs) if companion_pairs is not None else _discover_companion_pairs(snapshot_items)
    )
    companion_pairs_total = len(resolved_pairs)

    parsed_screened_arxiv = total_arxiv_screened
    parsed_screened_blogs = total_blogs_screened
    if parsed_screened_arxiv is None or parsed_screened_blogs is None:
        for raw_line in layer1_raw.splitlines():
            hdr_match = _SCREENED_HEADER_RE.match(raw_line.strip())
            if hdr_match:
                if parsed_screened_arxiv is None:
                    parsed_screened_arxiv = int(hdr_match.group(1))
                if parsed_screened_blogs is None:
                    parsed_screened_blogs = int(hdr_match.group(2))
                break

    allowed_digest_counts: set[int] = {
        len(snapshot_items),
        len(table_rows),
        len(layer2_cards),
        len(quick_bullets),
        companion_pairs_total,
    }
    if parsed_screened_arxiv is not None:
        allowed_digest_counts.add(parsed_screened_arxiv)
    if parsed_screened_blogs is not None:
        allowed_digest_counts.add(parsed_screened_blogs)
    if parsed_screened_arxiv is not None and parsed_screened_blogs is not None:
        allowed_digest_counts.add(parsed_screened_arxiv + parsed_screened_blogs)
    for kind in ("paper", "blog", "companion_pair"):
        allowed_digest_counts.add(sum(1 for it in snapshot_items if it.item_kind == kind))
    for lane in ("core", "tail_rescue", "blog"):
        allowed_digest_counts.add(sum(1 for it in snapshot_items if it.lane == lane))

    scoped_segments: list[tuple[str, list[Paper]]] = []
    for row in table_rows:
        scoped_segments.append((row, _match_entry_to_items(row, item_by_url, item_by_arxiv)))
    for line in other_layer1:
        scoped_segments.append(
            (line, _match_synthesis_items(line, item_by_url, item_by_arxiv, item_by_index, item_title_phrases))
        )
    for card in layer2_cards:
        scoped_segments.append((card, _match_entry_to_items(card, item_by_url, item_by_arxiv)))
    for bullet in quick_bullets:
        scoped_segments.append((bullet, _match_entry_to_items(bullet, item_by_url, item_by_arxiv)))
    for seg in trailing_segments:
        scoped_segments.append(
            (seg, _match_synthesis_items(seg, item_by_url, item_by_arxiv, item_by_index, item_title_phrases))
        )

    zotero_keys_total, zotero_keys_verified, zotero_titles_verified = _check_zotero_citations(
        scoped_segments,
        zotero_lookup,
        per_item_sims,
        failures,
    )

    quant_claims_total = 0
    quant_claims_verified = 0
    layer1_quant_checked = 0

    def _check_segment_quant(
        seg_text: str,
        seg_items: list[Paper],
        *,
        is_layer1: bool,
        digest_counts_only_if_unattributed: bool = False,
    ) -> None:
        nonlocal quant_claims_total, quant_claims_verified, layer1_quant_checked
        cleaned_seg = _strip_leading_item_number(seg_text)
        claims = _extract_quant_claims(cleaned_seg, zotero_lookup)
        if not claims:
            return
        layer_tag = "Layer 1" if is_layer1 else "Layer 2"
        if not seg_items and digest_counts_only_if_unattributed:
            for claim in claims:
                quant_claims_total += 1
                if is_layer1:
                    layer1_quant_checked += 1
                ok, reason = _verify_digest_count_claim(claim, allowed_digest_counts)
                if ok:
                    quant_claims_verified += 1
                else:
                    failures.append(f"Ungrounded quantitative claim in {layer_tag} ({claim.raw!r}): {reason}")
            return

        sources = [_item_primary_source_text(p) for p in seg_items] if seg_items else all_source_texts
        for claim in claims:
            quant_claims_total += 1
            if is_layer1:
                layer1_quant_checked += 1
            ok, reason = _verify_quant_claim_in_sources(claim, sources)
            if ok:
                quant_claims_verified += 1
            else:
                failures.append(f"Ungrounded quantitative claim in {layer_tag} ({claim.raw!r}): {reason}")

    for row in table_rows:
        _check_segment_quant(row, _match_entry_to_items(row, item_by_url, item_by_arxiv), is_layer1=True)
    for line in other_layer1:
        _check_segment_quant(
            line,
            _match_synthesis_items(line, item_by_url, item_by_arxiv, item_by_index, item_title_phrases),
            is_layer1=True,
            digest_counts_only_if_unattributed=True,
        )
    for card in layer2_cards:
        _check_segment_quant(card, _match_entry_to_items(card, item_by_url, item_by_arxiv), is_layer1=False)
    for bullet in quick_bullets:
        _check_segment_quant(bullet, _match_entry_to_items(bullet, item_by_url, item_by_arxiv), is_layer1=False)
    for seg in trailing_segments:
        _check_segment_quant(
            seg,
            _match_synthesis_items(seg, item_by_url, item_by_arxiv, item_by_index, item_title_phrases),
            is_layer1=False,
            digest_counts_only_if_unattributed=True,
        )

    companion_pairs_merged = 0
    body_entries = [*layer2_cards, *quick_bullets]

    def _entries_matching_pair(entries: Sequence[str], canon_blog: str, bare_aid: str) -> set[int]:
        canon_arxiv = f"https://arxiv.org/abs/{bare_aid}"
        hits: set[int] = set()
        for idx, entry in enumerate(entries):
            entry_urls = {canonicalize_url(u) for u in _extract_urls(entry)}
            entry_aids = set(_extract_all_arxiv_ids(entry))
            if (canon_blog and canon_blog in entry_urls) or (canon_arxiv in entry_urls) or (bare_aid in entry_aids):
                hits.add(idx)
        return hits

    for raw_blog_url, raw_aid in resolved_pairs:
        canon_blog = canonicalize_url(raw_blog_url)
        bare_aid = extract_arxiv_id(raw_aid) or raw_aid.strip().lower()
        table_hits = _entries_matching_pair(table_rows, canon_blog, bare_aid)
        body_hits = _entries_matching_pair(body_entries, canon_blog, bare_aid)

        if len(table_hits) > 1 or len(body_hits) > 1:
            failures.append(
                f"Unmerged companion pair: ({raw_blog_url}, {bare_aid}) appears across "
                f"{len(table_hits)} triage rows and {len(body_hits)} detail entries"
            )
        elif len(table_hits) == 1 or len(body_hits) == 1:
            companion_pairs_merged += 1

    return GroundingReport(
        passed=len(failures) == 0,
        layer1_readable_words=layer1_readable_words,
        total_readable_words=total_readable_words,
        estimated_scan_min=estimated_scan_min,
        urls_verified=urls_verified,
        urls_total=urls_total,
        arxiv_ids_verified=arxiv_ids_verified,
        arxiv_ids_total=arxiv_ids_total,
        zotero_keys_verified=zotero_keys_verified,
        zotero_keys_total=zotero_keys_total,
        zotero_titles_verified=zotero_titles_verified,
        quant_claims_verified=quant_claims_verified,
        quant_claims_total=quant_claims_total,
        layer1_quant_checked=layer1_quant_checked,
        companion_pairs_merged=companion_pairs_merged,
        companion_pairs_total=companion_pairs_total,
        failures=failures,
    )
