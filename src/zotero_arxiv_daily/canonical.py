"""Canonical identity, Zotero corpus deduplication, and companion-pair merging.

Single owner of:
- arXiv ID extraction (modern & legacy, URLs/DOIs/OAI/arXiv: prefixes)
- DOI normalization and URL canonicalization
- Title normalization and canonical key precedence
- Linked arXiv ID extraction from blog HTML/Markdown
- Zotero note/tag hygiene filters
- CorpusPaper deduplication and blog+arXiv companion merging
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import html
import re
from typing import TYPE_CHECKING
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

if TYPE_CHECKING:
    from .protocol import CorpusPaper, Paper, ZoteroNeighbor

_MODERN_ARXIV_ID = r"\d{4}\.\d{4,5}"
_LEGACY_ARXIV_ID = r"[a-z]+(?:-[a-z]+)*(?:\.[a-z-]+)?/\d{7}"
_ARXIV_ID_CORE = rf"(?:{_MODERN_ARXIV_ID}|{_LEGACY_ARXIV_ID})"

_ARXIV_STRUCTURED_RE = re.compile(
    rf"(?:"
    rf"(?:https?://)?(?:(?:www|export)\.)?arxiv\.org/(?:abs|pdf|html)/(?P<url_id>{_ARXIV_ID_CORE})(?![0-9])(?:v\d+)?(?:\.pdf)?(?![A-Za-z0-9])"
    rf"|(?<![0-9])10\.48550/arxiv\.(?P<doi_id>{_ARXIV_ID_CORE})(?![0-9])(?:v\d+)?(?![A-Za-z0-9])"
    rf"|\boai:arxiv\.org:(?P<oai_id>{_ARXIV_ID_CORE})(?![0-9])(?:v\d+)?(?![A-Za-z0-9])"
    rf"|\barxiv:\s*(?P<prefix_id>{_ARXIV_ID_CORE})(?![0-9])(?:v\d+)?(?![A-Za-z0-9])"
    rf")",
    re.IGNORECASE,
)

_ARXIV_BARE_RE = re.compile(
    rf"^(?P<bare_id>{_ARXIV_ID_CORE})(?:v\d+)?$",
    re.IGNORECASE,
)

_DOI_PREFIX_RE = re.compile(
    r"^(?:doi:\s*|https?://(?:dx\.)?doi\.org/)+",
    re.IGNORECASE,
)

_TRACKING_QUERY_PARAMS = frozenset(
    {
        "ref",
        "ref_src",
        "fbclid",
        "gclid",
        "mc_cid",
        "mc_eid",
        "s",
        "si",
        "source",
        "igshid",
    }
)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_COMMENT_NOTE_RE = re.compile(r"^comments?\s*:", re.IGNORECASE)
_COUNT_UNIT = r"(?:pages?|pp\.?|figures?|figs?\.?|tables?|tabs?\.?|appendi(?:x|ces))"
_COUNT_TOKEN = rf"\d+(?:\s*\+\s*\d+)?\s*{_COUNT_UNIT}"
_PURE_COUNT_NOTE_RE = re.compile(
    rf"^{_COUNT_TOKEN}(?:\s*(?:,|;|&|\band\b)\s*{_COUNT_TOKEN})*\s*\.?$",
    re.IGNORECASE,
)

_GENERIC_ARXIV_TAG_PREFIXES = (
    "computer science -",
    "electrical engineering and systems science -",
    "statistics -",
    "mathematics -",
    "physics -",
    "quantitative biology -",
    "quantitative finance -",
    "economics -",
    "nonlinear sciences -",
    "astrophysics -",
    "condensed matter -",
    "high energy physics -",
)

_LANE_PRIORITY: dict[str, int] = {
    "core": 0,
    "tail_rescue": 1,
    "blog": 2,
}

_ACTION_PRIORITY: dict[str, int] = {
    "Deep-Read": 0,
    "Save-to-Inbox": 1,
    "Skim": 2,
}


def _match_id(match: re.Match[str]) -> str:
    for group in ("url_id", "doi_id", "oai_id", "prefix_id", "bare_id"):
        if group in match.groupdict():
            value = match.group(group)
            if value:
                return value.lower()
    return ""


def extract_arxiv_id(value: str | None) -> str | None:
    """Extract bare version-stripped arXiv ID (modern or legacy) from URL, DOI, OAI, prefix, or bare ID."""
    if not value or not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None

    match = _ARXIV_STRUCTURED_RE.search(text)
    if match:
        return _match_id(match) or None

    bare_match = _ARXIV_BARE_RE.fullmatch(text)
    if bare_match:
        return _match_id(bare_match) or None

    return None


def normalize_doi(doi: str | None) -> str | None:
    """Strip DOI URL/prefix and whitespace, returning lowercase DOI or None."""
    if not doi or not isinstance(doi, str):
        return None
    cleaned = _DOI_PREFIX_RE.sub("", doi.strip()).strip().lower()
    return cleaned or None


def canonicalize_url(url: str | None) -> str:
    """Canonicalize a URL for deduplication and stable identity."""
    if not url or not isinstance(url, str):
        return ""
    raw = url.strip()
    if not raw:
        return ""

    parts = urlsplit(raw)
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()

    while host.startswith("www."):
        host = host[4:]
    if host == "export.arxiv.org":
        host = "arxiv.org"

    if host == "arxiv.org":
        arxiv_id = extract_arxiv_id(raw)
        if arxiv_id:
            return f"https://arxiv.org/abs/{arxiv_id}"
        if scheme == "http":
            scheme = "https"

    netloc = host
    if host:
        try:
            port = parts.port
        except ValueError:
            port = None
        if port is not None and not (
            (scheme == "http" and port == 80) or (scheme == "https" and port == 443)
        ):
            netloc = f"{host}:{port}"

    path = re.sub(r"/{2,}", "/", parts.path).rstrip("/")

    filtered_params = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not (k.lower().startswith("utm_") or k.lower() in _TRACKING_QUERY_PARAMS)
    ]
    filtered_params.sort()
    query = urlencode(filtered_params, doseq=True)

    return urlunsplit((scheme, netloc, path, query, ""))


def normalize_title(title: str | None) -> str:
    """Normalize a title to lowercase alphanumeric words joined by single spaces."""
    if not title or not isinstance(title, str):
        return ""
    words = re.findall(r"[^\W_]+", title.lower(), flags=re.UNICODE)
    return " ".join(words)


def canonical_key(
    *,
    url: str | None = None,
    doi: str | None = None,
    title: str | None = None,
    arxiv_id: str | None = None,
) -> str:
    """Compute canonical identity key with precedence: arxiv > doi > url > title > ''."""
    for candidate in (arxiv_id, url, doi):
        aid = extract_arxiv_id(candidate)
        if aid:
            return f"arxiv:{aid}"

    norm_doi = normalize_doi(doi)
    if norm_doi:
        return f"doi:{norm_doi}"

    canon_url = canonicalize_url(url)
    if canon_url:
        return f"url:{canon_url}"

    norm_title = normalize_title(title)
    if norm_title:
        return f"title:{norm_title}"

    return ""


def extract_linked_arxiv_ids(text: str | None) -> list[str]:
    """Extract unique, order-preserving bare version-stripped arXiv IDs from HTML/Markdown text."""
    if not text or not isinstance(text, str):
        return []
    seen: set[str] = set()
    ordered: list[str] = []
    for match in _ARXIV_STRUCTURED_RE.finditer(text):
        aid = _match_id(match)
        if aid and aid not in seen:
            seen.add(aid)
            ordered.append(aid)
    return ordered


def clean_zotero_note(note_text: str | None) -> str:
    """Strip HTML tags, unescape entities, and normalize whitespace in a Zotero note."""
    if not note_text or not isinstance(note_text, str):
        return ""
    without_tags = _HTML_TAG_RE.sub(" ", note_text)
    unescaped = html.unescape(without_tags)
    return " ".join(unescaped.split())


def is_substantive_zotero_note(note_text: str) -> bool:
    """Return True for genuine reading notes; False for empty, Comment:, or pure count boilerplate."""
    cleaned = clean_zotero_note(note_text)
    if not cleaned:
        return False
    if _COMMENT_NOTE_RE.match(cleaned):
        return False
    if _PURE_COUNT_NOTE_RE.match(cleaned):
        return False
    return True


def is_generic_arxiv_tag(tag: str) -> bool:
    """Return True for auto-imported arXiv subject taxonomy tags (e.g., 'Computer Science - ...')."""
    if not tag or not isinstance(tag, str):
        return False
    normalized = " ".join(tag.split()).lower()
    return any(normalized.startswith(prefix) for prefix in _GENERIC_ARXIV_TAG_PREFIXES)


def _sortable_datetime(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _first_non_empty(values: list[str]) -> str:
    for val in values:
        if val and val.strip():
            return val
    return ""


def _best_abstract(values: list[str]) -> str:
    non_empty = [val for val in values if val and val.strip()]
    if not non_empty:
        return ""
    return max(non_empty, key=len)


def deduplicate_corpus(corpus: list[CorpusPaper]) -> list[CorpusPaper]:
    """Deduplicate CorpusPaper items by canonical_key, merging metadata and cleaning notes/tags."""
    grouped: dict[str, list[CorpusPaper]] = {}
    for idx, item in enumerate(corpus):
        key = canonical_key(url=item.url, doi=item.doi, title=item.title)
        group_key = key if key else f"__anon_{idx}"
        grouped.setdefault(group_key, []).append(item)

    deduped: list[CorpusPaper] = []
    for group in grouped.values():
        earliest_date = min((c.added_date for c in group), key=_sortable_datetime)
        title = _first_non_empty([c.title for c in group])
        abstract = _best_abstract([c.abstract for c in group])
        zotero_key = _first_non_empty([c.key for c in group])
        item_type = _first_non_empty([c.item_type for c in group]) or "preprint"
        url = _first_non_empty([c.url for c in group])
        doi = _first_non_empty([c.doi for c in group])

        paths = sorted({p for c in group for p in c.paths if p})
        tags = sorted(
            {
                t.strip()
                for c in group
                for t in c.tags
                if t and t.strip() and not is_generic_arxiv_tag(t)
            }
        )
        notes = sorted(
            {
                clean_zotero_note(n)
                for c in group
                for n in c.notes
                if is_substantive_zotero_note(n)
            }
        )

        deduped.append(
            replace(
                group[0],
                title=title,
                abstract=abstract,
                added_date=earliest_date,
                paths=paths,
                key=zotero_key,
                item_type=item_type,
                url=url,
                doi=doi,
                tags=tags,
                notes=notes,
            )
        )

    return deduped


def _is_blog_item(item: Paper) -> bool:
    return item.item_kind == "blog" or item.source == "blog"


def _paper_arxiv_id(item: Paper) -> str | None:
    for candidate in (item.canonical_id, item.url, item.pdf_url, item.doi):
        aid = extract_arxiv_id(candidate)
        if aid:
            return aid
    return None


def _blog_referenced_arxiv_ids(blog: Paper) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []

    def _add(aid: str | None) -> None:
        if aid and aid not in seen:
            seen.add(aid)
            ordered.append(aid)

    for raw in blog.linked_arxiv_ids:
        _add(extract_arxiv_id(raw))
    for aid in extract_linked_arxiv_ids(blog.full_text):
        _add(aid)
    for aid in extract_linked_arxiv_ids(blog.abstract):
        _add(aid)
    return ordered


def _higher_priority_lane(lane_a: str, lane_b: str) -> str:
    prio_a = _LANE_PRIORITY.get(lane_a, 99)
    prio_b = _LANE_PRIORITY.get(lane_b, 99)
    return lane_a if prio_a <= prio_b else lane_b


def _higher_priority_action(action_a: str | None, action_b: str | None) -> str | None:
    if not action_a:
        return action_b
    if not action_b:
        return action_a
    prio_a = _ACTION_PRIORITY.get(action_a, 99)
    prio_b = _ACTION_PRIORITY.get(action_b, 99)
    return action_a if prio_a <= prio_b else action_b


def _merge_unique_ordered(first: list[str], second: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for val in (*first, *second):
        if val and val not in seen:
            seen.add(val)
            result.append(val)
    return result


def _combine_full_text(blog_text: str | None, arxiv_text: str | None) -> str | None:
    b_clean = (blog_text or "").strip()
    a_clean = (arxiv_text or "").strip()
    if b_clean and a_clean:
        if b_clean == a_clean:
            return b_clean
        return f"## Companion Blog Post\n\n{b_clean}\n\n## Companion arXiv Paper\n\n{a_clean}"
    return b_clean or a_clean or None


def _merge_neighbors(blog: Paper, arxiv_paper: Paper) -> list[ZoteroNeighbor]:
    by_key: dict[str, ZoteroNeighbor] = {}
    for neighbor in (*arxiv_paper.zotero_neighbors, *blog.zotero_neighbors):
        existing = by_key.get(neighbor.key)
        if existing is None or neighbor.similarity > existing.similarity:
            by_key[neighbor.key] = neighbor
    return sorted(by_key.values(), key=lambda n: n.similarity, reverse=True)


def _merge_pair(blog: Paper, arxiv_paper: Paper, arxiv_id: str, blog_refs: list[str]) -> Paper:
    arxiv_canon_url = f"https://arxiv.org/abs/{arxiv_id}"
    has_blog_url = bool(blog.url and blog.url.strip())

    if has_blog_url:
        primary_url = blog.url
        primary_title = blog.title or arxiv_paper.title
        companion_url = arxiv_canon_url
        companion_title = arxiv_paper.title
    else:
        primary_url = arxiv_paper.url or arxiv_canon_url
        primary_title = arxiv_paper.title or blog.title
        companion_url = None
        companion_title = blog.title if blog.title and blog.title != primary_title else None

    scores = [s for s in (blog.score, arxiv_paper.score) if s is not None]
    merged_score = max(scores) if scores else None

    tiers = [t for t in (blog.trust_tier, arxiv_paper.trust_tier) if t is not None]
    merged_tier = min(tiers) if tiers else None

    affiliations: list[str] | None = None
    if arxiv_paper.affiliations is not None or blog.affiliations is not None:
        affiliations = _merge_unique_ordered(
            arxiv_paper.affiliations or [],
            blog.affiliations or [],
        )

    merged_linked_ids = _merge_unique_ordered(
        blog_refs,
        [aid for raw in arxiv_paper.linked_arxiv_ids if (aid := extract_arxiv_id(raw))],
    )
    if arxiv_id not in merged_linked_ids:
        merged_linked_ids.insert(0, arxiv_id)

    source_name_norm = (blog.source_name or "").strip().casefold()
    if arxiv_paper.authors:
        filtered_blog_authors = [
            a
            for a in blog.authors
            if a and a.strip() and (not source_name_norm or a.strip().casefold() != source_name_norm)
        ]
        merged_authors = _merge_unique_ordered(arxiv_paper.authors, filtered_blog_authors)
    else:
        merged_authors = _merge_unique_ordered(arxiv_paper.authors, blog.authors)

    return replace(
        blog,
        source=blog.source or arxiv_paper.source,
        title=primary_title,
        authors=merged_authors,
        abstract=arxiv_paper.abstract or blog.abstract,
        url=primary_url,
        pdf_url=arxiv_paper.pdf_url or blog.pdf_url,
        full_text=_combine_full_text(blog.full_text, arxiv_paper.full_text),
        tldr=blog.tldr or arxiv_paper.tldr,
        affiliations=affiliations,
        score=merged_score,
        has_failures=blog.has_failures or arxiv_paper.has_failures,
        item_kind="companion_pair",
        source_id=blog.source_id or arxiv_paper.source_id,
        source_name=blog.source_name or arxiv_paper.source_name,
        trust_tier=merged_tier,
        published=blog.published or arxiv_paper.published,
        doi=arxiv_paper.doi or blog.doi,
        canonical_id=f"arxiv:{arxiv_id}",
        linked_arxiv_ids=merged_linked_ids,
        companion_url=companion_url,
        companion_title=companion_title,
        lane=_higher_priority_lane(blog.lane, arxiv_paper.lane),
        zotero_neighbors=_merge_neighbors(blog, arxiv_paper),
        action=_higher_priority_action(blog.action, arxiv_paper.action),
        theme=blog.theme or arxiv_paper.theme,
        mechanism=blog.mechanism or arxiv_paper.mechanism,
        evidence_and_caveats=blog.evidence_and_caveats or arxiv_paper.evidence_and_caveats,
        zotero_delta=blog.zotero_delta or arxiv_paper.zotero_delta,
    )


def merge_companion_items(items: list[Paper]) -> list[Paper]:
    """Merge blog items with matching arXiv Papers into single companion_pair items."""
    arxiv_index_by_id: dict[str, int] = {}
    for idx, item in enumerate(items):
        if item.item_kind == "companion_pair" or _is_blog_item(item):
            continue
        aid = _paper_arxiv_id(item)
        if aid and aid not in arxiv_index_by_id:
            arxiv_index_by_id[aid] = idx

    merged_at_index: dict[int, Paper] = {}
    consumed_indices: set[int] = set()

    for blog_idx, item in enumerate(items):
        if item.item_kind == "companion_pair" or not _is_blog_item(item):
            continue
        refs = _blog_referenced_arxiv_ids(item)
        matched_arxiv_idx: int | None = None
        matched_aid: str | None = None
        for aid in refs:
            candidate_idx = arxiv_index_by_id.get(aid)
            if candidate_idx is not None and candidate_idx not in consumed_indices:
                matched_arxiv_idx = candidate_idx
                matched_aid = aid
                break
        if matched_arxiv_idx is None or matched_aid is None:
            continue

        merged_item = _merge_pair(item, items[matched_arxiv_idx], matched_aid, refs)
        anchor_idx = min(blog_idx, matched_arxiv_idx)
        merged_at_index[anchor_idx] = merged_item
        consumed_indices.add(blog_idx)
        consumed_indices.add(matched_arxiv_idx)

    result: list[Paper] = []
    for idx, item in enumerate(items):
        if idx in merged_at_index:
            result.append(merged_at_index[idx])
        elif idx in consumed_indices:
            continue
        else:
            result.append(item)
    return result
