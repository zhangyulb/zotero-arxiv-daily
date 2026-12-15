"""Safe, idempotent Zotero write-back over Local HTTP API v3, Web API v3, or offline pending queue.

Never opens or writes to ``zotero.sqlite``. Enforces:
- Non-poisoning intake isolation against the active reranker seed corpus
- Live-verified Zotero v3 schema allowlists and child-item constraints
- Deterministic 32-char SHA-256 ``Zotero-Write-Token`` headers for retry safety
- Pre-write canonical deduplication across arXiv ID, DOI, URL, and title fallback
- Paginated reads (``limit=100``, RFC 5988 ``Link: rel="next"``) and ``<= 50`` write batching
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import html
import json
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Callable
from urllib.parse import urljoin, urlsplit

import httpx
from loguru import logger
from tenacity import Retrying, retry_if_exception, stop_after_attempt
from tenacity.wait import wait_base

from .canonical import (
    canonical_key,
    canonicalize_url,
    extract_arxiv_id,
    normalize_doi,
    normalize_title,
)
from .protocol import Paper, ZoteroNeighbor
from .utils import glob_match

ZOTERO_API_VERSION = "3"
DEFAULT_LOCAL_API_URL = "http://localhost:23119/api/users/0"
DEFAULT_WEB_API_BASE = "https://api.zotero.org"
DEFAULT_LOCAL_TOKEN_PATH = "~/.config/zotero-arxiv-daily/local_zotero_token.json"
DEFAULT_PENDING_QUEUE_PATH = "outputs/pending_zotero_saves.json"
DEFAULT_INTAKE_COLLECTION = "Inbox/Daily-Digest"
DEFAULT_APP_NAME = "zotero-arxiv-daily"
MAX_WRITE_BATCH_SIZE = 50
READ_PAGE_LIMIT = 100
LOCAL_PROBE_TIMEOUT_SECONDS = 0.5

# Live-sourced Zotero v3 schema allowlists (verified against api.zotero.org/items/new & /itemTypeCreatorTypes).
ZOTERO_ITEM_FIELDS: dict[str, frozenset[str]] = {
    "preprint": frozenset(
        {
            "DOI",
            "abstractNote",
            "accessDate",
            "archive",
            "archiveID",
            "archiveLocation",
            "callNumber",
            "citationKey",
            "collections",
            "creators",
            "date",
            "extra",
            "genre",
            "itemType",
            "language",
            "libraryCatalog",
            "place",
            "relations",
            "repository",
            "rights",
            "series",
            "seriesNumber",
            "shortTitle",
            "tags",
            "title",
            "url",
        }
    ),
    "blogPost": frozenset(
        {
            "DOI",
            "ISSN",
            "abstractNote",
            "accessDate",
            "blogTitle",
            "citationKey",
            "collections",
            "creators",
            "date",
            "extra",
            "itemType",
            "language",
            "relations",
            "rights",
            "shortTitle",
            "tags",
            "title",
            "url",
            "websiteType",
        }
    ),
    "webpage": frozenset(
        {
            "DOI",
            "abstractNote",
            "accessDate",
            "citationKey",
            "collections",
            "creators",
            "date",
            "extra",
            "itemType",
            "language",
            "place",
            "publisher",
            "relations",
            "rights",
            "shortTitle",
            "tags",
            "title",
            "url",
            "websiteTitle",
            "websiteType",
        }
    ),
    "note": frozenset(
        {
            "collections",
            "itemType",
            "note",
            "relations",
            "tags",
        }
    ),
}

ZOTERO_CREATOR_TYPES: dict[str, frozenset[str]] = {
    "preprint": frozenset({"author", "contributor", "editor", "reviewedAuthor", "translator"}),
    "blogPost": frozenset({"author", "commenter", "contributor", "translator"}),
    "webpage": frozenset({"author", "contributor", "translator"}),
    "note": frozenset(),
}

_VALID_CREATOR_KEYS = frozenset({"creatorType", "firstName", "lastName", "name"})
_NON_BIBLIOGRAPHIC_TYPES = frozenset({"note", "attachment", "annotation"})
_PERMANENT_HTTP_STATUSES = frozenset({400, 401, 403, 404, 405, 412, 422})
_TRANSIENT_HTTP_STATUSES = frozenset({408, 409, 429})

_LINK_ENTRY_RE = re.compile(r"<([^>]+)>([^,]*)")
_REL_NEXT_RE = re.compile(r'\brel=(?:"[^"]*\bnext\b[^"]*"|next\b)', re.IGNORECASE)
_EXTRA_DOI_RE = re.compile(r"(?im)^doi:\s*(\S+)")
_EXTRA_COMPANION_BLOG_RE = re.compile(r"(?im)^companion\s+blog:.*?(https?://[^\s)]+)")

_REPOSITORY_BY_SOURCE: dict[str, str] = {
    "arxiv": "arXiv",
    "biorxiv": "bioRxiv",
    "medrxiv": "medRxiv",
    "chemrxiv": "ChemRxiv",
}


class ZoteroWriteError(RuntimeError):
    """Raised when a Zotero API write fails permanently."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class _TransientZoteroError(Exception):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


class _ZoteroWaitStrategy(wait_base):
    def __init__(self, base_seconds: float = 0.5, max_seconds: float = 60.0) -> None:
        self.base_seconds = base_seconds
        self.max_seconds = max_seconds

    def __call__(self, retry_state: Any) -> float:
        exc = retry_state.outcome.exception() if retry_state.outcome else None
        if isinstance(exc, _TransientZoteroError) and exc.retry_after is not None:
            return min(max(exc.retry_after, 0.0), self.max_seconds)
        attempt = max(retry_state.attempt_number, 1)
        return min(self.base_seconds * (2 ** (attempt - 1)), self.max_seconds)


def _is_retryable_zotero_error(exc: BaseException) -> bool:
    if isinstance(exc, (ValueError, PermissionError, ZoteroWriteError)):
        return False
    if isinstance(exc, _TransientZoteroError):
        return True
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        if code in _PERMANENT_HTTP_STATUSES:
            return False
        return code in _TRANSIENT_HTTP_STATUSES or code >= 500
    return False


def _parse_delay_seconds(raw_value: str | None) -> float | None:
    if not raw_value:
        return None
    stripped = raw_value.strip()
    if not stripped:
        return None
    try:
        return max(float(stripped), 0.0)
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(stripped)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(delta, 0.0)
    except (TypeError, ValueError):
        return None


def _extract_retry_after(headers: httpx.Headers) -> float | None:
    for header_name in ("Retry-After", "Backoff"):
        delay = _parse_delay_seconds(headers.get(header_name))
        if delay is not None:
            return delay
    return None


def _parse_next_link(link_header: str | None, current_url: str) -> str | None:
    if not link_header:
        return None
    for match in _LINK_ENTRY_RE.finditer(link_header):
        href, params = match.group(1).strip(), match.group(2)
        if href and _REL_NEXT_RE.search(params):
            return urljoin(current_url, href)
    return None


def _normalize_collection_path(collection_path: str) -> str:
    if not isinstance(collection_path, str):
        raise ValueError("intake_collection must be a non-empty string.")
    segments = [seg.strip() for seg in collection_path.strip().strip("/").split("/") if seg.strip()]
    if not segments:
        raise ValueError("intake_collection must be a non-empty collection path.")
    return "/".join(segments)


def _normalize_pattern_list(patterns: Any) -> list[str]:
    if patterns is None:
        return []
    return [str(p) for p in patterns if isinstance(p, str) and p.strip()]


def ensure_intake_isolation(
    intake_collection: str,
    ignore_path: list[str] | None,
    include_path: list[str] | None,
) -> None:
    """Refuse writes unless ``intake_collection`` is excluded from the active reranker seed corpus.

    Mirrors ``Executor.filter_corpus`` exactly using ``utils.glob_match``:
    a collection path is excluded from the active seed corpus iff either
    ``include_path`` is non-empty and does NOT match it, OR ``ignore_path`` matches it.
    """
    normalized = _normalize_collection_path(intake_collection)
    ignore_patterns = _normalize_pattern_list(ignore_path)
    include_patterns = _normalize_pattern_list(include_path)

    included_by_include = (
        True
        if not include_patterns
        else any(glob_match(normalized, pattern) for pattern in include_patterns)
    )
    excluded_by_ignore = any(glob_match(normalized, pattern) for pattern in ignore_patterns)

    if included_by_include and not excluded_by_ignore:
        raise ValueError(
            f"Refusing write-back to '{normalized}': it is NOT excluded from the active "
            f"Reranker Seed corpus (include_path={include_patterns or None}, "
            f"ignore_path={ignore_patterns or None}). Add '{normalized}' (or its parent "
            "glob such as 'Inbox/**') to zotero.ignore_path or isolate via zotero.include_path."
        )


def compute_write_token(
    operation: str,
    payload: Any,
    canonical_keys: list[str] | None = None,
) -> str:
    """Compute a deterministic 32-char lowercase hex SHA-256 ``Zotero-Write-Token``."""
    envelope: dict[str, Any] = {
        "operation": operation,
        "payload": payload,
    }
    if canonical_keys is not None:
        envelope["canonical_keys"] = sorted(canonical_keys)
    serialized = json.dumps(envelope, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:32]


def validate_zotero_payload(payload: dict[str, Any]) -> list[str]:
    """Validate a Zotero v3 item payload against verified field/creator allowlists.

    Returns a list of error descriptions (empty when valid).
    """
    errors: list[str] = []
    if not isinstance(payload, dict):
        return ["Payload must be a dict."]

    item_type = payload.get("itemType")
    if not isinstance(item_type, str) or item_type not in ZOTERO_ITEM_FIELDS:
        return [
            f"Unsupported or missing itemType: {item_type!r}. "
            f"Allowed: {sorted(ZOTERO_ITEM_FIELDS)}."
        ]

    allowed_fields = set(ZOTERO_ITEM_FIELDS[item_type])
    if item_type == "note":
        allowed_fields.add("parentItem")

    unknown_fields = sorted(set(payload.keys()) - allowed_fields)
    if unknown_fields:
        errors.append(
            f"Unknown field(s) for itemType '{item_type}': {', '.join(unknown_fields)}."
        )

    has_parent = False
    if "parentItem" in payload:
        parent_val = payload["parentItem"]
        if not isinstance(parent_val, str) or not parent_val.strip():
            errors.append("'parentItem' must be a non-empty string when provided.")
        else:
            has_parent = True

    if has_parent and "collections" in payload:
        errors.append("Child items with 'parentItem' must not include 'collections'.")

    if "collections" in payload and not has_parent:
        cols = payload["collections"]
        if not isinstance(cols, list) or any(
            not isinstance(c, str) or not c.strip() for c in cols
        ):
            errors.append("'collections' must be a list of non-empty collection key strings.")

    if "creators" in payload:
        creators = payload["creators"]
        valid_creator_types = ZOTERO_CREATOR_TYPES[item_type]
        if not isinstance(creators, list):
            errors.append("'creators' must be a list of creator objects.")
        else:
            for idx, creator in enumerate(creators):
                if not isinstance(creator, dict):
                    errors.append(f"creators[{idx}] must be a dict.")
                    continue
                extra_keys = sorted(set(creator.keys()) - _VALID_CREATOR_KEYS)
                if extra_keys:
                    errors.append(
                        f"creators[{idx}] has unknown key(s): {', '.join(extra_keys)}."
                    )
                ctype = creator.get("creatorType")
                if not isinstance(ctype, str) or ctype not in valid_creator_types:
                    errors.append(
                        f"creators[{idx}] has invalid creatorType {ctype!r} for '{item_type}'. "
                        f"Allowed: {sorted(valid_creator_types)}."
                    )
                has_single = "name" in creator
                has_split = "firstName" in creator or "lastName" in creator
                if has_single and has_split:
                    errors.append(
                        f"creators[{idx}] cannot mix 'name' with 'firstName'/'lastName'."
                    )
                elif has_single:
                    if not isinstance(creator["name"], str) or not creator["name"].strip():
                        errors.append(f"creators[{idx}]['name'] must be a non-empty string.")
                elif has_split:
                    last = creator.get("lastName")
                    first = creator.get("firstName", "")
                    if not isinstance(last, str) or not last.strip():
                        errors.append(f"creators[{idx}]['lastName'] must be a non-empty string.")
                    if not isinstance(first, str):
                        errors.append(f"creators[{idx}]['firstName'] must be a string.")
                else:
                    errors.append(
                        f"creators[{idx}] must provide either 'name' or 'lastName'."
                    )

    if "tags" in payload:
        tags = payload["tags"]
        if not isinstance(tags, list):
            errors.append("'tags' must be a list of tag objects.")
        else:
            for idx, tag_obj in enumerate(tags):
                if not isinstance(tag_obj, dict) or not isinstance(tag_obj.get("tag"), str):
                    errors.append(f"tags[{idx}] must be a dict with a string 'tag' field.")

    if item_type == "note" and "note" in payload and not isinstance(payload["note"], str):
        errors.append("'note' field must be a string.")

    return errors


def _assert_valid_payloads(payloads: list[dict[str, Any]]) -> None:
    all_errors: list[str] = []
    for idx, payload in enumerate(payloads):
        errs = validate_zotero_payload(payload)
        for err in errs:
            all_errors.append(f"item[{idx}]: {err}")
    if all_errors:
        raise ValueError("Invalid Zotero payload(s): " + "; ".join(all_errors))


def _split_author_name(raw_name: str) -> dict[str, str] | None:
    cleaned = " ".join(raw_name.split()).strip()
    if not cleaned:
        return None
    if "," in cleaned:
        last, first = [part.strip() for part in cleaned.split(",", 1)]
        if last and first:
            return {"creatorType": "author", "firstName": first, "lastName": last}
        single = last or first
        return {"creatorType": "author", "name": single} if single else None
    parts = cleaned.split()
    if len(parts) == 1:
        return {"creatorType": "author", "name": parts[0]}
    return {
        "creatorType": "author",
        "firstName": " ".join(parts[:-1]),
        "lastName": parts[-1],
    }


def _build_creators(authors: list[str] | None) -> list[dict[str, str]]:
    if not authors:
        return []
    creators: list[dict[str, str]] = []
    for author in authors:
        if not isinstance(author, str):
            continue
        creator = _split_author_name(author)
        if creator is not None:
            creators.append(creator)
    return creators


def _paper_arxiv_id(paper: Paper) -> str | None:
    candidates: list[str | None] = [
        paper.canonical_id,
        paper.url,
        paper.pdf_url,
        paper.doi,
    ]
    if paper.item_kind == "companion_pair":
        candidates.append(paper.companion_url)
    for raw in candidates:
        aid = extract_arxiv_id(raw)
        if aid:
            return aid
    return None


def _paper_canonical_key(paper: Paper) -> str:
    aid = _paper_arxiv_id(paper)
    return canonical_key(
        arxiv_id=aid,
        doi=paper.doi,
        url=paper.url,
        title=paper.title,
    )


def _companion_blog_url(paper: Paper) -> str:
    if paper.item_kind != "companion_pair":
        return ""
    if paper.url and extract_arxiv_id(paper.url) is None:
        return canonicalize_url(paper.url)
    if paper.companion_url and extract_arxiv_id(paper.companion_url) is None:
        return canonicalize_url(paper.companion_url)
    return ""


def _build_item_tags(paper: Paper) -> list[dict[str, str]]:
    tags = [{"tag": "daily-digest-auto"}]
    source_tag = (paper.source_id or paper.source or "").strip()
    if source_tag:
        tags.append({"tag": f"source:{source_tag}"})
    return tags


def _infer_repository(paper: Paper) -> str:
    src = (paper.source or "").strip().lower()
    if src in _REPOSITORY_BY_SOURCE:
        return _REPOSITORY_BY_SOURCE[src]
    return (paper.source_name or "").strip()


def build_item_payload(paper: Paper, collection_key: str) -> dict[str, Any]:
    """Build a schema-compliant Zotero v3 top-level item payload for a Paper/blog/companion pair."""
    if not isinstance(collection_key, str) or not collection_key.strip():
        raise ValueError("collection_key must be a non-empty string.")

    creators = _build_creators(paper.authors)
    tags = _build_item_tags(paper)
    date_str = (paper.published or "").strip()
    norm_doi = normalize_doi(paper.doi) or ""

    if paper.item_kind == "blog":
        payload: dict[str, Any] = {
            "itemType": "blogPost",
            "title": (paper.title or "").strip(),
            "blogTitle": (paper.source_name or "").strip(),
            "creators": creators,
            "url": canonicalize_url(paper.url),
            "date": date_str,
            "abstractNote": (paper.tldr or paper.abstract or "").strip()[:2000],
            "tags": tags,
            "collections": [collection_key],
        }
        if norm_doi:
            payload["DOI"] = norm_doi
        return payload

    if paper.item_kind == "companion_pair":
        aid = _paper_arxiv_id(paper)
        blog_url = _companion_blog_url(paper)
        if aid:
            primary_is_blog = bool(paper.url and extract_arxiv_id(paper.url) is None)
            if primary_is_blog:
                preprint_title = (paper.companion_title or paper.title or "").strip()
                blog_title = (paper.title or "").strip()
            else:
                preprint_title = (paper.title or paper.companion_title or "").strip()
                blog_title = (paper.companion_title or "").strip()

            source_name_norm = (paper.source_name or "").strip().casefold()
            if source_name_norm and paper.authors:
                preprint_authors = [
                    a
                    for a in paper.authors
                    if not isinstance(a, str) or a.strip().casefold() != source_name_norm
                ]
            else:
                preprint_authors = paper.authors
            preprint_creators = _build_creators(preprint_authors)

            extra_lines = [f"arXiv:{aid}"]
            if blog_url:
                if blog_title:
                    extra_lines.append(f"Companion Blog: {blog_title} ({blog_url})")
                else:
                    extra_lines.append(f"Companion Blog: {blog_url}")
            return {
                "itemType": "preprint",
                "title": preprint_title,
                "creators": preprint_creators,
                "repository": "arXiv",
                "archiveID": f"arXiv:{aid}",
                "DOI": norm_doi,
                "url": f"https://arxiv.org/abs/{aid}",
                "date": date_str,
                "abstractNote": (paper.abstract or paper.tldr or "").strip()[:2000],
                "extra": "\n".join(extra_lines),
                "tags": tags,
                "collections": [collection_key],
            }
        payload = {
            "itemType": "blogPost",
            "title": (paper.title or paper.companion_title or "").strip(),
            "blogTitle": (paper.source_name or "").strip(),
            "creators": creators,
            "url": canonicalize_url(paper.url),
            "date": date_str,
            "abstractNote": (paper.tldr or paper.abstract or "").strip()[:2000],
            "tags": tags,
            "collections": [collection_key],
        }
        if paper.companion_url:
            payload["extra"] = f"Companion URL: {canonicalize_url(paper.companion_url)}"
        if norm_doi:
            payload["DOI"] = norm_doi
        return payload

    aid = _paper_arxiv_id(paper)
    return {
        "itemType": "preprint",
        "title": (paper.title or "").strip(),
        "creators": creators,
        "repository": "arXiv" if aid else _infer_repository(paper),
        "archiveID": f"arXiv:{aid}" if aid else "",
        "DOI": norm_doi,
        "url": f"https://arxiv.org/abs/{aid}" if aid else canonicalize_url(paper.url),
        "date": date_str,
        "abstractNote": (paper.abstract or paper.tldr or "").strip()[:2000],
        "tags": tags,
        "collections": [collection_key],
    }


def build_child_note_payload(paper: Paper, parent_key: str) -> dict[str, Any]:
    """Build an HTML-escaped structured child note payload (strictly without ``collections``)."""
    if not isinstance(parent_key, str) or not parent_key.strip():
        raise ValueError("parent_key must be a non-empty string.")

    def _esc(value: str) -> str:
        return html.escape(value, quote=True)

    sections: list[str] = ["<h3>Daily Digest Summary</h3>"]

    meta_parts: list[str] = []
    if paper.action:
        meta_parts.append(f"<strong>Action:</strong> {_esc(paper.action)}")
    if paper.score is not None:
        meta_parts.append(f"<strong>Score:</strong> {float(paper.score):.3f}")
    meta_parts.append(f"<strong>Lane:</strong> {_esc(paper.lane)}")
    if paper.theme:
        meta_parts.append(f"<strong>Theme:</strong> {_esc(paper.theme)}")
    if meta_parts:
        sections.append(f"<p>{' | '.join(meta_parts)}</p>")

    companion_links: list[str] = []
    blog_url = _companion_blog_url(paper)
    if blog_url:
        companion_links.append(blog_url)
    if paper.companion_url:
        canon_comp = canonicalize_url(paper.companion_url)
        if canon_comp and canon_comp not in companion_links:
            companion_links.append(canon_comp)
    for link in companion_links:
        escaped_link = _esc(link)
        sections.append(
            f'<p><strong>Companion URL:</strong> <a href="{escaped_link}">{escaped_link}</a></p>'
        )

    if paper.tldr:
        sections.append(f"<p><strong>TL;DR:</strong> {_esc(paper.tldr)}</p>")
    if paper.mechanism:
        sections.append(f"<p><strong>Mechanism:</strong> {_esc(paper.mechanism)}</p>")
    if paper.evidence_and_caveats:
        sections.append(
            "<p><strong>Verified Evidence &amp; Caveats:</strong> "
            f"{_esc(paper.evidence_and_caveats)}</p>"
        )
    if paper.zotero_delta:
        sections.append(f"<p><strong>Zotero Delta:</strong> {_esc(paper.zotero_delta)}</p>")

    if paper.zotero_neighbors:
        neighbor_items = "".join(
            f"<li>[{_esc(n.key)}] {_esc(n.title)} ({float(n.similarity):.2f})</li>"
            for n in paper.zotero_neighbors
        )
        sections.append(
            f"<h4>Nearest Zotero Neighbors</h4><ul>{neighbor_items}</ul>"
        )

    return {
        "itemType": "note",
        "parentItem": parent_key.strip(),
        "note": "\n".join(sections),
        "tags": [{"tag": "daily-digest-summary"}],
    }


@dataclass
class LibraryDedupIndex:
    """Pre-write canonical deduplication index over existing Zotero items."""

    by_arxiv_id: dict[str, str] = field(default_factory=dict)
    by_doi: dict[str, str] = field(default_factory=dict)
    by_url: dict[str, str] = field(default_factory=dict)
    by_title: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_zotero_items(cls, items: list[dict[str, Any]]) -> LibraryDedupIndex:
        index = cls()
        for item in items:
            index.add_zotero_item(item)
        return index

    def add_zotero_item(self, item: dict[str, Any]) -> None:
        if not isinstance(item, dict):
            return
        raw_data = item.get("data")
        data: dict[str, Any] = raw_data if isinstance(raw_data, dict) else item
        item_type = data.get("itemType", "")
        if item_type in _NON_BIBLIOGRAPHIC_TYPES or data.get("deleted") is True:
            return
        key = str(item.get("key") or data.get("key") or "").strip()
        if not key:
            return

        extra = data.get("extra") if isinstance(data.get("extra"), str) else ""
        for raw_candidate in (
            data.get("url"),
            data.get("DOI"),
            data.get("archiveID"),
            extra,
        ):
            aid = extract_arxiv_id(raw_candidate)
            if aid:
                self.by_arxiv_id.setdefault(aid, key)

        norm_doi = normalize_doi(data.get("DOI"))
        if norm_doi:
            self.by_doi.setdefault(norm_doi, key)
        if extra:
            doi_match = _EXTRA_DOI_RE.search(extra)
            if doi_match:
                extra_doi = normalize_doi(doi_match.group(1))
                if extra_doi:
                    self.by_doi.setdefault(extra_doi, key)
            comp_match = _EXTRA_COMPANION_BLOG_RE.search(extra)
            if comp_match:
                comp_url = canonicalize_url(comp_match.group(1))
                if comp_url:
                    self.by_url.setdefault(comp_url, key)

        canon_url = canonicalize_url(data.get("url"))
        if canon_url:
            self.by_url.setdefault(canon_url, key)

        norm_title = normalize_title(data.get("title"))
        if norm_title:
            self.by_title.setdefault(norm_title, key)

    def add_paper(self, paper: Paper, key: str) -> None:
        aid = _paper_arxiv_id(paper)
        if aid:
            self.by_arxiv_id.setdefault(aid, key)
            self.by_url.setdefault(f"https://arxiv.org/abs/{aid}", key)

        norm_doi = normalize_doi(paper.doi)
        if norm_doi:
            self.by_doi.setdefault(norm_doi, key)

        canon_url = canonicalize_url(paper.url)
        if canon_url:
            self.by_url.setdefault(canon_url, key)

        blog_url = _companion_blog_url(paper)
        if blog_url:
            self.by_url.setdefault(blog_url, key)

        norm_title = normalize_title(paper.title)
        if norm_title:
            self.by_title.setdefault(norm_title, key)

    def find_duplicate(self, paper: Paper) -> tuple[str, str] | None:
        """Return ``(existing_key, match_reason)`` or ``None``.

        Title fallback is checked ONLY when the candidate has no arXiv ID, no DOI, and no URL.
        """
        aid = _paper_arxiv_id(paper)
        if aid and aid in self.by_arxiv_id:
            return self.by_arxiv_id[aid], f"arxiv:{aid}"

        norm_doi = normalize_doi(paper.doi)
        if norm_doi and norm_doi in self.by_doi:
            return self.by_doi[norm_doi], f"doi:{norm_doi}"

        canon_url = canonicalize_url(paper.url)
        if canon_url and canon_url in self.by_url:
            return self.by_url[canon_url], f"url:{canon_url}"

        blog_url = _companion_blog_url(paper)
        if blog_url and blog_url in self.by_url:
            return self.by_url[blog_url], f"url:{blog_url}"

        if not aid and not norm_doi and not canon_url:
            norm_title = normalize_title(paper.title)
            if norm_title and norm_title in self.by_title:
                return self.by_title[norm_title], f"title:{norm_title}"

        return None


def parse_selection(
    selection: str,
    total: int,
    must_read_indices: list[int] | None = None,
) -> list[int]:
    """Parse human confirm-before-save selection syntax into sorted unique 0-based indices.

    Supports ``"1,3,4"``, ``"1-3, 5"``, ``"all"``/``"a"``, ``"m"``/``"must"``/``"must-read"``,
    and ``"none"``/``"n"``/``""``. Raises ``ValueError`` on out-of-range or malformed inputs.
    """
    if total < 0:
        raise ValueError(f"total must be non-negative, got {total}.")
    if not isinstance(selection, str):
        raise ValueError("selection must be a string.")

    cleaned = selection.strip().lower()
    if cleaned in ("", "none", "n"):
        return []
    if cleaned in ("all", "a"):
        return list(range(total))

    def _validated_must_reads() -> list[int]:
        if not must_read_indices:
            return []
        valid: set[int] = set()
        for idx in must_read_indices:
            if not isinstance(idx, int) or idx < 0 or idx >= total:
                raise ValueError(
                    f"must_read_indices entry {idx!r} is out of range for total={total}."
                )
            valid.add(idx)
        return sorted(valid)

    if cleaned in ("m", "must", "must-read", "must_read"):
        return _validated_must_reads()

    selected: set[int] = set()
    for raw_token in cleaned.split(","):
        token = raw_token.strip()
        if not token:
            raise ValueError(f"Empty token in selection {selection!r}.")
        if token in ("m", "must", "must-read", "must_read"):
            selected.update(_validated_must_reads())
            continue
        if "-" in token:
            parts = [p.strip() for p in token.split("-")]
            if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
                raise ValueError(f"Invalid range token {token!r} in selection {selection!r}.")
            start, end = int(parts[0]), int(parts[1])
            if start < 1 or end < 1 or start > end or end > total:
                raise ValueError(
                    f"Selection range {start}-{end} is out of bounds for 1..{total}."
                )
            selected.update(range(start - 1, end))
            continue
        if not token.isdigit():
            raise ValueError(f"Invalid selection token {token!r} in {selection!r}.")
        num = int(token)
        if num < 1 or num > total:
            raise ValueError(f"Selection {num} is out of bounds for 1..{total}.")
        selected.add(num - 1)

    return sorted(selected)


@dataclass
class WriteBatchResult:
    transport: str
    intake_collection: str
    collection_key: str
    dry_run: bool
    created_keys: list[str] = field(default_factory=list)
    child_notes_created: int = 0
    skipped_duplicates: list[dict[str, str]] = field(default_factory=list)
    queued_path: str | None = None
    errors: list[str] = field(default_factory=list)


def _atomic_write_json(path: Path, payload: Any, *, mode: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        if mode is not None:
            os.fchmod(fd, mode)
        with os.fdopen(fd, "wb") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None:
            os.chmod(tmp_path, mode)
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _paper_from_dict(raw: dict[str, Any]) -> Paper:
    data = dict(raw)
    raw_neighbors = data.get("zotero_neighbors") or []
    data["zotero_neighbors"] = [
        n if isinstance(n, ZoteroNeighbor) else ZoteroNeighbor(**n)
        for n in raw_neighbors
    ]
    return Paper(**data)


def _extract_write_response_keys(
    resp_json: dict[str, Any],
    batch_len: int,
) -> tuple[dict[int, str], list[str]]:
    created_by_index: dict[int, str] = {}
    errors: list[str] = []

    successful = resp_json.get("successful") or {}
    if isinstance(successful, dict):
        for idx_str, obj in successful.items():
            try:
                idx = int(idx_str)
            except (TypeError, ValueError):
                continue
            if isinstance(obj, dict) and obj.get("key"):
                created_by_index[idx] = str(obj["key"])
            elif isinstance(obj, str) and obj.strip():
                created_by_index[idx] = obj.strip()

    for bucket_name in ("success", "unchanged"):
        bucket = resp_json.get(bucket_name) or {}
        if isinstance(bucket, dict):
            for idx_str, key_val in bucket.items():
                try:
                    idx = int(idx_str)
                except (TypeError, ValueError):
                    continue
                if idx not in created_by_index and isinstance(key_val, str) and key_val.strip():
                    created_by_index[idx] = key_val.strip()

    failed = resp_json.get("failed") or {}
    if isinstance(failed, dict):
        for idx_str, err_info in sorted(failed.items()):
            if isinstance(err_info, dict):
                code = err_info.get("code", "?")
                msg = err_info.get("message", "unknown error")
                errors.append(f"index {idx_str}: HTTP {code} - {msg}")
            else:
                errors.append(f"index {idx_str}: {err_info}")

    for idx in range(batch_len):
        if idx not in created_by_index and str(idx) not in (failed if isinstance(failed, dict) else {}):
            errors.append(f"index {idx}: missing key in Zotero write response")

    return created_by_index, errors


def _local_authorize_url(local_api_url: str) -> str:
    parsed = urlsplit(local_api_url)
    path = parsed.path.rstrip("/")
    api_idx = path.find("/api")
    prefix = path[: api_idx + 4] if api_idx >= 0 else "/api"
    return f"{parsed.scheme}://{parsed.netloc}{prefix}/local/authorize"


def _normalize_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


class SafeZoteroWriter:
    """HTTP-only, idempotent, non-poisoning Zotero write-back client."""

    def __init__(
        self,
        *,
        user_id: str | int | None = None,
        api_key: str | None = None,
        intake_collection: str = DEFAULT_INTAKE_COLLECTION,
        ignore_path: list[str] | None = None,
        include_path: list[str] | None = None,
        local_api_url: str = DEFAULT_LOCAL_API_URL,
        web_api_base: str = DEFAULT_WEB_API_BASE,
        local_token_path: str | Path = DEFAULT_LOCAL_TOKEN_PATH,
        pending_queue_path: str | Path = DEFAULT_PENDING_QUEUE_PATH,
        app_name: str = DEFAULT_APP_NAME,
        local_probe_timeout: float = LOCAL_PROBE_TIMEOUT_SECONDS,
        request_timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
        local_transport: httpx.BaseTransport | None = None,
        web_transport: httpx.BaseTransport | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.user_id = _normalize_optional_str(user_id)
        self.api_key = _normalize_optional_str(api_key)
        self.intake_collection = _normalize_collection_path(intake_collection)
        self.ignore_path = _normalize_pattern_list(ignore_path) or None
        self.include_path = _normalize_pattern_list(include_path) or None
        self.local_api_url = local_api_url.rstrip("/")
        self.web_api_base = web_api_base.rstrip("/")
        self.local_token_path = Path(local_token_path).expanduser()
        self.pending_queue_path = Path(pending_queue_path).expanduser()
        self.app_name = app_name
        self.local_probe_timeout = local_probe_timeout
        self.request_timeout = request_timeout
        self._local_transport = local_transport if local_transport is not None else transport
        self._web_transport = web_transport if web_transport is not None else transport
        self._sleep_fn = sleep_fn
        self._local_server_id: str | None = None
        self._local_token: str | None = None
        self._local_token_server_id: str | None = None
        self._backoff_until: float = 0.0

        ensure_intake_isolation(self.intake_collection, self.ignore_path, self.include_path)

    @classmethod
    def from_config(cls, config: Any, **overrides: Any) -> SafeZoteroWriter:
        zot_cfg = config.zotero
        wb_cfg = zot_cfg.get("write_back") if hasattr(zot_cfg, "get") else getattr(zot_cfg, "write_back", None)
        kwargs: dict[str, Any] = {
            "user_id": zot_cfg.get("user_id") if hasattr(zot_cfg, "get") else getattr(zot_cfg, "user_id", None),
            "api_key": zot_cfg.get("api_key") if hasattr(zot_cfg, "get") else getattr(zot_cfg, "api_key", None),
            "ignore_path": zot_cfg.get("ignore_path") if hasattr(zot_cfg, "get") else getattr(zot_cfg, "ignore_path", None),
            "include_path": zot_cfg.get("include_path") if hasattr(zot_cfg, "get") else getattr(zot_cfg, "include_path", None),
        }
        if wb_cfg is not None:
            for key in ("intake_collection", "local_api_url", "local_token_path", "pending_queue_path"):
                val = wb_cfg.get(key) if hasattr(wb_cfg, "get") else getattr(wb_cfg, key, None)
                if val is not None:
                    kwargs[key] = val
        kwargs.update(overrides)
        return cls(**kwargs)

    def _base_url_for(self, transport_mode: str) -> str:
        if transport_mode == "local_api":
            return self.local_api_url
        if not self.user_id:
            raise ValueError("Zotero web_api transport requires a non-empty user_id.")
        return f"{self.web_api_base}/users/{self.user_id}"

    def _make_client(self, transport_mode: str, *, timeout: float | None = None) -> httpx.Client:
        http_transport = (
            self._local_transport if transport_mode == "local_api" else self._web_transport
        )
        headers: dict[str, str] = {"Zotero-API-Version": ZOTERO_API_VERSION}
        if transport_mode == "web_api" and self.api_key:
            headers["Zotero-API-Key"] = self.api_key
        return httpx.Client(
            transport=http_transport,
            headers=headers,
            timeout=timeout if timeout is not None else self.request_timeout,
            follow_redirects=True,
        )

    def _wait_for_backoff(self) -> None:
        remaining = self._backoff_until - time.monotonic()
        if remaining > 0:
            self._sleep_fn(remaining)
            self._backoff_until = 0.0

    def _record_backoff(self, headers: httpx.Headers) -> None:
        backoff = _parse_delay_seconds(headers.get("Backoff"))
        if backoff is not None and backoff > 0:
            self._backoff_until = max(self._backoff_until, time.monotonic() + min(backoff, 60.0))

    def detect_transport(self) -> str:
        """Select write transport: Zotero 10+ Local HTTP API -> Web API v3 -> pending JSON queue."""
        try:
            with self._make_client("local_api", timeout=self.local_probe_timeout) as client:
                resp = client.get(
                    f"{self.local_api_url}/collections",
                    params={"limit": 1},
                )
            if resp.status_code == 200:
                server_id = resp.headers.get("Zotero-Server-ID")
                if server_id:
                    self._local_server_id = server_id.strip()
                    logger.info("Detected Zotero 10+ Local HTTP API")
                    return "local_api"
                logger.debug(
                    "Local Zotero API responded 200 without Zotero-Server-ID (read-only pre-Zotero 10)."
                )
        except httpx.HTTPError as exc:
            logger.debug(f"Local Zotero API probe did not connect: {type(exc).__name__}")

        if self.user_id and self.api_key:
            logger.info("Using Zotero Web API v3 transport")
            return "web_api"

        logger.info("No live Zotero write API available; falling back to pending JSON queue")
        return "pending_queue"

    def _load_cached_local_token(self) -> str | None:
        if not self.local_token_path.exists():
            return None
        try:
            raw = json.loads(self.local_token_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(raw, dict):
            return None
        token = raw.get("key")
        if not isinstance(token, str) or not token.strip():
            return None
        if not raw.get("remember", True):
            return None
        cached_server = raw.get("server_id")
        if self._local_server_id and cached_server and cached_server != self._local_server_id:
            return None
        return token.strip()

    def _save_cached_local_token(self, token: str, *, remember: bool) -> None:
        if not remember:
            return
        payload = {
            "server_id": self._local_server_id,
            "key": token,
            "remember": True,
            "saved_at": datetime.now(timezone.utc).isoformat(),
        }
        try:
            _atomic_write_json(self.local_token_path, payload, mode=0o600)
        except OSError as exc:
            logger.warning(
                f"Could not save local Zotero token cache to {self.local_token_path} "
                f"({type(exc).__name__}: {exc}); continuing with in-memory token."
            )

    def _ensure_local_server_id(self, client: httpx.Client) -> str | None:
        if self._local_server_id:
            return self._local_server_id
        probe = self._request_with_retry(
            client,
            "GET",
            f"{self.local_api_url}/collections",
            params={"limit": 1},
        )
        server_id = probe.headers.get("Zotero-Server-ID")
        if server_id:
            self._local_server_id = server_id.strip()
        return self._local_server_id

    def _ensure_local_write_token(
        self,
        client: httpx.Client,
        *,
        force_refresh: bool = False,
    ) -> str:
        self._ensure_local_server_id(client)

        if not force_refresh:
            if self._local_token and (
                not self._local_server_id
                or not self._local_token_server_id
                or self._local_token_server_id == self._local_server_id
            ):
                return self._local_token
            cached = self._load_cached_local_token()
            if cached:
                self._local_token = cached
                self._local_token_server_id = self._local_server_id
                return cached
        else:
            self._local_token = None
            self._local_token_server_id = None

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._local_server_id:
            headers["Zotero-Server-ID"] = self._local_server_id

        auth_url = _local_authorize_url(self.local_api_url)
        resp = self._request_with_retry(
            client,
            "POST",
            auth_url,
            headers=headers,
            json_body={"appName": self.app_name, "remember": True},
            transport_mode="local_api",
        )
        if resp.status_code == 403:
            raise PermissionError("Zotero local write authorization was denied by the user.")
        if resp.status_code >= 400:
            raise ZoteroWriteError(
                f"Zotero local authorization failed with HTTP {resp.status_code}.",
                status_code=resp.status_code,
            )

        data = resp.json()
        token = data.get("key") or data.get("token")
        if not isinstance(token, str) or not token.strip():
            raise ValueError("Zotero local authorization response did not contain a valid key.")
        token = token.strip()
        remember = bool(data.get("remember", True))
        self._local_token = token
        self._local_token_server_id = self._local_server_id
        if remember:
            self._save_cached_local_token(token, remember=True)
        elif force_refresh:
            try:
                self.local_token_path.unlink(missing_ok=True)
            except OSError:
                pass
        return token

    def _request_with_retry(
        self,
        client: httpx.Client,
        method: str,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        json_body: Any = None,
        transport_mode: str | None = None,
    ) -> httpx.Response:
        retrying = Retrying(
            retry=retry_if_exception(_is_retryable_zotero_error),
            wait=_ZoteroWaitStrategy(),
            stop=stop_after_attempt(4),
            sleep=self._sleep_fn,
            reraise=True,
        )

        is_write_method = method.upper() in ("POST", "PUT", "PATCH", "DELETE")
        is_local_write = is_write_method and (
            transport_mode == "local_api"
            or url.startswith(self.local_api_url)
            or url == _local_authorize_url(self.local_api_url)
        )

        def _do_request() -> httpx.Response:
            self._wait_for_backoff()
            req_kwargs: dict[str, Any] = {}
            if params is not None:
                req_kwargs["params"] = params
            req_headers = dict(headers) if headers is not None else {}
            if is_local_write and self._local_server_id and "Zotero-Server-ID" not in req_headers:
                req_headers["Zotero-Server-ID"] = self._local_server_id
            if req_headers:
                req_kwargs["headers"] = req_headers
            if json_body is not None:
                req_kwargs["content"] = json.dumps(json_body, ensure_ascii=False).encode("utf-8")
            response = client.request(method, url, **req_kwargs)
            self._record_backoff(response.headers)
            code = response.status_code
            if code in _TRANSIENT_HTTP_STATUSES or code >= 500:
                raise _TransientZoteroError(
                    f"Transient Zotero HTTP {code} on {method} {url}",
                    status_code=code,
                    retry_after=_extract_retry_after(response.headers),
                )
            return response

        return retrying(_do_request)

    def _fetch_paginated(
        self,
        client: httpx.Client,
        url: str,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        next_url: str | None = url
        first_page = True
        visited: set[str] = set()

        while next_url and next_url not in visited:
            visited.add(next_url)
            resp = self._request_with_retry(
                client,
                "GET",
                next_url,
                params={"limit": READ_PAGE_LIMIT} if first_page else None,
            )
            first_page = False
            if resp.status_code >= 400:
                raise ZoteroWriteError(
                    f"Zotero GET {next_url} failed with HTTP {resp.status_code}.",
                    status_code=resp.status_code,
                )
            page_data = resp.json()
            if isinstance(page_data, list):
                results.extend(page_data)
            next_url = _parse_next_link(resp.headers.get("Link"), str(resp.url))

        return results

    def _fetch_all_collections(
        self,
        client: httpx.Client,
        transport_mode: str,
    ) -> list[dict[str, Any]]:
        base = self._base_url_for(transport_mode)
        return self._fetch_paginated(client, f"{base}/collections")

    def _fetch_all_items(
        self,
        client: httpx.Client,
        transport_mode: str,
    ) -> list[dict[str, Any]]:
        base = self._base_url_for(transport_mode)
        return self._fetch_paginated(client, f"{base}/items")

    def _post_json_batch(
        self,
        client: httpx.Client,
        transport_mode: str,
        endpoint: str,
        payloads: list[dict[str, Any]],
        *,
        write_token: str,
    ) -> httpx.Response:
        if len(payloads) > MAX_WRITE_BATCH_SIZE:
            raise ValueError(
                f"Batch size {len(payloads)} exceeds Zotero v3 limit of {MAX_WRITE_BATCH_SIZE}."
            )
        base = self._base_url_for(transport_mode)
        url = f"{base}/{endpoint.lstrip('/')}"

        def _headers(local_token: str | None) -> dict[str, str]:
            hdrs = {
                "Content-Type": "application/json",
                "Zotero-Write-Token": write_token,
            }
            if transport_mode == "local_api":
                if self._local_server_id:
                    hdrs["Zotero-Server-ID"] = self._local_server_id
                if local_token:
                    hdrs["Authorization"] = f"Bearer {local_token}"
            return hdrs

        local_token: str | None = None
        if transport_mode == "local_api":
            local_token = self._ensure_local_write_token(client)

        resp = self._request_with_retry(
            client,
            "POST",
            url,
            headers=_headers(local_token),
            json_body=payloads,
            transport_mode=transport_mode,
        )

        # Zotero 10+ local single-use or revoked tokens return 401: re-authorize once and replay
        # with the identical deterministic Zotero-Write-Token.
        if transport_mode == "local_api" and resp.status_code == 401:
            local_token = self._ensure_local_write_token(client, force_refresh=True)
            resp = self._request_with_retry(
                client,
                "POST",
                url,
                headers=_headers(local_token),
                json_body=payloads,
                transport_mode=transport_mode,
            )

        return resp

    def _find_collection_key(
        self,
        collections: list[dict[str, Any]],
        collection_path: str,
    ) -> str | None:
        by_parent_name = _index_collections(collections)
        parent: str | bool = False
        for segment in _normalize_collection_path(collection_path).split("/"):
            found = by_parent_name.get((parent, segment))
            if not found:
                return None
            parent = found
        return parent if isinstance(parent, str) else None

    def _post_collections_in_chunks(
        self,
        client: httpx.Client,
        transport_mode: str,
        collection_payloads: list[dict[str, Any]],
    ) -> list[str]:
        """POST collection payloads in <= 50 chunks, enforcing boolean False for root parentCollection."""
        normalized_payloads: list[dict[str, Any]] = []
        for col in collection_payloads:
            name = col.get("name")
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Collection payload must include a non-empty 'name'.")
            raw_parent = col.get("parentCollection", False)
            if raw_parent in ("", None, False):
                parent_val: str | bool = False
            elif isinstance(raw_parent, str):
                parent_val = raw_parent.strip() or False
            else:
                raise ValueError(f"Invalid parentCollection value: {raw_parent!r}")
            normalized_payloads.append({"name": name.strip(), "parentCollection": parent_val})

        created_keys: list[str] = []
        for start in range(0, len(normalized_payloads), MAX_WRITE_BATCH_SIZE):
            chunk = normalized_payloads[start : start + MAX_WRITE_BATCH_SIZE]
            write_token = compute_write_token("create_collections", chunk)
            resp = self._post_json_batch(
                client,
                transport_mode,
                "collections",
                chunk,
                write_token=write_token,
            )
            if resp.status_code == 412:
                # Write token already committed on a prior attempt: reconcile via GET /collections.
                refreshed = _index_collections(self._fetch_all_collections(client, transport_mode))
                for entry in chunk:
                    recovered = refreshed.get((entry["parentCollection"], entry["name"]))
                    if not recovered:
                        raise ZoteroWriteError(
                            f"Collection '{entry['name']}' returned HTTP 412 and was not found on refresh.",
                            status_code=412,
                        )
                    created_keys.append(recovered)
                continue
            if resp.status_code >= 400:
                raise ZoteroWriteError(
                    f"Failed to create Zotero collection(s): HTTP {resp.status_code}.",
                    status_code=resp.status_code,
                )
            created_map, errs = _extract_write_response_keys(resp.json(), len(chunk))
            if len(created_map) != len(chunk):
                raise ZoteroWriteError(
                    f"Failed to create Zotero collection(s): {'; '.join(errs)}"
                )
            for idx in range(len(chunk)):
                created_keys.append(created_map[idx])
        return created_keys

    def _ensure_collection_path(
        self,
        client: httpx.Client,
        transport_mode: str,
        collections: list[dict[str, Any]],
        collection_path: str,
    ) -> str:
        by_parent_name = _index_collections(collections)
        parent: str | bool = False

        for segment in _normalize_collection_path(collection_path).split("/"):
            existing = by_parent_name.get((parent, segment))
            if existing:
                parent = existing
                continue

            created_keys = self._post_collections_in_chunks(
                client,
                transport_mode,
                [{"name": segment, "parentCollection": parent}],
            )
            created_key = created_keys[0]
            by_parent_name[(parent, segment)] = created_key
            parent = created_key

        assert isinstance(parent, str)
        return parent

    def _enqueue_pending_items(
        self,
        papers: list[Paper],
        *,
        attach_summary_note: bool,
        dry_run: bool,
    ) -> WriteBatchResult:
        existing_entries: list[dict[str, Any]] = []
        if self.pending_queue_path.exists():
            try:
                loaded = json.loads(self.pending_queue_path.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    existing_entries = [e for e in loaded if isinstance(e, dict)]
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning(f"Could not read existing pending queue at {self.pending_queue_path}: {exc}")

        dedup_index = LibraryDedupIndex()
        for idx, entry in enumerate(existing_entries):
            raw_paper = entry.get("paper")
            if isinstance(raw_paper, dict):
                try:
                    dedup_index.add_paper(_paper_from_dict(raw_paper), f"queued:{idx}")
                except TypeError:
                    pass

        skipped: list[dict[str, str]] = []
        new_entries: list[dict[str, Any]] = []
        payloads_to_validate: list[dict[str, Any]] = []
        now_iso = datetime.now(timezone.utc).isoformat()

        for paper in papers:
            dup = dedup_index.find_duplicate(paper)
            if dup is not None:
                existing_key, matched_by = dup
                skipped.append(
                    {
                        "title": paper.title,
                        "url": paper.url,
                        "existing_key": existing_key,
                        "matched_by": matched_by,
                    }
                )
                continue

            item_payload = build_item_payload(paper, "PENDING0")
            payloads_to_validate.append(item_payload)
            if attach_summary_note:
                payloads_to_validate.append(build_child_note_payload(paper, "PENDING0"))

            dedup_index.add_paper(paper, f"pending:{len(new_entries)}")
            new_entries.append(
                {
                    "canonical_key": _paper_canonical_key(paper),
                    "intake_collection": self.intake_collection,
                    "attach_summary_note": attach_summary_note,
                    "queued_at": now_iso,
                    "paper": asdict(paper),
                }
            )

        _assert_valid_payloads(payloads_to_validate)

        if dry_run:
            return WriteBatchResult(
                transport="pending_queue",
                intake_collection=self.intake_collection,
                collection_key="",
                dry_run=True,
                created_keys=[],
                child_notes_created=0,
                skipped_duplicates=skipped,
                queued_path=None,
                errors=[],
            )

        combined = existing_entries + new_entries
        _atomic_write_json(self.pending_queue_path, combined)
        return WriteBatchResult(
            transport="pending_queue",
            intake_collection=self.intake_collection,
            collection_key="",
            dry_run=False,
            created_keys=[],
            child_notes_created=0,
            skipped_duplicates=skipped,
            queued_path=str(self.pending_queue_path),
            errors=[],
        )

    def write_items(
        self,
        papers: list[Paper],
        *,
        dry_run: bool = False,
        attach_summary_note: bool = True,
    ) -> WriteBatchResult:
        """Deduplicate, schema-validate, and write ``papers`` to the isolated intake collection."""
        ensure_intake_isolation(self.intake_collection, self.ignore_path, self.include_path)

        transport_mode = self.detect_transport()
        if transport_mode == "pending_queue":
            return self._enqueue_pending_items(
                papers,
                attach_summary_note=attach_summary_note,
                dry_run=dry_run,
            )

        with self._make_client(transport_mode) as client:
            collections = self._fetch_all_collections(client, transport_mode)
            existing_items = self._fetch_all_items(client, transport_mode)
            dedup_index = LibraryDedupIndex.from_zotero_items(existing_items)

            skipped_duplicates: list[dict[str, str]] = []
            unique_papers: list[tuple[Paper, str]] = []
            for paper in papers:
                dup = dedup_index.find_duplicate(paper)
                if dup is not None:
                    existing_key, matched_by = dup
                    skipped_duplicates.append(
                        {
                            "title": paper.title,
                            "url": paper.url,
                            "existing_key": existing_key,
                            "matched_by": matched_by,
                        }
                    )
                    continue
                ck = _paper_canonical_key(paper)
                dedup_index.add_paper(paper, f"batch:{len(unique_papers)}")
                unique_papers.append((paper, ck))

            existing_col_key = self._find_collection_key(collections, self.intake_collection) or ""

            if dry_run:
                validation_col_key = existing_col_key or "DRYRUN00"
                validation_payloads: list[dict[str, Any]] = []
                for paper, _ in unique_papers:
                    validation_payloads.append(build_item_payload(paper, validation_col_key))
                    if attach_summary_note:
                        validation_payloads.append(build_child_note_payload(paper, "DRYRUN00"))
                _assert_valid_payloads(validation_payloads)
                return WriteBatchResult(
                    transport=transport_mode,
                    intake_collection=self.intake_collection,
                    collection_key=existing_col_key,
                    dry_run=True,
                    created_keys=[],
                    child_notes_created=0,
                    skipped_duplicates=skipped_duplicates,
                    queued_path=None,
                    errors=[],
                )

            if not unique_papers:
                return WriteBatchResult(
                    transport=transport_mode,
                    intake_collection=self.intake_collection,
                    collection_key=existing_col_key,
                    dry_run=False,
                    created_keys=[],
                    child_notes_created=0,
                    skipped_duplicates=skipped_duplicates,
                    queued_path=None,
                    errors=[],
                )

            collection_key = self._ensure_collection_path(
                client,
                transport_mode,
                collections,
                self.intake_collection,
            )

            item_payloads = [build_item_payload(paper, collection_key) for paper, _ in unique_papers]
            _assert_valid_payloads(item_payloads)

            created_pairs: list[tuple[Paper, str]] = []
            created_keys: list[str] = []
            errors: list[str] = []

            for start in range(0, len(item_payloads), MAX_WRITE_BATCH_SIZE):
                chunk_papers = unique_papers[start : start + MAX_WRITE_BATCH_SIZE]
                chunk_payloads = item_payloads[start : start + MAX_WRITE_BATCH_SIZE]
                chunk_keys = [ck for _, ck in chunk_papers]
                write_token = compute_write_token(
                    "create_items",
                    chunk_payloads,
                    canonical_keys=chunk_keys,
                )
                resp = self._post_json_batch(
                    client,
                    transport_mode,
                    "items",
                    chunk_payloads,
                    write_token=write_token,
                )
                if resp.status_code == 412:
                    # Write token already committed on an earlier timed-out attempt: reconcile via GET.
                    refreshed_index = LibraryDedupIndex.from_zotero_items(
                        self._fetch_all_items(client, transport_mode)
                    )
                    for paper, _ in chunk_papers:
                        found = refreshed_index.find_duplicate(paper)
                        if found is not None:
                            created_keys.append(found[0])
                            created_pairs.append((paper, found[0]))
                        else:
                            errors.append(f"HTTP 412 reconciliation missed '{paper.title}'")
                    continue
                if resp.status_code >= 400:
                    raise ZoteroWriteError(
                        f"Zotero POST /items failed with HTTP {resp.status_code}.",
                        status_code=resp.status_code,
                    )

                created_by_idx, batch_errors = _extract_write_response_keys(
                    resp.json(), len(chunk_payloads)
                )
                errors.extend(batch_errors)
                for idx, (paper, _) in enumerate(chunk_papers):
                    if idx in created_by_idx:
                        key = created_by_idx[idx]
                        created_keys.append(key)
                        created_pairs.append((paper, key))

            child_notes_created = 0
            if attach_summary_note and created_pairs:
                note_payloads = [
                    build_child_note_payload(paper, parent_key)
                    for paper, parent_key in created_pairs
                ]
                _assert_valid_payloads(note_payloads)

                for start in range(0, len(note_payloads), MAX_WRITE_BATCH_SIZE):
                    note_chunk = note_payloads[start : start + MAX_WRITE_BATCH_SIZE]
                    parent_keys = [
                        parent_key for _, parent_key in created_pairs[start : start + MAX_WRITE_BATCH_SIZE]
                    ]
                    note_token = compute_write_token(
                        "create_notes",
                        note_chunk,
                        canonical_keys=parent_keys,
                    )
                    note_resp = self._post_json_batch(
                        client,
                        transport_mode,
                        "items",
                        note_chunk,
                        write_token=note_token,
                    )
                    if note_resp.status_code == 412:
                        # Already committed on prior attempt.
                        child_notes_created += len(note_chunk)
                        continue
                    if note_resp.status_code >= 400:
                        raise ZoteroWriteError(
                            f"Zotero POST /items (child notes) failed with HTTP {note_resp.status_code}.",
                            status_code=note_resp.status_code,
                        )
                    note_keys, note_errors = _extract_write_response_keys(
                        note_resp.json(), len(note_chunk)
                    )
                    child_notes_created += len(note_keys)
                    errors.extend(note_errors)

            return WriteBatchResult(
                transport=transport_mode,
                intake_collection=self.intake_collection,
                collection_key=collection_key,
                dry_run=False,
                created_keys=created_keys,
                child_notes_created=child_notes_created,
                skipped_duplicates=skipped_duplicates,
                queued_path=None,
                errors=errors,
            )

    def flush_pending_queue(self, *, dry_run: bool = False) -> WriteBatchResult | None:
        """Flush previously queued offline items once a live Zotero transport becomes reachable."""
        if not self.pending_queue_path.exists():
            return None
        try:
            entries = json.loads(self.pending_queue_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Corrupt pending queue file at {self.pending_queue_path}: {exc}") from exc
        if not isinstance(entries, list) or not entries:
            return None

        if self.detect_transport() == "pending_queue":
            return None

        papers = [_paper_from_dict(entry["paper"]) for entry in entries if isinstance(entry, dict) and isinstance(entry.get("paper"), dict)]
        attach_notes = any(bool(entry.get("attach_summary_note", True)) for entry in entries if isinstance(entry, dict))
        result = self.write_items(papers, dry_run=dry_run, attach_summary_note=attach_notes)
        if not dry_run and not result.errors and result.transport in ("local_api", "web_api"):
            _atomic_write_json(self.pending_queue_path, [])
        return result


def _index_collections(collections: list[dict[str, Any]]) -> dict[tuple[str | bool, str], str]:
    mapping: dict[tuple[str | bool, str], str] = {}
    for col in collections:
        if not isinstance(col, dict):
            continue
        raw_data = col.get("data")
        data: dict[str, Any] = raw_data if isinstance(raw_data, dict) else col
        key = str(col.get("key") or data.get("key") or "").strip()
        name = str(data.get("name") or "").strip()
        raw_parent = data.get("parentCollection")
        parent: str | bool = raw_parent.strip() if isinstance(raw_parent, str) and raw_parent.strip() else False
        if key and name:
            mapping[(parent, name)] = key
    return mapping
