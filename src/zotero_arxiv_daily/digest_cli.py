"""Local digest staging, grounding verification, Zotero write-back, and arXiv HTML cleaning CLI."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import time
from typing import Any, Literal
import urllib.parse

import feedparser
from loguru import logger
from omegaconf import DictConfig, OmegaConf, open_dict
from pyzotero import zotero
import requests
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from .canonical import (
    canonical_key,
    clean_zotero_note,
    extract_arxiv_id,
    is_generic_arxiv_tag,
    is_substantive_zotero_note,
    merge_companion_items,
)
from .construct_email import render_radar_email
from .executor import (
    _build_zotero_by_key,
    _cfg_int,
    _paper_lookup_key,
    filter_corpus,
    normalize_path_patterns,
    serialize_radar_item,
)
from .protocol import CorpusPaper, Paper, RankedDigest, ZoteroNeighbor
from .reranker import get_reranker_cls
from .reranker.base import BaseReranker
from .retriever.arxiv_retriever import _entry_to_arxiv_result, _normalize_arxiv_entry_id
from .retriever.blog_retriever import BlogRetriever
from .summary import build_radar_digest, render_radar_markdown, verify_radar_grounding
from .zotero_writer import DEFAULT_INTAKE_COLLECTION, SafeZoteroWriter, parse_selection

DEFAULT_CATEGORIES = ("cs.AI", "cs.CV", "cs.LG", "cs.CL")
ARXIV_API_URL = "https://export.arxiv.org/api/query"
REFERENCES_HEADING_RE = re.compile(
    r"\n#{1,3}\s*(?:\d+\.?\s*)?(?:References|Bibliography)\s*\n",
    flags=re.IGNORECASE,
)
_ZOTERO_API_ITEM_TYPES = "conferencePaper || journalArticle || preprint || blogPost || webpage"
_ZOTERO_NON_BIBLIOGRAPHIC_TYPES = frozenset({"note", "attachment", "annotation"})
_ZOTERO_TITLE_ONLY_TYPES = frozenset({"blogPost", "webpage"})


def _is_retryable_http_error(exc: BaseException) -> bool:
    if isinstance(exc, ValueError):
        return False
    response = getattr(exc, "response", None)
    status_code = getattr(response, "status_code", None)
    if isinstance(status_code, int) and 400 <= status_code < 500 and status_code not in (408, 409, 429):
        return False
    return True


def _build_collection_path(col_id: Any, col_map: dict[Any, tuple[str, Any]]) -> str:
    name, parent_id = col_map[col_id]
    if parent_id and parent_id in col_map:
        return f"{_build_collection_path(parent_id, col_map)}/{name}"
    return name


def _parse_zotero_timestamp(raw_date: str | None) -> datetime:
    clean_date = (raw_date or "1970-01-01 00:00:00").replace("T", " ").rstrip("Z").strip()
    try:
        return datetime.strptime(clean_date[:19], "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return datetime(1970, 1, 1)


def _group_substantive_api_notes(raw_notes: list[Any]) -> dict[str, list[str]]:
    notes_by_parent: dict[str, list[str]] = {}
    for note_item in raw_notes or []:
        if not isinstance(note_item, dict):
            continue
        ndata = note_item.get("data", {})
        if not isinstance(ndata, dict) or ndata.get("itemType") != "note":
            continue
        parent_key = str(ndata.get("parentItem") or "").strip()
        raw_note = ndata.get("note") or ""
        if parent_key and isinstance(raw_note, str) and is_substantive_zotero_note(raw_note):
            cleaned = clean_zotero_note(raw_note)
            if cleaned:
                notes_by_parent.setdefault(parent_key, []).append(cleaned)
    return notes_by_parent


def _parse_zotero_api_items(
    raw_items: list[Any],
    raw_notes: list[Any],
    col_map: dict[Any, tuple[str, Any]],
) -> tuple[list[CorpusPaper], list[dict[str, Any]]]:
    notes_by_parent = _group_substantive_api_notes(raw_notes)
    corpus_objs: list[CorpusPaper] = []
    records: list[dict[str, Any]] = []

    for item in raw_items or []:
        if not isinstance(item, dict):
            continue
        data = item.get("data", {})
        if not isinstance(data, dict):
            continue
        item_type = str(data.get("itemType") or "").strip()
        if item_type in _ZOTERO_NON_BIBLIOGRAPHIC_TYPES:
            continue

        title = str(data.get("title") or "").strip()
        abstract = str(data.get("abstractNote") or "").strip()
        if not abstract and not (item_type in _ZOTERO_TITLE_ONLY_TYPES and title):
            continue

        dt = _parse_zotero_timestamp(data.get("dateAdded"))
        item_key = str(item.get("key") or data.get("key") or "").strip()
        url = str(data.get("url") or "").strip()
        doi = str(data.get("DOI") or "").strip()
        paths = sorted(
            _build_collection_path(ckey, col_map)
            for ckey in (data.get("collections") or [])
            if ckey in col_map
        )
        tags = sorted(
            {
                t["tag"].strip()
                for t in (data.get("tags") or [])
                if isinstance(t, dict)
                and isinstance(t.get("tag"), str)
                and t["tag"].strip()
                and not is_generic_arxiv_tag(t["tag"])
            }
        )
        notes = sorted(set(notes_by_parent.get(item_key, []))) if item_key else []
        resolved_type = item_type or "preprint"

        corpus_objs.append(
            CorpusPaper(
                title=title,
                abstract=abstract,
                added_date=dt,
                paths=paths,
                key=item_key,
                item_type=resolved_type,
                url=url,
                doi=doi,
                tags=tags,
                notes=notes,
            )
        )
        records.append(
            {
                "key": item_key,
                "itemType": resolved_type,
                "title": title,
                "abstract": abstract,
                "url": url,
                "doi": doi,
                "dateAdded": dt.strftime("%Y-%m-%d %H:%M:%S"),
                "paths": paths,
                "tags": tags,
                "notes": notes,
            }
        )

    records.sort(key=lambda r: r["dateAdded"], reverse=True)
    return corpus_objs, records


def load_zotero_corpus_sqlite(sqlite_path: Path) -> tuple[list[CorpusPaper], list[dict[str, Any]]]:
    """Read bibliographic items, collection paths, tags, URLs/DOIs, and substantive notes from Zotero SQLite."""
    if not sqlite_path.exists():
        raise FileNotFoundError(f"Zotero SQLite database not found at {sqlite_path}")

    uri = f"file:{sqlite_path.resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        cur = conn.cursor()
        tables = {
            row[0]
            for row in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        field_ids = {
            name: fid
            for fid, name in cur.execute("SELECT fieldID, fieldName FROM fields").fetchall()
        }

        cols_raw = cur.execute(
            "SELECT collectionID, collectionName, parentCollectionID FROM collections"
        ).fetchall()
        col_map = {cid: (name, pid) for cid, name, pid in cols_raw}

        item_cols: dict[int, list[str]] = {}
        for iid, cid in cur.execute("SELECT itemID, collectionID FROM collectionItems").fetchall():
            if cid in col_map:
                item_cols.setdefault(iid, []).append(_build_collection_path(cid, col_map))

        item_tags: dict[int, list[str]] = {}
        for iid, tname in cur.execute(
            "SELECT it.itemID, t.name FROM itemTags it JOIN tags t ON it.tagID = t.tagID"
        ).fetchall():
            if isinstance(tname, str) and tname.strip() and not is_generic_arxiv_tag(tname):
                item_tags.setdefault(iid, []).append(tname.strip())

        def _load_optional_field(field_name: str) -> dict[int, str]:
            fid = field_ids.get(field_name)
            if fid is None:
                return {}
            return {
                iid: str(val).strip()
                for iid, val in cur.execute(
                    """
                    SELECT id.itemID, idv.value
                    FROM itemData id
                    JOIN itemDataValues idv ON id.valueID = idv.valueID
                    WHERE id.fieldID = ? AND idv.value IS NOT NULL AND idv.value != ''
                    """,
                    (fid,),
                ).fetchall()
            }

        item_urls = _load_optional_field("url")
        item_dois = _load_optional_field("DOI")

        item_notes: dict[int, list[str]] = {}
        if "itemNotes" in tables:
            note_cols = {
                row[1]
                for row in cur.execute("PRAGMA table_info(itemNotes)").fetchall()
            }
            if {"itemID", "parentItemID", "note"}.issubset(note_cols):
                if "deletedItems" in tables:
                    note_rows = cur.execute(
                        """
                        SELECT n.parentItemID, n.note
                        FROM itemNotes n
                        LEFT JOIN deletedItems di ON n.itemID = di.itemID
                        WHERE di.itemID IS NULL AND n.parentItemID IS NOT NULL AND n.note IS NOT NULL
                        """
                    ).fetchall()
                else:
                    note_rows = cur.execute(
                        "SELECT parentItemID, note FROM itemNotes WHERE parentItemID IS NOT NULL AND note IS NOT NULL"
                    ).fetchall()
                for parent_id, raw_note in note_rows:
                    if isinstance(raw_note, str) and is_substantive_zotero_note(raw_note):
                        cleaned = clean_zotero_note(raw_note)
                        if cleaned:
                            item_notes.setdefault(int(parent_id), []).append(cleaned)

        query = """
        SELECT i.itemID, i.key, it.typeName, idv_t.value AS title, idv_a.value AS abstract, i.dateAdded
        FROM items i
        JOIN itemTypes it ON i.itemTypeID = it.itemTypeID
        LEFT JOIN deletedItems di ON i.itemID = di.itemID
        LEFT JOIN itemData id_t
          ON i.itemID = id_t.itemID
         AND id_t.fieldID = (SELECT fieldID FROM fields WHERE fieldName = 'title')
        LEFT JOIN itemDataValues idv_t ON id_t.valueID = idv_t.valueID
        LEFT JOIN itemData id_a
          ON i.itemID = id_a.itemID
         AND id_a.fieldID = (SELECT fieldID FROM fields WHERE fieldName = 'abstractNote')
        LEFT JOIN itemDataValues idv_a ON id_a.valueID = idv_a.valueID
        WHERE di.itemID IS NULL
          AND it.typeName IN ('conferencePaper', 'journalArticle', 'preprint', 'blogPost', 'webpage')
          AND (
              (idv_a.value IS NOT NULL AND idv_a.value != '')
              OR (it.typeName IN ('blogPost', 'webpage') AND idv_t.value IS NOT NULL AND idv_t.value != '')
          )
        """
        rows = cur.execute(query).fetchall()
    finally:
        conn.close()

    corpus_objs: list[CorpusPaper] = []
    records: list[dict[str, Any]] = []
    for iid, key, type_name, title, abstract, date_added in rows:
        dt = _parse_zotero_timestamp(date_added)
        paths = sorted(item_cols.get(iid, []))
        tags = sorted(set(item_tags.get(iid, [])))
        notes = sorted(set(item_notes.get(iid, [])))
        url = item_urls.get(iid, "")
        doi = item_dois.get(iid, "")
        corpus_objs.append(
            CorpusPaper(
                title=title or "",
                abstract=abstract or "",
                added_date=dt,
                paths=paths,
                key=key or "",
                item_type=type_name or "preprint",
                url=url,
                doi=doi,
                tags=tags,
                notes=notes,
            )
        )
        records.append(
            {
                "key": key or "",
                "itemType": type_name or "preprint",
                "title": title or "",
                "abstract": abstract or "",
                "url": url,
                "doi": doi,
                "dateAdded": dt.strftime("%Y-%m-%d %H:%M:%S"),
                "paths": paths,
                "tags": tags,
                "notes": notes,
            }
        )

    records.sort(key=lambda r: r["dateAdded"], reverse=True)
    return corpus_objs, records


def load_zotero_corpus_local_api(
    base_url: str = "http://localhost:23119/api/users/0",
    timeout: float = 2.5,
) -> tuple[list[CorpusPaper], list[dict[str, Any]]]:
    """Read bibliographic items and substantive child notes from the Zotero 7+ Local HTTP API."""
    col_resp = requests.get(f"{base_url}/collections", timeout=timeout)
    col_resp.raise_for_status()
    collections_json = col_resp.json()
    col_map = {
        c["key"]: (c["data"]["name"], c["data"].get("parentCollection") or None)
        for c in collections_json
    }

    items_resp = requests.get(
        f"{base_url}/items",
        params={"itemType": _ZOTERO_API_ITEM_TYPES},
        timeout=timeout,
    )
    items_resp.raise_for_status()
    items_json = items_resp.json()

    notes_json: list[Any] = []
    try:
        notes_resp = requests.get(
            f"{base_url}/items",
            params={"itemType": "note"},
            timeout=timeout,
        )
        notes_resp.raise_for_status()
        notes_json = notes_resp.json()
    except Exception as exc:
        logger.debug(f"Zotero Local HTTP API child notes fetch skipped: {exc}")

    return _parse_zotero_api_items(items_json, notes_json, col_map)


def load_zotero_corpus_web_api(user_id: str, api_key: str) -> tuple[list[CorpusPaper], list[dict[str, Any]]]:
    """Fallback loader via Zotero Web API v3 when neither Local API nor SQLite is present."""
    zot = zotero.Zotero(user_id, "user", api_key)
    collections = zot.everything(zot.collections())
    col_map = {
        c["key"]: (c["data"]["name"], c["data"].get("parentCollection") or None)
        for c in collections
    }
    raw_items = zot.everything(zot.items(itemType=_ZOTERO_API_ITEM_TYPES))
    raw_notes: list[Any] = []
    try:
        raw_notes = zot.everything(zot.items(itemType="note"))
    except Exception as exc:
        logger.debug(f"Zotero Web API child notes fetch skipped: {exc}")

    return _parse_zotero_api_items(raw_items, raw_notes, col_map)


def load_zotero_corpus(
    *,
    sqlite_path: Path | None = None,
    prefer_local_api: bool = True,
    env: dict[str, str] | None = None,
) -> tuple[str, list[CorpusPaper], list[dict[str, Any]]]:
    """Load Zotero corpus via Local HTTP API -> Read-Only SQLite -> Web API cascade."""
    environ = env if env is not None else os.environ
    if prefer_local_api:
        try:
            objs, recs = load_zotero_corpus_local_api()
            if objs:
                logger.info(f"Loaded {len(objs)} Zotero items via Local HTTP API")
                return "local_http_api", objs, recs
        except Exception as exc:
            logger.debug(f"Zotero Local HTTP API unavailable ({exc}); falling back to SQLite")

    resolved_sqlite = sqlite_path or (Path.home() / "Zotero" / "zotero.sqlite")
    if resolved_sqlite.exists():
        objs, recs = load_zotero_corpus_sqlite(resolved_sqlite)
        logger.info(f"Loaded {len(objs)} Zotero items via read-only SQLite ({resolved_sqlite})")
        return "local_sqlite", objs, recs

    user_id = (environ.get("ZOTERO_ID") or "").strip()
    api_key = (environ.get("ZOTERO_KEY") or "").strip()
    if user_id and api_key:
        objs, recs = load_zotero_corpus_web_api(user_id, api_key)
        logger.info(f"Loaded {len(objs)} Zotero items via Zotero Web API")
        return "web_api", objs, recs

    raise RuntimeError(
        "No Zotero source available: Local HTTP API offline, "
        f"{resolved_sqlite} missing, and ZOTERO_ID/ZOTERO_KEY unset."
    )


def _entries_to_papers(
    entries: list[Any],
    *,
    allowed_announce_types: set[str] | None = None,
    cutoff_utc: datetime | None = None,
) -> tuple[list[Paper], dict[str, dict[str, Any]], bool]:
    """Convert feedparser Atom entries to deduplicated Paper instances plus metadata.

    Returns (papers, meta_by_url, reached_older_than_cutoff).
    """
    seen_ids: set[str] = set()
    papers: list[Paper] = []
    meta_by_url: dict[str, dict[str, Any]] = {}
    reached_cutoff = False

    for entry in entries:
        if allowed_announce_types is not None:
            announce_type = entry.get("arxiv_announce_type", "new")
            if announce_type not in allowed_announce_types:
                continue

        ar = _entry_to_arxiv_result(entry)
        if cutoff_utc is not None and ar.published != datetime.min.replace(tzinfo=timezone.utc):
            if ar.published < cutoff_utc:
                reached_cutoff = True
                continue

        raw_id = getattr(entry, "id", "") or ar.entry_id
        paper_id = _normalize_arxiv_entry_id(raw_id)
        if paper_id and paper_id in seen_ids:
            continue
        if paper_id:
            seen_ids.add(paper_id)

        paper = Paper(
            source="arxiv",
            title=ar.title,
            authors=[a.name for a in ar.authors],
            abstract=ar.summary,
            url=ar.entry_id,
            pdf_url=ar.pdf_url,
        )
        papers.append(paper)
        meta_by_url[ar.entry_id] = {
            "paper_id": paper_id,
            "primary_category": ar.primary_category,
            "categories": ar.categories,
            "published": ar.published.isoformat() if ar.published else None,
            "comment": ar.comment,
        }

    return papers, meta_by_url, reached_cutoff


def fetch_arxiv_rss_candidates(
    categories: list[str],
    *,
    include_cross_list: bool = False,
) -> tuple[list[Paper], dict[str, dict[str, Any]]]:
    """Fetch today's arXiv Atom RSS feed for the given categories."""
    query = "+".join(categories)
    rss_url = f"https://rss.arxiv.org/atom/{query}"
    feed = feedparser.parse(rss_url)
    status = getattr(feed, "status", None)
    if status is not None and status >= 400:
        raise RuntimeError(f"arXiv RSS returned HTTP {status} for {rss_url}")
    allowed = {"new", "cross"} if include_cross_list else {"new"}
    papers, meta, _ = _entries_to_papers(list(getattr(feed, "entries", [])), allowed_announce_types=allowed)
    return papers, meta


@retry(
    retry=retry_if_exception(_is_retryable_http_error),
    wait=wait_exponential(multiplier=1, min=2, max=15),
    stop=stop_after_attempt(3),
    reraise=True,
)
def _fetch_arxiv_api_page(url: str, timeout: float = 30.0) -> str:
    resp = requests.get(
        url,
        headers={"User-Agent": "zotero-arxiv-daily-curator/1.0"},
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.text


def fetch_arxiv_recent_api_candidates(
    categories: list[str],
    *,
    days: int = 3,
    max_results: int = 600,
    page_size: int = 200,
    now: datetime | None = None,
    page_delay_seconds: float = 0.0,
) -> tuple[list[Paper], dict[str, dict[str, Any]]]:
    """Fetch recent arXiv submissions across a multi-day lookback window via the arXiv Query API."""
    if days < 1:
        raise ValueError("days must be >= 1")
    current_utc = now or datetime.now(timezone.utc)
    cutoff_utc = current_utc - timedelta(days=days)
    cat_query = " OR ".join(f"cat:{c}" for c in categories)
    if len(categories) > 1:
        cat_query = f"({cat_query})"

    all_papers: list[Paper] = []
    all_meta: dict[str, dict[str, Any]] = {}
    seen_urls: set[str] = set()
    start = 0

    while len(all_papers) < max_results:
        batch_limit = min(page_size, max_results - len(all_papers))
        params = urllib.parse.urlencode(
            {
                "search_query": cat_query,
                "sortBy": "submittedDate",
                "sortOrder": "descending",
                "start": start,
                "max_results": batch_limit,
            }
        )
        xml_text = _fetch_arxiv_api_page(f"{ARXIV_API_URL}?{params}")
        feed = feedparser.parse(xml_text)
        entries = list(getattr(feed, "entries", []))
        if not entries:
            break

        batch_papers, batch_meta, reached_cutoff = _entries_to_papers(
            entries,
            allowed_announce_types=None,
            cutoff_utc=cutoff_utc,
        )
        for p in batch_papers:
            if p.url not in seen_urls:
                seen_urls.add(p.url)
                all_papers.append(p)
                all_meta[p.url] = batch_meta[p.url]

        if reached_cutoff or len(entries) < batch_limit:
            break
        start += len(entries)
        if page_delay_seconds > 0:
            time.sleep(page_delay_seconds)

    return all_papers[:max_results], all_meta


def strip_arxiv_html_for_reading(markdown_text: str, *, max_chars: int = 56000) -> str:
    """Strip bibliography tail before length bounding so main-body tables (§4) stay intact."""
    if not markdown_text:
        return ""
    match = REFERENCES_HEADING_RE.search(markdown_text)
    body = markdown_text[: match.start()] if match and match.start() > 4000 else markdown_text
    if len(body) <= max_chars:
        return body
    # Keep full main text up to max_chars - 8000 plus conclusion/limitations tail before references
    head_budget = max_chars - 8000
    if head_budget <= 0:
        return body[:max_chars]
    return (
        body[:head_budget]
        + "\n\n...[APPENDIX/LATE-BODY TRUNCATED FOR CONTEXT BUDGET]...\n\n"
        + body[-8000:]
    )


def _chunk_list(items: list[Any], chunk_size: int) -> list[list[Any]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]


def _load_default_config() -> DictConfig:
    repo_root = Path(__file__).resolve().parents[2]
    loaded = OmegaConf.load(repo_root / "config" / "base.yaml")
    if not isinstance(loaded, DictConfig):
        raise TypeError("config/base.yaml must load as a DictConfig.")
    return loaded


def _serialize_neighbors(paper: Paper) -> list[dict[str, Any]]:
    return [
        {
            "key": n.key,
            "title": n.title,
            "date_added": n.date_added,
            "similarity": round(float(n.similarity), 4),
        }
        for n in paper.zotero_neighbors
    ]


def stage_digest_bundle(
    *,
    out_dir: Path,
    config: DictConfig | None = None,
    days: int = 1,
    top_k: int | None = None,
    sent_chunk_size: int = 25,
    tail_chunk_size: int = 120,
    categories: list[str] | None = None,
    include_cross_list: bool = False,
    include_blogs: bool | None = None,
    update_watermark: bool = False,
    max_api_results: int = 600,
    sqlite_path: Path | None = None,
    prefer_local_api: bool = True,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Fetch Zotero corpus + arXiv/blog candidates, run 3-lane reranking, and write staged artifacts."""
    t_start = time.monotonic()
    cfg = config if config is not None else _load_default_config()
    with open_dict(cfg):
        cfg.executor.debug = False

    resolved_cats = list(categories or cfg.source.arxiv.category or DEFAULT_CATEGORIES)
    resolved_top_k = int(top_k if top_k is not None else cfg.executor.max_paper_num)
    configured_sources = list(cfg.executor.get("source") or []) if hasattr(cfg.executor, "get") else list(cfg.executor.source)
    resolved_include_blogs = ("blog" in configured_sources) if include_blogs is None else bool(include_blogs)

    zotero_source, corpus_objs, corpus_records = load_zotero_corpus(
        sqlite_path=sqlite_path,
        prefer_local_api=prefer_local_api,
    )

    if cfg.zotero.get("include_path") or cfg.zotero.get("ignore_path"):
        corpus_objs = filter_corpus(
            corpus_objs,
            include_path_patterns=normalize_path_patterns(cfg.zotero.include_path, "include_path"),
            ignore_path_patterns=normalize_path_patterns(cfg.zotero.ignore_path, "ignore_path"),
        )

    if not corpus_objs:
        raise RuntimeError("Zotero corpus is empty after filtering; cannot rerank candidates.")

    candidate_source = "arxiv_rss"
    fallback_reason: str | None = None
    if days > 1:
        candidate_source = f"arxiv_api_{days}d"
        candidates, meta_by_url = fetch_arxiv_recent_api_candidates(
            resolved_cats,
            days=days,
            max_results=max_api_results,
            now=now,
        )
    else:
        candidates, meta_by_url = fetch_arxiv_rss_candidates(
            resolved_cats,
            include_cross_list=include_cross_list,
        )
        if not candidates:
            fallback_reason = "rss_empty_weekend_or_holiday"
            candidate_source = "arxiv_api_3d_fallback"
            logger.info("arXiv RSS returned 0 new papers (weekend/holiday); falling back to 3-day arXiv API window")
            candidates, meta_by_url = fetch_arxiv_recent_api_candidates(
                resolved_cats,
                days=3,
                max_results=max_api_results,
                now=now,
            )

    blog_candidates: list[Paper] = []
    if resolved_include_blogs:
        try:
            blog_retriever = BlogRetriever(cfg)
            if now is not None:
                blog_candidates = blog_retriever.retrieve_blog_posts(
                    days=days,
                    update_watermark=update_watermark,
                    now=now,
                )
            else:
                blog_candidates = blog_retriever.retrieve_blog_posts(
                    days=days,
                    update_watermark=update_watermark,
                )
            if getattr(blog_retriever, "has_failures", False):
                logger.warning("Blog retrieval reported partial source failures; continuing with retrieved posts.")
        except Exception as exc:
            logger.warning(f"Blog retrieval failed during stage (continuing with arXiv only): {exc}")
            blog_candidates = []

    out_dir.mkdir(parents=True, exist_ok=True)
    combined_candidates = [*candidates, *blog_candidates]
    reranker = get_reranker_cls(cfg.executor.reranker)(cfg)
    if isinstance(reranker, BaseReranker):
        ranked_digest = reranker.rerank_multi_lane(
            combined_candidates,
            corpus_objs,
            top_k_core=resolved_top_k,
        )
    else:
        flat_ranked = (
            merge_companion_items(reranker.rerank(combined_candidates, corpus_objs))
            if combined_candidates
            else []
        )
        core_fb = [p for p in flat_ranked if p.item_kind != "blog" and p.source != "blog"][:resolved_top_k]
        blog_fb = [p for p in flat_ranked if p.item_kind == "blog" or p.source == "blog"]
        ranked_digest = RankedDigest(
            core_papers=core_fb,
            tail_rescues=[],
            blog_posts=blog_fb,
            all_ranked=flat_ranked,
            arxiv_score_percentiles={},
        )

    meta_by_arxiv_id: dict[str, dict[str, Any]] = {}
    for m_url, m_val in meta_by_url.items():
        aid = extract_arxiv_id(m_val.get("paper_id")) or extract_arxiv_id(m_url)
        if aid and aid not in meta_by_arxiv_id:
            meta_by_arxiv_id[aid] = m_val

    def _lookup_meta(paper: Paper) -> dict[str, Any]:
        meta = meta_by_url.get(paper.url)
        if meta:
            return meta
        if paper.companion_url and paper.companion_url in meta_by_url:
            return meta_by_url[paper.companion_url]
        for cand in (paper.canonical_id, paper.url, paper.companion_url, paper.pdf_url):
            aid = extract_arxiv_id(cand)
            if aid and aid in meta_by_arxiv_id:
                return meta_by_arxiv_id[aid]
        return {}

    all_records: list[dict[str, Any]] = []
    for idx, p in enumerate(ranked_digest.all_ranked, start=1):
        meta = _lookup_meta(p)
        score_val = float(p.score) if p.score is not None else 0.0
        all_records.append(
            {
                "rank": idx,
                "sent_in_email": idx <= resolved_top_k,
                "score": round(score_val, 4),
                "email_displayed_relevance": round(score_val, 1),
                "source": p.source,
                "item_kind": p.item_kind,
                "lane": p.lane,
                "source_name": p.source_name,
                "trust_tier": p.trust_tier,
                "paper_id": meta.get("paper_id", ""),
                "primary_category": meta.get("primary_category", ""),
                "categories": meta.get("categories", []),
                "published": p.published or meta.get("published"),
                "comment": meta.get("comment", ""),
                "title": p.title,
                "authors": p.authors,
                "url": p.url,
                "pdf_url": p.pdf_url,
                "companion_url": p.companion_url,
                "abstract": p.abstract,
                "zotero_neighbors": _serialize_neighbors(p),
            }
        )

    sent_records = all_records[:resolved_top_k]
    tail_records = [
        {
            "rank": r["rank"],
            "sent_in_email": False,
            "score": r["score"],
            "paper_id": r["paper_id"],
            "primary_category": r["primary_category"],
            "title": r["title"],
            "abstract": r["abstract"],
            "url": r["url"],
            "pdf_url": r["pdf_url"],
            "zotero_neighbors": r["zotero_neighbors"],
        }
        for r in all_records[resolved_top_k:]
    ]

    sent_chunks_paths: list[str] = []
    for i, chunk in enumerate(_chunk_list(sent_records, sent_chunk_size), start=1):
        cpath = out_dir / f"sent_chunk_{i}.json"
        cpath.write_text(json.dumps(chunk, indent=2, ensure_ascii=False), encoding="utf-8")
        sent_chunks_paths.append(str(cpath))

    tail_chunks_paths: list[str] = []
    for i, chunk in enumerate(_chunk_list(tail_records, tail_chunk_size), start=1):
        cpath = out_dir / f"tail_chunk_{i}.json"
        cpath.write_text(json.dumps(chunk, indent=2, ensure_ascii=False), encoding="utf-8")
        tail_chunks_paths.append(str(cpath))

    blog_records: list[dict[str, Any]] = []
    seen_blog_keys: set[str] = set()
    for p in [*ranked_digest.core_papers, *ranked_digest.tail_rescues, *ranked_digest.blog_posts]:
        if p.item_kind not in ("blog", "companion_pair") and p.source != "blog":
            continue
        bkey = _paper_lookup_key(p)
        if bkey and bkey in seen_blog_keys:
            continue
        if bkey:
            seen_blog_keys.add(bkey)
        score_val = float(p.score) if p.score is not None else 0.0
        blog_records.append(
            {
                "rank": len(blog_records) + 1,
                "score": round(score_val, 4),
                "source": p.source,
                "item_kind": p.item_kind,
                "lane": p.lane,
                "source_id": p.source_id,
                "source_name": p.source_name,
                "trust_tier": p.trust_tier,
                "published": p.published,
                "title": p.title,
                "authors": p.authors,
                "url": p.url,
                "pdf_url": p.pdf_url,
                "canonical_id": p.canonical_id,
                "linked_arxiv_ids": list(p.linked_arxiv_ids),
                "companion_url": p.companion_url,
                "companion_title": p.companion_title,
                "abstract": p.abstract,
                "full_text": p.full_text,
                "zotero_neighbors": _serialize_neighbors(p),
            }
        )
    blog_candidates_path = out_dir / "blog_candidates.json"
    blog_candidates_path.write_text(json.dumps(blog_records, indent=2, ensure_ascii=False), encoding="utf-8")

    corpus_score_by_key: dict[str, float] = {}
    for p in ranked_digest.all_ranked:
        pk = _paper_lookup_key(p)
        if pk and p.score is not None and pk not in corpus_score_by_key:
            corpus_score_by_key[pk] = round(float(p.score), 4)

    tail_rescue_records: list[dict[str, Any]] = []
    for idx, p in enumerate(ranked_digest.tail_rescues, start=1):
        meta = _lookup_meta(p)
        track_score_val = round(float(p.score), 4) if p.score is not None else 0.0
        pk = _paper_lookup_key(p)
        corpus_score_val = corpus_score_by_key.get(pk)
        tail_rescue_records.append(
            {
                "rank": idx,
                "score": track_score_val,
                "track_score": track_score_val,
                "corpus_score": corpus_score_val,
                "lane": p.lane,
                "theme": p.theme,
                "item_kind": p.item_kind,
                "paper_id": meta.get("paper_id", ""),
                "primary_category": meta.get("primary_category", ""),
                "title": p.title,
                "authors": p.authors,
                "url": p.url,
                "pdf_url": p.pdf_url,
                "companion_url": p.companion_url,
                "abstract": p.abstract,
                "zotero_neighbors": _serialize_neighbors(p),
            }
        )
    tail_rescues_path = out_dir / "tail_rescues.json"
    tail_rescues_path.write_text(json.dumps(tail_rescue_records, indent=2, ensure_ascii=False), encoding="utf-8")

    current_dt = now or datetime.now(timezone.utc)
    max_deep_cards = _cfg_int(cfg.executor, "radar_max_deep_cards", 4)
    max_quick_radar = _cfg_int(cfg.executor, "radar_max_quick_radar", 4)
    quiet_day_max_items = _cfg_int(cfg.executor, "quiet_day_max_items", 2)

    radar_digest = build_radar_digest(
        ranked_digest,
        openai_client=None,
        date_str=current_dt.strftime("%Y-%m-%d"),
        total_arxiv_screened=len(candidates),
        total_blogs_screened=len(blog_candidates),
        max_deep_cards=max_deep_cards,
        max_quick_radar=max_quick_radar,
        quiet_day_max_items=quiet_day_max_items,
    )

    paper_by_key: dict[str, Paper] = {}
    for p in [
        *ranked_digest.core_papers,
        *ranked_digest.tail_rescues,
        *ranked_digest.blog_posts,
        *ranked_digest.all_ranked,
    ]:
        pk = _paper_lookup_key(p)
        if pk and pk not in paper_by_key:
            paper_by_key[pk] = p

    radar_items_serialized = [
        serialize_radar_item(
            item,
            paper_by_key.get(item.canonical_id.lower())
            or paper_by_key.get(canonical_key(url=item.url, title=item.title)),
        )
        for item in radar_digest.all_items
    ]
    zotero_by_key = _build_zotero_by_key(corpus_objs, radar_digest)

    radar_snapshot = {
        "generated_at": current_dt.isoformat(),
        "date": radar_digest.date,
        "is_quiet_day": radar_digest.is_quiet_day,
        "total_arxiv_screened": radar_digest.total_arxiv_screened,
        "total_blogs_screened": radar_digest.total_blogs_screened,
        "synthesis_bullets": list(radar_digest.synthesis_bullets),
        "companion_pairs": [list(pair) for pair in radar_digest.companion_pairs],
        "arxiv_score_percentiles": dict(ranked_digest.arxiv_score_percentiles),
        "zotero_by_key": zotero_by_key,
        "items": radar_items_serialized,
    }
    radar_digest_path = out_dir / "radar_digest.json"
    radar_digest_path.write_text(json.dumps(radar_snapshot, indent=2, ensure_ascii=False), encoding="utf-8")

    radar_brief_path = out_dir / "radar_brief.md"
    radar_brief_path.write_text(render_radar_markdown(radar_digest), encoding="utf-8")

    radar_html_path = out_dir / "radar_brief.html"
    radar_html_path.write_text(render_radar_email(radar_digest), encoding="utf-8")

    col_counts: Counter[str] = Counter()
    for rec in corpus_records:
        for path_str in rec["paths"] or ["<Unfiled>"]:
            col_counts[path_str] += 1

    zotero_summary_path = out_dir / "zotero_summary.json"
    zotero_summary = {
        "zotero_source": zotero_source,
        "total_items": len(corpus_records),
        "collection_counts": col_counts.most_common(),
        "newest_35_papers": [
            {
                "key": r.get("key", ""),
                "itemType": r.get("itemType", ""),
                "dateAdded": r["dateAdded"],
                "title": r["title"],
                "paths": r["paths"],
                "tags": r["tags"],
                "notes": r.get("notes", []),
            }
            for r in corpus_records[:35]
        ],
    }
    zotero_summary_path.write_text(json.dumps(zotero_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    sent_top_path = out_dir / "sent_top100.json"
    sent_top_path.write_text(json.dumps(sent_records, indent=2, ensure_ascii=False), encoding="utf-8")

    all_ranked_path = out_dir / "all_ranked.json"
    all_ranked_path.write_text(json.dumps(all_records, indent=2, ensure_ascii=False), encoding="utf-8")

    elapsed_s = round(time.monotonic() - t_start, 2)
    manifest = {
        "generated_at": current_dt.isoformat(),
        "elapsed_seconds": elapsed_s,
        "categories": resolved_cats,
        "candidate_source": candidate_source,
        "fallback_reason": fallback_reason,
        "zotero_source": zotero_source,
        "zotero_count": len(corpus_objs),
        "candidate_count": len(all_records),
        "top_k": resolved_top_k,
        "sent_count": len(sent_records),
        "tail_count": len(tail_records),
        "blog_count": len(blog_records),
        "blogs_retrieved_count": len(blog_candidates),
        "tail_rescue_count": len(tail_rescue_records),
        "companion_pair_count": len(radar_digest.companion_pairs),
        "sent_chunks": sent_chunks_paths,
        "tail_chunks": tail_chunks_paths,
        "zotero_summary_path": str(zotero_summary_path),
        "sent_top_path": str(sent_top_path),
        "all_ranked_path": str(all_ranked_path),
        "blog_candidates_path": str(blog_candidates_path),
        "tail_rescues_path": str(tail_rescues_path),
        "radar_digest_path": str(radar_digest_path),
        "radar_brief_path": str(radar_brief_path),
        "radar_html_path": str(radar_html_path),
        "arxiv_score_percentiles": dict(ranked_digest.arxiv_score_percentiles),
        "score_range": {
            "max": all_records[0]["score"] if all_records else None,
            "top_k_cutoff": sent_records[-1]["score"] if sent_records else None,
            "min": all_records[-1]["score"] if all_records else None,
        },
        "top_15_preview": [
            {
                "rank": r["rank"],
                "score": r["score"],
                "paper_id": r["paper_id"],
                "primary_category": r["primary_category"],
                "title": r["title"],
            }
            for r in sent_records[:15]
        ],
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def _parse_authors_field(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(a).strip() for a in raw if str(a).strip()]
    if isinstance(raw, str) and raw.strip():
        head = raw.split("(", 1)[0].split("—", 1)[0].strip()
        return [part.strip() for part in head.split(",") if part.strip()]
    return []


def _paper_from_digest_entry(entry: dict[str, Any]) -> Paper:
    paper_id = str(entry.get("paper_id") or "").strip()
    url = str(entry.get("url") or "").strip()
    if not url and paper_id:
        url = f"https://arxiv.org/abs/{paper_id}"

    pdf_url = entry.get("pdf_url")
    if pdf_url is None and paper_id and not (entry.get("item_kind") == "blog" or entry.get("source") == "blog"):
        pdf_url = f"https://arxiv.org/pdf/{paper_id}"

    raw_kind = str(entry.get("item_kind") or "").strip()
    source = str(entry.get("source") or ("blog" if raw_kind == "blog" else "arxiv")).strip()
    item_kind = raw_kind or ("blog" if source == "blog" else "paper")

    authors = _parse_authors_field(entry.get("authors") or entry.get("authors_and_affiliations"))
    tldr = entry.get("tldr") or entry.get("one_line_takeaway")
    abstract = str(entry.get("abstract") or entry.get("problem_solved") or tldr or "")
    full_text = entry.get("full_text")
    if full_text is None and entry.get("primary_text") is not None:
        full_text = str(entry["primary_text"])

    raw_score = entry.get("score")
    if raw_score is None:
        raw_score = entry.get("email_score")
    score = float(raw_score) if isinstance(raw_score, (int, float)) else None

    raw_action = entry.get("action")
    if not raw_action and entry.get("interest_tier"):
        tier_map = {
            "must_read": "Deep-Read",
            "worth_reading": "Save-to-Inbox",
            "worth_skimming": "Skim",
            "skim": "Skim",
        }
        raw_action = tier_map.get(str(entry["interest_tier"]).strip().lower())

    theme = entry.get("theme")
    if not theme and isinstance(entry.get("matched_tracks"), list) and entry["matched_tracks"]:
        theme = ", ".join(str(t) for t in entry["matched_tracks"] if t)

    neighbors: list[ZoteroNeighbor] = []
    for raw_n in entry.get("zotero_neighbors") or []:
        if isinstance(raw_n, ZoteroNeighbor):
            neighbors.append(raw_n)
        elif isinstance(raw_n, dict) and raw_n.get("key") is not None:
            neighbors.append(
                ZoteroNeighbor(
                    key=str(raw_n.get("key") or ""),
                    title=str(raw_n.get("title") or ""),
                    date_added=str(raw_n.get("date_added") or ""),
                    similarity=float(raw_n.get("similarity") or 0.0),
                )
            )

    raw_affs = entry.get("affiliations")
    affiliations = [str(a) for a in raw_affs] if isinstance(raw_affs, list) else None

    raw_tier = entry.get("trust_tier")
    trust_tier = int(raw_tier) if isinstance(raw_tier, int) else None

    linked_ids = [str(x) for x in (entry.get("linked_arxiv_ids") or []) if x]

    typed_kind: Literal["paper", "blog", "companion_pair"] = (
        item_kind if item_kind in ("paper", "blog", "companion_pair") else "paper"
    )
    raw_lane = str(entry.get("lane") or ("blog" if typed_kind == "blog" else "core"))
    typed_lane: Literal["core", "tail_rescue", "blog"] = (
        raw_lane if raw_lane in ("core", "tail_rescue", "blog") else "core"
    )
    raw_action_str = str(raw_action) if raw_action else None
    typed_action: Literal["Deep-Read", "Save-to-Inbox", "Skim"] | None = (
        raw_action_str if raw_action_str in ("Deep-Read", "Save-to-Inbox", "Skim") else None
    )

    return Paper(
        source=source,
        title=str(entry.get("title") or ""),
        authors=authors,
        abstract=abstract,
        url=url,
        pdf_url=str(pdf_url) if pdf_url else None,
        full_text=str(full_text) if full_text is not None else None,
        tldr=str(tldr) if tldr is not None else None,
        affiliations=affiliations,
        score=score,
        item_kind=typed_kind,
        source_id=str(entry["source_id"]) if entry.get("source_id") else None,
        source_name=str(entry.get("source_name") or entry.get("source_label") or "") or None,
        trust_tier=trust_tier,
        published=str(entry["published"]) if entry.get("published") else None,
        doi=str(entry["doi"]) if entry.get("doi") else None,
        canonical_id=str(entry["canonical_id"]) if entry.get("canonical_id") else None,
        linked_arxiv_ids=linked_ids,
        companion_url=str(entry["companion_url"]) if entry.get("companion_url") else None,
        companion_title=str(entry["companion_title"]) if entry.get("companion_title") else None,
        lane=typed_lane,
        zotero_neighbors=neighbors,
        action=typed_action,
        theme=str(theme) if theme else None,
        mechanism=str(entry.get("mechanism") or entry.get("core_method_and_architecture") or "") or None,
        evidence_and_caveats=(
            str(entry.get("evidence_and_caveats") or entry.get("key_quantitative_results_and_compute") or "") or None
        ),
        zotero_delta=str(entry.get("zotero_delta") or entry.get("why_it_matters") or "") or None,
    )


def load_papers_from_digest_payload(data: Any) -> list[Paper]:
    """Load Paper instances from radar_digest.json, latest_digest.json, curated_results.json, or a list."""
    raw_entries: list[Any] = []
    if isinstance(data, list):
        raw_entries = data
    elif isinstance(data, dict):
        if isinstance(data.get("items"), list):
            raw_entries = data["items"]
        elif isinstance(data.get("radar_items"), list) and data["radar_items"]:
            raw_entries = data["radar_items"]
        elif isinstance(data.get("deepCards"), list):
            raw_entries = data["deepCards"]
        elif isinstance(data.get("papers"), list):
            raw_entries = data["papers"]
    else:
        raise ValueError(f"Unsupported digest JSON root type: {type(data).__name__}")

    return [_paper_from_digest_entry(e) for e in raw_entries if isinstance(e, dict)]


def run_verify_summary(
    *,
    summary_path: Path,
    snapshot_path: Path,
    quiet_day: bool = False,
) -> tuple[int, dict[str, Any]]:
    """Verify a Markdown Prototype C brief against a staged radar_digest.json / latest_digest.json snapshot."""
    summary_text = summary_path.read_text(encoding="utf-8")
    snapshot_data = json.loads(snapshot_path.read_text(encoding="utf-8"))
    snapshot_papers = load_papers_from_digest_payload(snapshot_data)

    zotero_by_key = snapshot_data.get("zotero_by_key") if isinstance(snapshot_data, dict) else None
    raw_pairs = snapshot_data.get("companion_pairs") if isinstance(snapshot_data, dict) else None
    companion_pairs: list[tuple[str, str]] | None = None
    if isinstance(raw_pairs, list):
        companion_pairs = [
            (str(pair[0]), str(pair[1]))
            for pair in raw_pairs
            if isinstance(pair, (list, tuple)) and len(pair) == 2
        ]

    resolved_quiet = bool(quiet_day) or (
        bool(snapshot_data.get("is_quiet_day", False)) if isinstance(snapshot_data, dict) else False
    )

    raw_arxiv_screened = snapshot_data.get("total_arxiv_screened") if isinstance(snapshot_data, dict) else None
    raw_blogs_screened = snapshot_data.get("total_blogs_screened") if isinstance(snapshot_data, dict) else None

    report = verify_radar_grounding(
        summary_text,
        snapshot_papers,
        zotero_by_key=zotero_by_key,
        companion_pairs=companion_pairs,
        is_quiet_day=resolved_quiet,
        total_arxiv_screened=int(raw_arxiv_screened) if isinstance(raw_arxiv_screened, int) else None,
        total_blogs_screened=int(raw_blogs_screened) if isinstance(raw_blogs_screened, int) else None,
    )
    return (0 if report.passed else 1), asdict(report)


def _format_selection_table(papers: list[Paper]) -> str:
    lines = ["# | Action | Type | Title", "--|--------|------|------"]
    for idx, p in enumerate(papers, start=1):
        if p.item_kind == "companion_pair":
            kind = "Companion"
        elif p.item_kind == "blog" or p.source == "blog":
            kind = "Blog"
        else:
            kind = "Paper"
        action = p.action or "Skim"
        lines.append(f"{idx} | {action} | {kind} | {p.title}")
    return "\n".join(lines)


def run_save_to_zotero(
    *,
    from_path: Path | None,
    pick: str | None = None,
    all_must_read: bool = False,
    dry_run: bool = False,
    intake_collection: str | None = None,
    no_note: bool = False,
    flush_pending: bool = False,
    config: DictConfig | None = None,
    writer: SafeZoteroWriter | None = None,
) -> int:
    """Interactive or flagged confirm-before-save flow into Zotero Inbox/Daily-Digest."""
    if from_path is None and not flush_pending:
        raise ValueError("Provide --from <digest.json> or --flush-pending.")

    cfg = config if config is not None else _load_default_config()
    wb_cfg = cfg.zotero.get("write_back") if hasattr(cfg.zotero, "get") else None
    default_intake = (
        str(wb_cfg.get("intake_collection") or DEFAULT_INTAKE_COLLECTION)
        if wb_cfg is not None and hasattr(wb_cfg, "get")
        else DEFAULT_INTAKE_COLLECTION
    )
    resolved_intake = intake_collection or default_intake

    def _get_writer() -> SafeZoteroWriter:
        if writer is not None:
            return writer
        overrides: dict[str, Any] = {}
        if intake_collection is not None:
            overrides["intake_collection"] = intake_collection
        return SafeZoteroWriter.from_config(cfg, **overrides)

    if flush_pending:
        active_writer = _get_writer()
        flushed = active_writer.flush_pending_queue(dry_run=dry_run)
        if from_path is None:
            if flushed is None:
                print(json.dumps({"flushed": False, "message": "No pending items flushed."}, indent=2))
                return 0
            print(json.dumps(asdict(flushed), indent=2, ensure_ascii=False))
            return 0 if not flushed.errors else 1

    assert from_path is not None
    raw_payload = json.loads(from_path.read_text(encoding="utf-8"))
    papers = load_papers_from_digest_payload(raw_payload)
    if not papers:
        print("No items found in digest file; nothing saved to Zotero.")
        return 0

    print(_format_selection_table(papers))

    must_read_indices = [
        idx for idx, p in enumerate(papers) if (p.action or "").strip() == "Deep-Read"
    ]
    if all_must_read:
        selected_indices = must_read_indices
    elif pick is not None:
        selected_indices = parse_selection(pick, len(papers), must_read_indices=must_read_indices)
    else:
        choice = input(
            f"Save which items to Zotero {resolved_intake}? "
            "(e.g. 1,3,4 | m=Must-Reads | a=all | n=none): "
        )
        selected_indices = parse_selection(choice, len(papers), must_read_indices=must_read_indices)

    if not selected_indices:
        print("No items selected; nothing saved to Zotero.")
        return 0

    selected_papers = [papers[i] for i in selected_indices]
    active_writer = _get_writer()
    result = active_writer.write_items(
        selected_papers,
        dry_run=dry_run,
        attach_summary_note=not no_note,
    )
    print(json.dumps(asdict(result), indent=2, ensure_ascii=False))
    return 0 if not result.errors else 1


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m zotero_arxiv_daily.digest_cli",
        description="Stage ranked arXiv + blog digests, verify Prototype C grounding, and confirm-save to Zotero.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    stage_p = sub.add_parser("stage", help="Fetch Zotero + arXiv/blog candidates, rerank, and write staged artifacts.")
    stage_p.add_argument("--out-dir", type=Path, required=True, help="Output directory (typically inside $TMPDIR).")
    stage_p.add_argument("--days", type=int, default=1, help="1 = today's RSS (with 3d weekend fallback); >1 = multi-day arXiv API window.")
    stage_p.add_argument("--top-k", type=int, default=None, help="Top-K emailed digest cutoff (defaults to config executor.max_paper_num = 100).")
    stage_p.add_argument("--sent-chunk-size", type=int, default=25, help="Papers per sent_chunk_*.json file.")
    stage_p.add_argument("--tail-chunk-size", type=int, default=120, help="Papers per tail_chunk_*.json file (<=150 avoids read truncation).")
    stage_p.add_argument("--categories", nargs="+", default=None, help="Override arXiv categories (e.g. cs.CV cs.AI cs.LG cs.CL).")
    stage_p.add_argument("--include-cross-list", action="store_true", help="Include arXiv cross-listed entries in RSS mode.")
    blog_group = stage_p.add_mutually_exclusive_group()
    blog_group.add_argument("--include-blogs", dest="include_blogs", action="store_true", default=None, help="Include vetted non-arXiv technical blogs.")
    blog_group.add_argument("--no-blogs", dest="include_blogs", action="store_false", help="Skip blog ingestion for this run.")
    stage_p.add_argument("--update-watermark", action="store_true", help="Advance blog SQLite watermarks during staging.")
    stage_p.add_argument("--max-api-results", type=int, default=600, help="Cap for multi-day arXiv API mode.")
    stage_p.add_argument("--sqlite-path", type=Path, default=None, help="Explicit path to zotero.sqlite.")
    stage_p.add_argument("--no-local-api", action="store_true", help="Skip localhost:23119 probe and read SQLite directly.")

    clean_p = sub.add_parser("clean-html", help="Strip bibliography tail from converted arXiv HTML markdown.")
    clean_p.add_argument("--input", type=Path, required=True, help="Input markdown file.")
    clean_p.add_argument("--output", type=Path, required=True, help="Output cleaned markdown file.")
    clean_p.add_argument("--max-chars", type=int, default=56000, help="Maximum output character budget.")

    verify_p = sub.add_parser("verify-summary", help="Verify Prototype C Markdown brief grounding against a snapshot JSON.")
    verify_p.add_argument("--summary", type=Path, required=True, help="Path to Prototype C Markdown summary.")
    verify_p.add_argument("--snapshot", type=Path, required=True, help="Path to radar_digest.json or latest_digest.json.")
    verify_p.add_argument("--quiet-day", action="store_true", help="Enforce quiet-day <= 250 readable word budget.")

    save_p = sub.add_parser("save-to-zotero", help="Confirm-before-save selected digest items to Zotero Inbox/Daily-Digest.")
    save_p.add_argument("--from", dest="from_path", type=Path, default=None, help="Path to radar_digest.json, latest_digest.json, or curated_results.json.")
    save_p.add_argument("--pick", type=str, default=None, help="Selection expression (e.g. '1,3,4', '1-3', 'm', 'all', 'none').")
    save_p.add_argument("--all-must-read", action="store_true", help="Select all Deep-Read items.")
    save_p.add_argument("--dry-run", action="store_true", help="Validate and preview without modifying Zotero.")
    save_p.add_argument("--intake-collection", type=str, default=None, help="Override target Zotero intake collection path.")
    save_p.add_argument("--no-note", action="store_true", help="Skip attaching structured digest summary child notes.")
    save_p.add_argument("--flush-pending", action="store_true", help="Flush offline pending queue if a live Zotero transport is reachable.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    if args.command == "stage":
        manifest = stage_digest_bundle(
            out_dir=args.out_dir,
            days=args.days,
            top_k=args.top_k,
            sent_chunk_size=args.sent_chunk_size,
            tail_chunk_size=args.tail_chunk_size,
            categories=args.categories,
            include_cross_list=args.include_cross_list,
            include_blogs=args.include_blogs,
            update_watermark=args.update_watermark,
            max_api_results=args.max_api_results,
            sqlite_path=args.sqlite_path,
            prefer_local_api=not args.no_local_api,
        )
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return 0

    if args.command == "clean-html":
        raw = args.input.read_text(encoding="utf-8")
        cleaned = strip_arxiv_html_for_reading(raw, max_chars=args.max_chars)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(cleaned, encoding="utf-8")
        print(json.dumps({"input_chars": len(raw), "output_chars": len(cleaned), "output": str(args.output)}))
        return 0

    if args.command == "verify-summary":
        rc, report_dict = run_verify_summary(
            summary_path=args.summary,
            snapshot_path=args.snapshot,
            quiet_day=args.quiet_day,
        )
        print(json.dumps(report_dict, indent=2, ensure_ascii=False))
        return rc

    if args.command == "save-to-zotero":
        return run_save_to_zotero(
            from_path=args.from_path,
            pick=args.pick,
            all_must_read=args.all_must_read,
            dry_run=args.dry_run,
            intake_collection=args.intake_collection,
            no_note=args.no_note,
            flush_pending=args.flush_pending,
        )

    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
