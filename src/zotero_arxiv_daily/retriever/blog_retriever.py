"""Non-arXiv technical blog ingestion, M3 hybrid Markdown extraction, and SQLite watermarking."""

from __future__ import annotations

import calendar
import copy
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import html as html_lib
import json
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Literal
from urllib.parse import urljoin, urlsplit

import feedparser
from loguru import logger
from lxml import html as lxml_html
from lxml.html import etree
from omegaconf import DictConfig, ListConfig
import requests
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential
import trafilatura

from ..canonical import (
    canonical_key,
    canonicalize_url,
    extract_linked_arxiv_ids,
    normalize_title,
)
from ..protocol import Paper
from ..utils import normalize_bool
from .base import BaseRetriever, register_retriever

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)
DEFAULT_WATERMARK_PATH = "~/.cache/zotero-arxiv-daily/blog_watermarks.sqlite"
DEFAULT_LOOKBACK_DAYS = 7
DEFAULT_TIMEOUT_SECONDS = 15.0

_FORMAT_MAP: dict[str, Literal["rss", "atom", "sitemap", "html_index"]] = {
    "rss": "rss",
    "atom": "atom",
    "sitemap": "sitemap",
    "html_index": "html_index",
}
_TIER_MAP: dict[int, Literal[1, 2, 3]] = {1: 1, 2: 2, 3: 3}
_VALID_FORMATS = frozenset(_FORMAT_MAP)
_VALID_TIERS = frozenset(_TIER_MAP)

_SKIP_RAW_LATEX_TAGS = frozenset({"script", "style", "code", "pre", "noscript", "textarea", "svg"})
_BOILERPLATE_ANCESTOR_TAGS = frozenset({"nav", "header", "footer", "aside"})
_BLOCK_CONTAINER_TAGS = frozenset({"div", "article", "section", "main", "body", "figure", "blockquote"})
_INLINE_PARENT_TAGS = frozenset({"p", "span", "li", "td", "th", "a", "em", "strong", "b", "i", "h1", "h2", "h3", "h4", "h5", "h6"})

_CODE_WRAPPER_CLASSES = frozenset(
    {"codeblock", "code-block", "code_block", "shiki", "prism-code", "astro-code", "expressive-code"}
)
_CODE_LINE_CLASSES = frozenset({"line", "code-line", "token-line", "ec-line", "cl"})
_CODE_TABLE_CLASSES = frozenset({"rouge-table", "highlighttable"})
_GUTTER_CLASSES = frozenset({"linenos", "line-number", "line-numbers", "hljs-ln-numbers", "gutter", "rouge-gutter"})
_MATHJAX_SIBLING_CLASSES = frozenset(
    {
        "MathJax",
        "MathJax_Display",
        "MathJax_Preview",
        "MathJax_SVG",
        "MathJax_SVG_Display",
        "MJX_Assistive_MathML",
    }
)

_LANG_CLASS_RE = re.compile(
    r"(?:^|\s)(?:language-|lang-|highlight-source-|highlight-|brush:\s*)([A-Za-z0-9_+#.-]+)",
    re.IGNORECASE,
)
_LANG_SANITIZE_RE = re.compile(r"[^A-Za-z0-9_+#.-]+")

_RAW_LATEX_RE = re.compile(
    r"(?P<dd>(?<!\\)\$\$.+?(?<!\\)\$\$)"
    r"|(?P<brk>(?<!\\)\\\[.+?(?<!\\)\\\])"
    r"|(?P<par>(?<!\\)\\\(.+?(?<!\\)\\\))"
    r"|(?P<sd>(?<!\\)(?<!\$)\$(?!\$)(?!\s)(?:[^$\n\\]|\\.)+?(?<!\s)\$(?!\$))",
    re.DOTALL,
)
_SINGLE_DOLLAR_MATH_SIGNAL_RE = re.compile(r"(?:\\[A-Za-z]+|[_^{}])")

_MONTH_NAMES = (
    r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?"
)
_HTML_DATE_PATTERNS = (
    re.compile(r"\b(\d{4}[-/.]\d{1,2}[-/.]\d{1,2})\b"),
    re.compile(rf"\b((?:{_MONTH_NAMES})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}})\b", re.IGNORECASE),
    re.compile(rf"\b(\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{_MONTH_NAMES})\.?,?\s+\d{{4}})\b", re.IGNORECASE),
)
_ORDINAL_DAY_RE = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)\b", re.IGNORECASE)
_SEPT_RE = re.compile(r"\bSept\.?\b", re.IGNORECASE)

_MD_FENCE_STRIP_RE = re.compile(r"```.*?```", re.DOTALL)
_MD_TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")
_MD_HEADING_PREFIX_RE = re.compile(r"^#{1,6}\s+")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")

_CONTENT_TYPE_CHARSET_RE = re.compile(r"\bcharset\s*=\s*['\"]?([A-Za-z0-9._-]+)", re.IGNORECASE)
_HTML_META_CHARSET_RE = re.compile(
    r"<meta\b[^>]*?(?:\bcharset\s*=\s*['\"]?([A-Za-z0-9._-]+)"
    r"|\bcontent\s*=\s*['\"][^'\"]*\bcharset\s*=\s*([A-Za-z0-9._-]+))",
    re.IGNORECASE,
)

_MIN_EXTRACTED_CHARS = 40


@dataclass
class BlogSourceSpec:
    """Normalized configuration for a single non-arXiv technical blog source."""

    id: str
    name: str
    home_url: str
    feed_url: str
    format: Literal["rss", "atom", "sitemap", "html_index"]
    tier: Literal[1, 2, 3]
    url_pattern: str | None = None
    exclude_patterns: list[str] = field(default_factory=list)
    date_index_url: str | None = None
    pace_seconds: float = 0.0
    enabled: bool = True

    @classmethod
    def from_config(cls, raw: Any) -> BlogSourceSpec:
        """Validate and parse a Hydra DictConfig or plain dict into a BlogSourceSpec."""
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, (dict, DictConfig)):
            raise TypeError(f"Blog source entry must be a mapping, got {type(raw).__name__}")

        source_id = str(raw.get("id") or "").strip()
        name = str(raw.get("name") or "").strip()
        home_url = str(raw.get("home_url") or "").strip()
        feed_url = str(raw.get("feed_url") or "").strip()
        raw_fmt = str(raw.get("format") or "").strip().lower()

        if not source_id:
            raise ValueError("Blog source entry missing non-empty 'id'")
        if not name:
            raise ValueError(f"Blog source '{source_id}' missing non-empty 'name'")
        if not feed_url:
            raise ValueError(f"Blog source '{source_id}' missing non-empty 'feed_url'")
        fmt = _FORMAT_MAP.get(raw_fmt)
        if fmt is None:
            raise ValueError(
                f"Blog source '{source_id}' has unsupported format '{raw_fmt}'; "
                f"expected one of {sorted(_VALID_FORMATS)}"
            )

        raw_tier = raw.get("tier")
        if raw_tier is None:
            raise ValueError(f"Blog source '{source_id}' missing 'tier'")
        try:
            raw_tier_int = int(raw_tier)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Blog source '{source_id}' has invalid tier: {raw_tier!r}") from exc
        tier = _TIER_MAP.get(raw_tier_int)
        if tier is None:
            raise ValueError(f"Blog source '{source_id}' tier must be 1, 2, or 3; got {raw_tier_int}")

        raw_url_pattern = raw.get("url_pattern")
        url_pattern = str(raw_url_pattern).strip() if raw_url_pattern else None

        raw_excludes = raw.get("exclude_patterns") or []
        if isinstance(raw_excludes, (list, tuple, ListConfig)):
            exclude_patterns = [str(p) for p in raw_excludes if p]
        else:
            raise TypeError(f"Blog source '{source_id}' exclude_patterns must be a list of strings")

        raw_date_index = raw.get("date_index_url")
        date_index_url = str(raw_date_index).strip() if raw_date_index else None

        raw_pace = raw.get("pace_seconds", 0.0)
        pace_seconds = float(raw_pace) if raw_pace is not None else 0.0
        if pace_seconds < 0:
            raise ValueError(f"Blog source '{source_id}' pace_seconds must be >= 0, got {pace_seconds}")

        enabled = normalize_bool(raw.get("enabled", True), default=True)

        return cls(
            id=source_id,
            name=name,
            home_url=home_url,
            feed_url=feed_url,
            format=fmt,
            tier=tier,
            url_pattern=url_pattern,
            exclude_patterns=exclude_patterns,
            date_index_url=date_index_url,
            pace_seconds=pace_seconds,
            enabled=enabled,
        )


@dataclass
class RawBlogEntry:
    """Intermediate normalized entry parsed from RSS, Atom, sitemap, or HTML index."""

    source: BlogSourceSpec
    title: str
    url: str
    canonical_url: str
    published: datetime | None
    authors: list[str]
    feed_summary: str
    feed_body_html: str


@dataclass
class SourceWatermark:
    """Persisted polling state for a single blog source."""

    source_id: str
    feed_url: str
    etag: str | None = None
    last_modified: str | None = None
    high_water_published: str | None = None
    last_polled_utc: str | None = None


def _is_retryable_http_error(exc: BaseException) -> bool:
    if isinstance(exc, ValueError):
        return False
    if isinstance(exc, requests.HTTPError):
        response = getattr(exc, "response", None)
        status_code = getattr(response, "status_code", None)
        if isinstance(status_code, int) and 400 <= status_code < 500 and status_code not in (408, 409, 429):
            return False
        return True
    if isinstance(exc, (requests.Timeout, requests.ConnectionError, requests.RequestException)):
        return True
    return False


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_datetime(value: datetime | str | None) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return _ensure_utc(value)
    text = str(value).strip()
    if not text:
        return None

    iso_candidate = text
    if iso_candidate.endswith("Z") or iso_candidate.endswith("z"):
        iso_candidate = iso_candidate[:-1] + "+00:00"
    try:
        return _ensure_utc(datetime.fromisoformat(iso_candidate))
    except ValueError:
        pass

    try:
        parsed_rfc = parsedate_to_datetime(text)
        if parsed_rfc is not None:
            return _ensure_utc(parsed_rfc)
    except (TypeError, ValueError, IndexError):
        pass

    cleaned = _ORDINAL_DAY_RE.sub(r"\1", text)
    cleaned = _SEPT_RE.sub("Sep", cleaned)
    cleaned = re.sub(r"\b([A-Za-z]{3})\.", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    for fmt in (
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%Y.%m.%d",
        "%b %d, %Y",
        "%B %d, %Y",
        "%b %d %Y",
        "%B %d %Y",
        "%d %b %Y",
        "%d %B %Y",
        "%d %b, %Y",
        "%d %B, %Y",
    ):
        try:
            return datetime.strptime(cleaned, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def _parse_struct_time(struct_time: Any) -> datetime | None:
    if not struct_time:
        return None
    try:
        return datetime.fromtimestamp(calendar.timegm(struct_time), tz=timezone.utc)
    except Exception:
        return None


def _format_utc_iso(value: datetime | str | None) -> str | None:
    dt = _parse_datetime(value)
    return dt.isoformat() if dt is not None else None


def _url_scheme_variant_key(key: str) -> str | None:
    if key.startswith("url:https://"):
        return "url:http://" + key[len("url:https://") :]
    if key.startswith("url:http://"):
        return "url:https://" + key[len("url:http://") :]
    return None


def _choose_placeholder_prefix(text: str) -> str:
    prefix = "ZXM3PH"
    counter = 0
    while prefix in text:
        counter += 1
        prefix = f"ZXM3PH{counter}Q"
    return prefix


def _elem_classes(elem: etree._Element) -> set[str]:
    raw = elem.get("class") or ""
    return {c.strip() for c in raw.split() if c.strip()}


def _is_in_boilerplate(elem: etree._Element) -> bool:
    cur = elem.getparent()
    while cur is not None:
        if isinstance(cur.tag, str) and cur.tag.lower() in _BOILERPLATE_ANCESTOR_TAGS:
            return True
        cur = cur.getparent()
    return False


def _replace_with_inline_text(elem: etree._Element, text: str) -> None:
    parent = elem.getparent()
    if parent is None:
        return
    tail = elem.tail or ""
    prev = elem.getprevious()
    if prev is not None:
        prev.tail = (prev.tail or "") + text + tail
    else:
        parent.text = (parent.text or "") + text + tail
    parent.remove(elem)


def _replace_with_block_placeholder(elem: etree._Element, token: str) -> None:
    parent = elem.getparent()
    if parent is None:
        return
    parent_tag = parent.tag.lower() if isinstance(parent.tag, str) else ""
    if parent_tag in _INLINE_PARENT_TAGS:
        _replace_with_inline_text(elem, f" {token} ")
        return

    p = lxml_html.Element("p")
    p.text = token
    p.tail = elem.tail
    idx = list(parent).index(elem)
    parent.remove(elem)
    parent.insert(idx, p)

    # Unwrap <figure> around rescued tables/code blocks so trafilatura does not strip them.
    if parent_tag == "figure":
        grandparent = parent.getparent()
        if grandparent is not None:
            fig_idx = list(grandparent).index(parent)
            insert_nodes: list[etree._Element] = []
            for child in list(parent):
                child_tag = child.tag.lower() if isinstance(child.tag, str) else ""
                if child_tag == "figcaption":
                    cap_text = " ".join(child.text_content().split())
                    if cap_text:
                        cap_p = lxml_html.Element("p")
                        cap_p.text = cap_text
                        insert_nodes.append(cap_p)
                else:
                    insert_nodes.append(child)
            if insert_nodes and parent.tail:
                insert_nodes[-1].tail = (insert_nodes[-1].tail or "") + parent.tail
            grandparent.remove(parent)
            for offset, node in enumerate(insert_nodes):
                grandparent.insert(fig_idx + offset, node)


def _detect_code_language(elem: etree._Element) -> str:
    candidates: list[etree._Element] = []
    code_child = elem.find(".//code")
    if code_child is not None:
        candidates.append(code_child)
    pre_child = elem.find(".//pre")
    if pre_child is not None:
        candidates.append(pre_child)
    candidates.append(elem)

    cur = elem.getparent()
    for _ in range(3):
        if cur is None:
            break
        candidates.append(cur)
        cur = cur.getparent()

    for node in candidates:
        for attr in ("data-language", "data-lang", "data-code-language", "lang"):
            val = (node.get(attr) or "").strip()
            if val and val.lower() not in ("en", "en-us", "zh", "zh-cn"):
                cleaned = _LANG_SANITIZE_RE.sub("", val.lower())
                if cleaned:
                    return cleaned
        cls_attr = node.get("class") or ""
        match = _LANG_CLASS_RE.search(cls_attr)
        if match:
            cleaned = _LANG_SANITIZE_RE.sub("", match.group(1).lower())
            if cleaned and cleaned not in ("none", "plain", "plaintext", "text"):
                return cleaned
    return ""


def _extract_code_text(elem: etree._Element) -> str:
    clone = copy.deepcopy(elem)

    for junk in list(clone.xpath(".//button")):
        parent = junk.getparent()
        if parent is not None:
            parent.remove(junk)
    for node in list(clone.iter()):
        if not isinstance(node.tag, str):
            continue
        classes_lower = {c.lower() for c in _elem_classes(node)}
        if classes_lower & _GUTTER_CLASSES:
            parent = node.getparent()
            if parent is not None:
                parent.remove(node)

    line_nodes: list[etree._Element] = []
    for node in clone.iter():
        if node is clone or not isinstance(node.tag, str):
            continue
        classes_lower = {c.lower() for c in _elem_classes(node)}
        if (classes_lower & _CODE_LINE_CLASSES) or (node.get("data-line") is not None):
            line_nodes.append(node)

    line_node_set = set(line_nodes)
    top_lines: list[etree._Element] = []
    for ln in line_nodes:
        cur = ln.getparent()
        has_line_ancestor = False
        while cur is not None:
            if cur in line_node_set:
                has_line_ancestor = True
                break
            cur = cur.getparent()
        if not has_line_ancestor:
            top_lines.append(ln)

    if top_lines:
        raw_lines = [ln.text_content().replace("\r\n", "\n").replace("\r", "\n").rstrip("\n") for ln in top_lines]
        code_text = "\n".join(raw_lines)
    else:
        for br in list(clone.xpath(".//br")):
            _replace_with_inline_text(br, "\n")
        code_text = clone.text_content().replace("\r\n", "\n").replace("\r", "\n")

    lines = code_text.split("\n")
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


def _format_fenced_code(code: str, lang: str = "") -> str:
    max_ticks = 0
    for match in re.finditer(r"`+", code):
        max_ticks = max(max_ticks, len(match.group(0)))
    fence = "`" * max(3, max_ticks + 1)
    return f"{fence}{lang}\n{code}\n{fence}"


def _format_tex(tex: str, *, display: bool) -> str:
    cleaned = tex.strip()
    if not cleaned:
        return ""
    if display:
        if "\n" in cleaned:
            return f"$$\n{cleaned}\n$$"
        return f"$${cleaned}$$"
    return f"${cleaned}$"


def _rescue_code_blocks(
    root: etree._Element,
    prefix: str,
    placeholders: dict[str, tuple[str, bool]],
    main_block_tokens: list[str],
) -> None:
    counter = 0

    def _register(target: etree._Element, code: str, lang: str) -> None:
        nonlocal counter
        if not code.strip():
            return
        token = f"{prefix}CODE{counter}END"
        counter += 1
        placeholders[token] = (_format_fenced_code(code, lang), True)
        if not _is_in_boilerplate(target):
            main_block_tokens.append(token)
        _replace_with_block_placeholder(target, token)

    for tbl in list(root.xpath(".//table")):
        if tbl.getparent() is None:
            continue
        classes_lower = {c.lower() for c in _elem_classes(tbl)}
        if not (classes_lower & _CODE_TABLE_CLASSES):
            continue
        code_cell = tbl.xpath(".//td[contains(@class,'code') or contains(@class,'rouge-code')]")
        target_content = code_cell[0] if code_cell else tbl
        lang = _detect_code_language(target_content) or _detect_code_language(tbl)
        code = _extract_code_text(target_content)
        _register(tbl, code, lang)

    for pre in list(root.xpath(".//pre")):
        if pre.getparent() is None:
            continue
        classes_lower = {c.lower() for c in _elem_classes(pre)}
        if classes_lower & _GUTTER_CLASSES:
            continue
        lang = _detect_code_language(pre)
        code = _extract_code_text(pre)
        if not code.strip():
            continue

        replace_target = pre
        parent = pre.getparent()
        if parent is not None and isinstance(parent.tag, str):
            p_tag = parent.tag.lower()
            p_classes = {c.lower() for c in _elem_classes(parent)}
            is_code_wrapper = (
                (p_tag == "figure" and parent.get("data-rehype-pretty-code-figure") is not None)
                or (
                    p_tag == "div"
                    and (
                        bool(p_classes & _CODE_WRAPPER_CLASSES)
                        or parent.get("data-language") is not None
                        or parent.get("data-lang") is not None
                    )
                    and len(parent.xpath(".//pre")) == 1
                )
            )
            if is_code_wrapper:
                replace_target = parent

        _register(replace_target, code, lang)

    for div in list(root.xpath(".//div")):
        if div.getparent() is None:
            continue
        classes_lower = {c.lower() for c in _elem_classes(div)}
        has_lang_attr = (div.get("data-language") is not None) or (div.get("data-lang") is not None)
        if not (has_lang_attr or (classes_lower & _CODE_WRAPPER_CLASSES)):
            continue
        has_code_structure = bool(div.xpath(".//code")) or any(
            ({c.lower() for c in _elem_classes(child)} & _CODE_LINE_CLASSES) or (child.get("data-line") is not None)
            for child in div.iter()
            if child is not div and isinstance(child.tag, str)
        )
        if not has_code_structure:
            continue
        lang = _detect_code_language(div)
        code = _extract_code_text(div)
        _register(div, code, lang)


def _find_tex_annotation(elem: etree._Element) -> str | None:
    for ann in elem.xpath(".//*[local-name()='annotation']"):
        encoding = (ann.get("encoding") or "").lower()
        if not encoding or "tex" in encoding:
            tex = ann.text_content().strip()
            if tex:
                return tex
    return None


def _rescue_math_dom_nodes(
    root: etree._Element,
    prefix: str,
    placeholders: dict[str, tuple[str, bool]],
) -> int:
    counter = 0

    def _add_math(elem: etree._Element, tex: str, *, display: bool) -> None:
        nonlocal counter
        formatted = _format_tex(tex, display=display)
        if not formatted:
            return
        token = f"{prefix}MATH{counter}END"
        counter += 1
        parent = elem.getparent()
        parent_tag = parent.tag.lower() if (parent is not None and isinstance(parent.tag, str)) else ""
        use_block = display and parent_tag in _BLOCK_CONTAINER_TAGS
        placeholders[token] = (formatted, use_block)
        if use_block:
            _replace_with_block_placeholder(elem, token)
        else:
            _replace_with_inline_text(elem, token)

    for elem in list(root.xpath(".//*[contains(concat(' ', normalize-space(@class), ' '), ' katex-display ')]")):
        if elem.getparent() is None:
            continue
        tex = _find_tex_annotation(elem)
        if tex:
            _add_math(elem, tex, display=True)

    for elem in list(root.xpath(".//*[contains(concat(' ', normalize-space(@class), ' '), ' katex ')]")):
        if elem.getparent() is None:
            continue
        tex = _find_tex_annotation(elem)
        if tex:
            math_nodes = elem.xpath(".//*[local-name()='math']")
            is_display = any((m.get("display") or "").lower() == "block" for m in math_nodes)
            _add_math(elem, tex, display=is_display)

    for script in list(root.xpath(".//script")):
        if script.getparent() is None:
            continue
        script_type = (script.get("type") or "").strip().lower()
        if not script_type.startswith("math/tex"):
            continue
        tex = (script.text or script.text_content() or "").strip()
        if not tex:
            continue
        is_display = "mode=display" in script_type

        prev = script.getprevious()
        while prev is not None and (_elem_classes(prev) & _MATHJAX_SIBLING_CLASSES):
            to_remove = prev
            prev = prev.getprevious()
            parent = to_remove.getparent()
            if parent is not None:
                if to_remove.tail:
                    if prev is not None:
                        prev.tail = (prev.tail or "") + to_remove.tail
                    else:
                        parent.text = (parent.text or "") + to_remove.tail
                parent.remove(to_remove)

        nxt = script.getnext()
        while nxt is not None and (_elem_classes(nxt) & _MATHJAX_SIBLING_CLASSES):
            to_remove = nxt
            nxt = nxt.getnext()
            parent = to_remove.getparent()
            if parent is not None:
                if to_remove.tail:
                    script.tail = (script.tail or "") + to_remove.tail
                parent.remove(to_remove)

        _add_math(script, tex, display=is_display)

    for container in list(root.xpath(".//*[local-name()='mjx-container']")):
        if container.getparent() is None:
            continue
        tex = _find_tex_annotation(container)
        if not tex:
            for math_el in container.xpath(".//*[local-name()='math']"):
                alt = (math_el.get("alttext") or "").strip()
                if alt:
                    tex = alt
                    break
        if not tex:
            mml_nodes = container.xpath(".//*[local-name()='mjx-assistive-mml']")
            if mml_nodes:
                tex = " ".join(mml_nodes[0].text_content().split())
        if tex:
            is_display = (container.get("display") or "").lower() == "true" or any(
                (m.get("display") or "").lower() == "block"
                for m in container.xpath(".//*[local-name()='math']")
            )
            _add_math(container, tex, display=is_display)

    for mml in list(root.xpath(".//*[local-name()='mjx-assistive-mml']")):
        if mml.getparent() is None:
            continue
        tex = _find_tex_annotation(mml) or " ".join(mml.text_content().split())
        if tex:
            is_display = any(
                (m.get("display") or "").lower() == "block"
                for m in mml.xpath(".//*[local-name()='math']")
            )
            _add_math(mml, tex, display=is_display)

    for math_el in list(root.xpath(".//*[local-name()='math']")):
        if math_el.getparent() is None:
            continue
        tex = _find_tex_annotation(math_el)
        if tex:
            is_display = (math_el.get("display") or "").lower() == "block"
            _add_math(math_el, tex, display=is_display)

    return counter


def _protect_raw_latex_in_text_nodes(
    root: etree._Element,
    prefix: str,
    placeholders: dict[str, tuple[str, bool]],
    start_counter: int,
) -> None:
    counter = start_counter

    def _replace_raw(text: str) -> str:
        nonlocal counter
        if "$" not in text and "\\" not in text:
            return text

        def _sub(match: re.Match[str]) -> str:
            nonlocal counter
            raw = match.group(0)
            if match.group("sd") is not None:
                inner = raw[1:-1]
                if not _SINGLE_DOLLAR_MATH_SIGNAL_RE.search(inner):
                    return raw
            token = f"{prefix}MATH{counter}END"
            counter += 1
            placeholders[token] = (raw, False)
            return token

        return _RAW_LATEX_RE.sub(_sub, text)

    def _walk(elem: etree._Element, *, skip_children: bool = False) -> None:
        tag = elem.tag.lower() if isinstance(elem.tag, str) else ""
        is_skipped = skip_children or (tag in _SKIP_RAW_LATEX_TAGS)
        if not is_skipped and elem.text:
            elem.text = _replace_raw(elem.text)
        for child in elem:
            _walk(child, skip_children=is_skipped)
            if not is_skipped and child.tail:
                child.tail = _replace_raw(child.tail)

    _walk(root)


def _table_to_gfm(table: etree._Element) -> str:
    rows: list[list[str]] = []
    for tr in table.xpath(".//tr"):
        ancestor_tbl = tr.getparent()
        while ancestor_tbl is not None and (
            not isinstance(ancestor_tbl.tag, str) or ancestor_tbl.tag.lower() != "table"
        ):
            ancestor_tbl = ancestor_tbl.getparent()
        if ancestor_tbl is not table:
            continue

        cells = [
            child
            for child in tr
            if isinstance(child.tag, str) and child.tag.lower() in ("th", "td")
        ]
        if not cells:
            continue

        row_values: list[str] = []
        for cell in cells:
            cell_clone = copy.deepcopy(cell)
            for br in list(cell_clone.xpath(".//br")):
                _replace_with_inline_text(br, " ")
            text = " ".join(cell_clone.text_content().split())
            text = text.replace("|", r"\|")
            try:
                colspan = max(1, min(20, int(cell.get("colspan") or 1)))
            except ValueError:
                colspan = 1
            row_values.append(text)
            if colspan > 1:
                row_values.extend([""] * (colspan - 1))

        if any(val for val in row_values):
            rows.append(row_values)

    if not rows:
        return ""

    ncols = max(len(r) for r in rows)
    normalized = [r + [""] * (ncols - len(r)) for r in rows]
    header = normalized[0]
    separator = ["---"] * ncols
    body = normalized[1:]

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(separator) + " |",
    ]
    for r in body:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def _rescue_tables(
    root: etree._Element,
    prefix: str,
    placeholders: dict[str, tuple[str, bool]],
    main_block_tokens: list[str],
) -> None:
    counter = 0
    for tbl in list(root.xpath(".//table")):
        if tbl.getparent() is None:
            continue
        if (tbl.get("role") or "").lower() == "presentation":
            continue
        classes_lower = {c.lower() for c in _elem_classes(tbl)}
        if classes_lower & _CODE_TABLE_CLASSES:
            continue

        gfm = _table_to_gfm(tbl)
        if not gfm:
            continue

        token = f"{prefix}TBL{counter}END"
        counter += 1
        placeholders[token] = (gfm, True)
        if not _is_in_boilerplate(tbl):
            main_block_tokens.append(token)
        _replace_with_block_placeholder(tbl, token)


def _restore_placeholders(text: str, placeholders: dict[str, tuple[str, bool]]) -> str:
    if not placeholders:
        return text

    result = text
    for token, (replacement, is_block) in placeholders.items():
        if not is_block or token not in result:
            continue
        result = re.sub(
            rf"[ \t]*{re.escape(token)}[ \t]*",
            lambda _m, rep=replacement: f"\n\n{rep}\n\n",
            result,
        )

    inline_items = [
        (token, replacement)
        for token, (replacement, is_block) in placeholders.items()
        if not is_block and token in result
    ]
    if inline_items:
        restored_lines: list[str] = []
        for line in result.split("\n"):
            is_table_row = line.lstrip().startswith("|")
            for token, replacement in inline_items:
                if token not in line:
                    continue
                if is_table_row:
                    rep = re.sub(r"(?<!\\)\|", r"\\|", replacement)
                    rep = " ".join(rep.splitlines())
                else:
                    rep = replacement
                line = line.replace(token, rep)
            restored_lines.append(line)
        result = "\n".join(restored_lines)

    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()


def _lxml_fallback_text(root: etree._Element) -> str:
    clone = copy.deepcopy(root)
    for tag in ("script", "style", "noscript", "nav", "header", "footer", "aside"):
        for node in list(clone.xpath(f".//{tag}")):
            parent = node.getparent()
            if parent is not None:
                parent.remove(node)

    blocks: list[str] = []
    for elem in clone.xpath(".//h1|.//h2|.//h3|.//h4|.//p|.//li"):
        text = " ".join(elem.text_content().split())
        if not text:
            continue
        tag = elem.tag.lower()
        if tag.startswith("h") and len(tag) == 2 and tag[1].isdigit():
            blocks.append(f"{'#' * int(tag[1])} {text}")
        elif tag == "li":
            blocks.append(f"- {text}")
        else:
            blocks.append(text)

    if blocks:
        return "\n\n".join(blocks)
    return " ".join(clone.text_content().split())


def _extract_single_html(raw_html: str) -> tuple[str, bool]:
    cleaned_input = (raw_html or "").strip()
    if not cleaned_input:
        return "", False

    if "<" not in cleaned_input:
        return html_lib.unescape(cleaned_input).strip(), False

    try:
        root = lxml_html.fromstring(cleaned_input)
    except (etree.ParserError, ValueError):
        raw_out = trafilatura.extract(
            cleaned_input,
            output_format="markdown",
            include_tables=True,
            include_formatting=True,
            include_links=True,
            include_comments=False,
            favor_recall=True,
        )
        return (raw_out or "").strip(), False

    prefix = _choose_placeholder_prefix(cleaned_input)
    placeholders: dict[str, tuple[str, bool]] = {}
    main_block_tokens: list[str] = []

    _rescue_code_blocks(root, prefix, placeholders, main_block_tokens)
    math_count = _rescue_math_dom_nodes(root, prefix, placeholders)
    _protect_raw_latex_in_text_nodes(root, prefix, placeholders, math_count)
    _rescue_tables(root, prefix, placeholders, main_block_tokens)

    preprocessed_html = lxml_html.tostring(root, encoding="unicode")
    extracted = trafilatura.extract(
        preprocessed_html,
        output_format="markdown",
        include_tables=True,
        include_formatting=True,
        include_links=True,
        include_comments=False,
        favor_recall=True,
    )

    if extracted:
        missing_blocks = [tok for tok in main_block_tokens if tok not in extracted]
        if missing_blocks:
            extracted = extracted.rstrip() + "\n\n" + "\n\n".join(missing_blocks)
        restored = _restore_placeholders(extracted, placeholders)
        return restored, bool(placeholders)

    fallback_raw = _lxml_fallback_text(root)
    if fallback_raw:
        restored = _restore_placeholders(fallback_raw, placeholders)
        return restored, bool(placeholders)

    return "", False


def extract_blog_markdown(html: str, *, feed_body: str = "") -> str:
    """M3 hybrid HTML-to-Markdown extractor with math, GFM table, and fenced code rescue.

    Protects KaTeX/MathJax nodes, raw LaTeX delimiters, HTML tables, and fenced code blocks
    behind alphanumeric placeholders before running trafilatura, then restores them cleanly.
    Falls back to ``feed_body`` when ``html`` is empty or yields tiny/empty extraction.
    """
    primary_md = ""
    has_rescued = False
    if html and html.strip():
        primary_md, has_rescued = _extract_single_html(html)
        if len(primary_md) >= _MIN_EXTRACTED_CHARS or (has_rescued and primary_md):
            return primary_md

    if feed_body and feed_body.strip():
        fallback_md, _ = _extract_single_html(feed_body)
        if fallback_md:
            return fallback_md

    return primary_md


class WatermarkStore:
    """SQLite per-source HTTP cache, high-water timestamp, and canonical dedup store."""

    _SCHEMA_SQL = """
    CREATE TABLE IF NOT EXISTS sources (
        source_id TEXT PRIMARY KEY,
        feed_url TEXT NOT NULL,
        etag TEXT,
        last_modified TEXT,
        high_water_published TEXT,
        last_polled_utc TEXT
    );
    CREATE TABLE IF NOT EXISTS seen_items (
        canonical_key TEXT PRIMARY KEY,
        source_id TEXT NOT NULL,
        canonical_url TEXT NOT NULL,
        title_fp TEXT NOT NULL,
        published_utc TEXT,
        first_seen_utc TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_seen_items_source_title
        ON seen_items (source_id, title_fp);
    """

    def __init__(self, db_path: Path | str, *, read_only: bool = False) -> None:
        self.db_path = Path(db_path).expanduser()
        self.read_only = read_only
        self._conn: sqlite3.Connection | None = None

        if self.read_only:
            if self.db_path.exists():
                uri = f"file:{self.db_path.resolve()}?mode=ro"
                self._conn = sqlite3.connect(uri, uri=True)
                self._conn.row_factory = sqlite3.Row
        else:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.db_path))
            self._conn.row_factory = sqlite3.Row
            self._conn.executescript(self._SCHEMA_SQL)
            self._conn.commit()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> WatermarkStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def get_source(self, source_id: str) -> SourceWatermark | None:
        if self._conn is None:
            return None
        try:
            row = self._conn.execute(
                """
                SELECT source_id, feed_url, etag, last_modified, high_water_published, last_polled_utc
                FROM sources
                WHERE source_id = ?
                """,
                (source_id,),
            ).fetchone()
        except sqlite3.OperationalError:
            return None
        if row is None:
            return None
        return SourceWatermark(
            source_id=row["source_id"],
            feed_url=row["feed_url"],
            etag=row["etag"],
            last_modified=row["last_modified"],
            high_water_published=row["high_water_published"],
            last_polled_utc=row["last_polled_utc"],
        )

    def _monotonic_high_water(
        self,
        existing_iso: str | None,
        candidate: datetime | str | None,
    ) -> str | None:
        existing_dt = _parse_datetime(existing_iso)
        candidate_dt = _parse_datetime(candidate)
        if candidate_dt is None:
            return existing_dt.isoformat() if existing_dt is not None else existing_iso
        if existing_dt is None or candidate_dt > existing_dt:
            return candidate_dt.isoformat()
        return existing_dt.isoformat()

    def record_source_poll(
        self,
        source_id: str,
        feed_url: str,
        etag: str | None = None,
        last_modified: str | None = None,
        high_water_published: datetime | str | None = None,
        *,
        polled_at: datetime | None = None,
    ) -> None:
        """Upsert source polling metadata, preserving real feed_url and monotonic high_water."""
        if self.read_only or self._conn is None:
            return

        existing = self.get_source(source_id)
        resolved_feed_url = (feed_url or "").strip() or (existing.feed_url if existing else "")
        if not resolved_feed_url:
            raise ValueError(f"feed_url is required when recording source '{source_id}'")

        resolved_etag = etag if etag is not None else (existing.etag if existing else None)
        resolved_lm = last_modified if last_modified is not None else (existing.last_modified if existing else None)
        resolved_hw = self._monotonic_high_water(
            existing.high_water_published if existing else None,
            high_water_published,
        )
        polled_iso = _ensure_utc(polled_at or datetime.now(timezone.utc)).isoformat()

        with self._conn:
            self._conn.execute(
                """
                INSERT INTO sources (
                    source_id, feed_url, etag, last_modified, high_water_published, last_polled_utc
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_id) DO UPDATE SET
                    feed_url = CASE
                        WHEN excluded.feed_url != '' THEN excluded.feed_url
                        ELSE sources.feed_url
                    END,
                    etag = excluded.etag,
                    last_modified = excluded.last_modified,
                    high_water_published = excluded.high_water_published,
                    last_polled_utc = excluded.last_polled_utc
                """,
                (source_id, resolved_feed_url, resolved_etag, resolved_lm, resolved_hw, polled_iso),
            )

    def is_seen(
        self,
        canonical_id: str = "",
        *,
        source_id: str | None = None,
        title: str | None = None,
        title_fp: str | None = None,
        url: str | None = None,
    ) -> bool:
        """Return True if item matches seen_items by canonical_key (incl. http/https variant) or (source_id, title_fp)."""
        if self._conn is None:
            return False

        resolved_key = (canonical_id or "").strip()
        if not resolved_key and (url or title):
            resolved_key = canonical_key(url=url, title=title)

        resolved_fp = (title_fp if title_fp is not None else normalize_title(title)).strip()

        try:
            if resolved_key:
                keys_to_check = [resolved_key]
                alt = _url_scheme_variant_key(resolved_key)
                if alt:
                    keys_to_check.append(alt)
                placeholders = ",".join("?" for _ in keys_to_check)
                row = self._conn.execute(
                    f"SELECT 1 FROM seen_items WHERE canonical_key IN ({placeholders}) LIMIT 1",
                    tuple(keys_to_check),
                ).fetchone()
                if row is not None:
                    return True

            if source_id and resolved_fp:
                row = self._conn.execute(
                    "SELECT 1 FROM seen_items WHERE source_id = ? AND title_fp = ? LIMIT 1",
                    (source_id, resolved_fp),
                ).fetchone()
                if row is not None:
                    return True
        except sqlite3.OperationalError:
            return False

        return False

    def is_before_high_water(
        self,
        source_id: str,
        published: datetime | str | None,
    ) -> bool:
        """Return True iff the source has a recorded high_water_published and published < high_water."""
        pub_dt = _parse_datetime(published)
        if pub_dt is None:
            return False
        source = self.get_source(source_id)
        if source is None or not source.high_water_published:
            return False
        hw_dt = _parse_datetime(source.high_water_published)
        if hw_dt is None:
            return False
        return pub_dt < hw_dt

    def mark_seen(
        self,
        *,
        canonical_id: str = "",
        source_id: str,
        canonical_url: str,
        title: str = "",
        title_fp: str | None = None,
        published: datetime | str | None = None,
        feed_url: str | None = None,
        seen_at: datetime | None = None,
    ) -> None:
        """Record a seen item and monotonically advance source high_water_published when possible."""
        if self.read_only or self._conn is None:
            return

        canon_url = canonicalize_url(canonical_url) or canonical_url.strip()
        resolved_key = (canonical_id or "").strip() or canonical_key(url=canon_url, title=title)
        if not resolved_key:
            raise ValueError("Cannot mark_seen without a non-empty canonical_id, canonical_url, or title")

        resolved_fp = (title_fp if title_fp is not None else normalize_title(title)).strip()
        published_iso = _format_utc_iso(published)
        first_seen_iso = _ensure_utc(seen_at or datetime.now(timezone.utc)).isoformat()

        with self._conn:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO seen_items (
                    canonical_key, source_id, canonical_url, title_fp, published_utc, first_seen_utc
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (resolved_key, source_id, canon_url, resolved_fp, published_iso, first_seen_iso),
            )

        if published_iso is not None:
            existing = self.get_source(source_id)
            if existing is not None:
                new_hw = self._monotonic_high_water(existing.high_water_published, published_iso)
                if new_hw != existing.high_water_published:
                    with self._conn:
                        self._conn.execute(
                            "UPDATE sources SET high_water_published = ? WHERE source_id = ?",
                            (new_hw, source_id),
                        )
            elif feed_url and feed_url.strip():
                self.record_source_poll(
                    source_id=source_id,
                    feed_url=feed_url.strip(),
                    high_water_published=published_iso,
                    polled_at=seen_at,
                )


def _url_matches_spec(url: str, spec: BlogSourceSpec) -> bool:
    if not url:
        return False
    parsed = urlsplit(url)
    if parsed.scheme not in ("http", "https"):
        return False
    if spec.url_pattern and not re.search(spec.url_pattern, url):
        return False
    for pattern in spec.exclude_patterns:
        if re.search(pattern, url):
            return False
    return True


def _extract_date_from_text(text: str) -> datetime | None:
    if not text:
        return None
    for pat in _HTML_DATE_PATTERNS:
        match = pat.search(text)
        if match:
            dt = _parse_datetime(match.group(1))
            if dt is not None:
                return dt
    return None


def _extract_date_from_element(elem: etree._Element) -> datetime | None:
    for time_el in elem.xpath(".//time"):
        dt = _parse_datetime(time_el.get("datetime"))
        if dt is not None:
            return dt
        dt = _extract_date_from_text(" ".join(time_el.text_content().split()))
        if dt is not None:
            return dt

    for attr in ("data-date", "data-published", "datetime"):
        dt = _parse_datetime(elem.get(attr))
        if dt is not None:
            return dt

    for meta in elem.xpath(".//meta[@itemprop='datePublished']"):
        dt = _parse_datetime(meta.get("content"))
        if dt is not None:
            return dt

    return _extract_date_from_text(" ".join(elem.text_content().split()))


def _extract_title_from_link_or_card(link_el: etree._Element, card_el: etree._Element | None = None) -> str:
    for heading in link_el.xpath(".//h1|.//h2|.//h3|.//h4"):
        text = " ".join(heading.text_content().split())
        if text:
            return text
    clone = copy.deepcopy(link_el)
    for time_el in list(clone.xpath(".//time")):
        parent = time_el.getparent()
        if parent is not None:
            parent.remove(time_el)
    link_text = " ".join(clone.text_content().split())
    if link_text and _extract_date_from_text(link_text) is None:
        return link_text
    if card_el is not None:
        for heading in card_el.xpath(".//h1|.//h2|.//h3|.//h4"):
            text = " ".join(heading.text_content().split())
            if text:
                return text
    return link_text


def _parse_html_index_entries(
    index_html: str,
    base_url: str,
    spec: BlogSourceSpec,
) -> dict[str, tuple[datetime | None, str, str]]:
    if not index_html or not index_html.strip():
        return {}
    try:
        root = lxml_html.fromstring(index_html)
    except (etree.ParserError, ValueError):
        return {}

    matched_links: list[tuple[etree._Element, str, str]] = []
    for anchor in root.xpath(".//a[@href]"):
        href = (anchor.get("href") or "").strip()
        if not href or href.startswith(("#", "mailto:", "javascript:")):
            continue
        abs_url = urljoin(base_url, href)
        if not _url_matches_spec(abs_url, spec):
            continue
        canon = canonicalize_url(abs_url)
        if canon:
            matched_links.append((anchor, canon, abs_url))

    link_urls_by_node: dict[etree._Element, set[str]] = {}
    for anchor, canon, _ in matched_links:
        cur: etree._Element | None = anchor
        for _ in range(6):
            if cur is None:
                break
            link_urls_by_node.setdefault(cur, set()).add(canon)
            cur = cur.getparent()

    results: dict[str, tuple[datetime | None, str, str]] = {}
    for anchor, canon, abs_url in matched_links:
        found_dt = _extract_date_from_element(anchor)
        card_el: etree._Element | None = None

        if found_dt is None:
            for sibling in (anchor.getprevious(), anchor.getnext()):
                if sibling is not None and len(link_urls_by_node.get(sibling, set())) == 0:
                    dt = _extract_date_from_element(sibling)
                    if dt is not None:
                        found_dt = dt
                        break

        cur = anchor.getparent()
        for _ in range(4):
            if cur is None:
                break
            if len(link_urls_by_node.get(cur, set())) > 1:
                break
            card_el = cur
            if found_dt is None:
                dt = _extract_date_from_element(cur)
                if dt is not None:
                    found_dt = dt
                    break
            cur = cur.getparent()

        title = _extract_title_from_link_or_card(anchor, card_el)
        existing = results.get(canon)
        if existing is None:
            results[canon] = (found_dt, title, abs_url)
        else:
            prev_dt, prev_title, prev_url = existing
            results[canon] = (
                prev_dt or found_dt,
                prev_title if len(prev_title) >= len(title) else title,
                prev_url,
            )

    return results


def _title_from_slug(url: str) -> str:
    path = urlsplit(url).path.rstrip("/")
    slug = path.rsplit("/", 1)[-1] if path else ""
    slug = re.sub(r"\.[a-zA-Z0-9]+$", "", slug)
    return " ".join(part.capitalize() for part in re.split(r"[-_]+", slug) if part) or url


def _decode_html_response(resp: Any) -> str:
    """Decode an HTTP HTML response without ISO-8859-1 mojibake on charset-less text/html."""
    headers = getattr(resp, "headers", None) or {}
    content_type = ""
    if hasattr(headers, "items"):
        for k, v in headers.items():
            if str(k).lower() == "content-type":
                content_type = str(v or "")
                break

    if _CONTENT_TYPE_CHARSET_RE.search(content_type):
        return getattr(resp, "text", "") or ""

    raw_bytes = getattr(resp, "content", None)
    if isinstance(raw_bytes, (bytes, bytearray)) and raw_bytes:
        byte_data = bytes(raw_bytes)
        head_probe = byte_data[:4096].decode("ascii", errors="ignore")
        meta_match = _HTML_META_CHARSET_RE.search(head_probe)
        if meta_match:
            meta_charset = (meta_match.group(1) or meta_match.group(2) or "").strip()
            if meta_charset:
                try:
                    return byte_data.decode(meta_charset)
                except (LookupError, UnicodeDecodeError):
                    pass
        try:
            return byte_data.decode("utf-8")
        except UnicodeDecodeError:
            pass
        apparent = getattr(resp, "apparent_encoding", None)
        if isinstance(apparent, str) and apparent.strip():
            try:
                return byte_data.decode(apparent.strip(), errors="replace")
            except LookupError:
                pass
        return getattr(resp, "text", "") or byte_data.decode("utf-8", errors="replace")

    return getattr(resp, "text", "") or ""


def _extract_jsonld_date_published(node: Any) -> datetime | None:
    if isinstance(node, list):
        for elem in node:
            found = _extract_jsonld_date_published(elem)
            if found is not None:
                return found
    elif isinstance(node, dict):
        if node.get("datePublished"):
            found = _parse_datetime(str(node["datePublished"]))
            if found is not None:
                return found
        if "@graph" in node:
            return _extract_jsonld_date_published(node["@graph"])
    return None


def _extract_html_metadata(raw_html: str) -> tuple[str, list[str], datetime | None]:
    if not raw_html or "<" not in raw_html:
        return "", [], None
    try:
        root = lxml_html.fromstring(raw_html)
    except (etree.ParserError, ValueError):
        return "", [], None

    title = ""
    for xpath_expr in (
        "//meta[@property='og:title']/@content",
        "//meta[@name='twitter:title']/@content",
    ):
        vals = root.xpath(xpath_expr)
        if vals and str(vals[0]).strip():
            title = " ".join(str(vals[0]).split())
            break
    if not title:
        for tag in ("h1", "title"):
            nodes = root.xpath(f".//{tag}")
            if nodes:
                text = " ".join(nodes[0].text_content().split())
                if text:
                    title = text
                    break

    authors: list[str] = []
    for xpath_expr in (
        "//meta[@name='author']/@content",
        "//meta[@property='article:author']/@content",
    ):
        for val in root.xpath(xpath_expr):
            candidate = " ".join(str(val).split())
            if candidate and not candidate.startswith(("http://", "https://")):
                for part in candidate.split(","):
                    name = part.strip()
                    if name and name not in authors:
                        authors.append(name)

    published: datetime | None = None
    for xpath_expr in (
        "//meta[@property='article:published_time']/@content",
        "//meta[@name='pubdate']/@content",
        "//meta[@name='publish_date']/@content",
        "//meta[@name='date']/@content",
        "//meta[@itemprop='datePublished']/@content",
    ):
        vals = root.xpath(xpath_expr)
        if vals:
            published = _parse_datetime(str(vals[0]))
            if published is not None:
                break

    if published is None:
        for script in root.xpath("//script[@type='application/ld+json']"):
            try:
                data = json.loads(script.text_content() or "")
            except (json.JSONDecodeError, ValueError):
                continue
            published = _extract_jsonld_date_published(data)
            if published is not None:
                break

    if published is None:
        article_times = list(root.xpath(".//article//time"))
        fallback_times = [el for el in root.xpath(".//time") if not _is_in_boilerplate(el)]
        for time_el in (*article_times, *fallback_times):
            published = _parse_datetime(time_el.get("datetime")) or _extract_date_from_text(
                " ".join(time_el.text_content().split())
            )
            if published is not None:
                break

    return title, authors, published


def _clean_plain_summary(text: str) -> str:
    if not text:
        return ""
    if "<" in text:
        try:
            root = lxml_html.fromstring(text)
            return " ".join(root.text_content().split())
        except (etree.ParserError, ValueError):
            pass
    return " ".join(html_lib.unescape(text).split())


def _build_lead_excerpt(markdown_text: str, feed_summary: str, *, max_chars: int = 500) -> str:
    cleaned_summary = _clean_plain_summary(feed_summary)
    if len(cleaned_summary) >= 80:
        return cleaned_summary[:max_chars].rstrip()

    stripped = _MD_FENCE_STRIP_RE.sub("", markdown_text or "")
    prose_lines: list[str] = []
    for line in stripped.splitlines():
        s = line.strip()
        if not s or _MD_TABLE_LINE_RE.match(s) or s.startswith("#"):
            continue
        s = _MD_HEADING_PREFIX_RE.sub("", s)
        s = _MD_LINK_RE.sub(r"\1", s)
        prose_lines.append(s)
        if sum(len(x) for x in prose_lines) >= max_chars:
            break

    prose = " ".join(prose_lines).strip()
    if prose:
        return prose[:max_chars].rstrip()
    return cleaned_summary[:max_chars].rstrip()


@register_retriever("blog")
class BlogRetriever(BaseRetriever):
    """Retrieve technical blog posts via RSS/Atom/sitemap/HTML index with SQLite watermarking."""

    def __init__(self, config: DictConfig) -> None:
        super().__init__(config)
        self.has_failures = False
        self.sources: list[BlogSourceSpec] = [
            BlogSourceSpec.from_config(entry)
            for entry in (self.retriever_config.get("sources") or [])
        ]
        self.watermark_path = Path(
            str(self.retriever_config.get("watermark_path") or DEFAULT_WATERMARK_PATH)
        ).expanduser()
        self.lookback_days = int(self.retriever_config.get("lookback_days") or DEFAULT_LOOKBACK_DAYS)
        self.timeout_seconds = float(
            self.retriever_config.get("timeout_seconds") or DEFAULT_TIMEOUT_SECONDS
        )
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": DEFAULT_USER_AGENT,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            }
        )

    @retry(
        retry=retry_if_exception(_is_retryable_http_error),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def _fetch_url(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        allow_304: bool = False,
    ) -> requests.Response:
        response = self.session.get(url, headers=headers, timeout=self.timeout_seconds)
        if allow_304 and response.status_code == 304:
            return response
        response.raise_for_status()
        return response

    def _parse_rss_or_atom(self, spec: BlogSourceSpec, raw_content: bytes | str) -> list[RawBlogEntry]:
        feed = feedparser.parse(raw_content)
        entries = list(getattr(feed, "entries", []) or [])
        if getattr(feed, "bozo", False) and not entries:
            raise RuntimeError(f"Malformed {spec.format} feed for {spec.id}: {getattr(feed, 'bozo_exception', None)}")

        base_url = spec.home_url or spec.feed_url
        parsed: list[RawBlogEntry] = []
        for entry in entries:
            raw_link = (entry.get("link") or entry.get("id") or "").strip()
            if not raw_link:
                continue
            abs_url = urljoin(base_url, raw_link)
            if not _url_matches_spec(abs_url, spec):
                continue
            canon_url = canonicalize_url(abs_url)
            if not canon_url:
                continue

            title = " ".join((entry.get("title") or "").split())
            published = (
                _parse_struct_time(entry.get("published_parsed"))
                or _parse_struct_time(entry.get("updated_parsed"))
                or _parse_struct_time(entry.get("created_parsed"))
                or _parse_datetime(entry.get("published"))
                or _parse_datetime(entry.get("updated"))
            )

            authors: list[str] = []
            raw_authors = entry.get("authors") or []
            for a in raw_authors:
                name = (a.get("name") if isinstance(a, dict) else getattr(a, "name", str(a))) or ""
                name = name.strip()
                if name and name not in authors:
                    authors.append(name)
            if not authors:
                single_author = (entry.get("author") or "").strip()
                if single_author:
                    authors = [a.strip() for a in single_author.split(",") if a.strip()]

            body_html = ""
            content_list = entry.get("content") or []
            if content_list:
                values = [
                    (c.get("value") if isinstance(c, dict) else getattr(c, "value", "")) or ""
                    for c in content_list
                ]
                non_empty = [v for v in values if v.strip()]
                if non_empty:
                    body_html = max(non_empty, key=len)

            raw_summary = entry.get("summary") or entry.get("description") or ""
            if not body_html:
                body_html = raw_summary
            summary = _clean_plain_summary(raw_summary)

            parsed.append(
                RawBlogEntry(
                    source=spec,
                    title=title,
                    url=abs_url,
                    canonical_url=canon_url,
                    published=published,
                    authors=authors,
                    feed_summary=summary,
                    feed_body_html=body_html,
                )
            )
        return parsed

    def _parse_sitemap(self, spec: BlogSourceSpec, raw_content: bytes | str) -> list[RawBlogEntry]:
        raw_bytes = raw_content.encode("utf-8") if isinstance(raw_content, str) else raw_content
        parser = etree.XMLParser(recover=True, resolve_entities=False, no_network=True)
        root = etree.fromstring(raw_bytes, parser=parser)
        if root is None:
            raise RuntimeError(f"Empty or unparseable sitemap XML for {spec.id}")

        date_index_map: dict[str, tuple[datetime | None, str, str]] = {}
        if spec.date_index_url:
            try:
                idx_resp = self._fetch_url(spec.date_index_url)
                date_index_map = _parse_html_index_entries(
                    _decode_html_response(idx_resp), spec.date_index_url, spec
                )
            except Exception as exc:
                logger.warning(
                    f"Failed to fetch/parse date_index_url {spec.date_index_url} for {spec.id}: {exc}; "
                    "falling back to sitemap <lastmod>."
                )

        entries: list[RawBlogEntry] = []
        for url_el in root.xpath("//*[local-name()='url']"):
            loc_nodes = url_el.xpath("./*[local-name()='loc']")
            if not loc_nodes or not loc_nodes[0].text:
                continue
            loc = loc_nodes[0].text.strip()
            if not _url_matches_spec(loc, spec):
                continue
            canon_url = canonicalize_url(loc)
            if not canon_url:
                continue

            lastmod_nodes = url_el.xpath("./*[local-name()='lastmod']")
            lastmod_dt = _parse_datetime(lastmod_nodes[0].text) if (lastmod_nodes and lastmod_nodes[0].text) else None

            idx_info = date_index_map.get(canon_url)
            if idx_info is not None:
                idx_dt, idx_title, _ = idx_info
                published = idx_dt if idx_dt is not None else lastmod_dt
                title = idx_title or _title_from_slug(canon_url)
            else:
                published = lastmod_dt
                title = _title_from_slug(canon_url)

            entries.append(
                RawBlogEntry(
                    source=spec,
                    title=title,
                    url=loc,
                    canonical_url=canon_url,
                    published=published,
                    authors=[],
                    feed_summary="",
                    feed_body_html="",
                )
            )
        return entries

    def _parse_html_index(self, spec: BlogSourceSpec, html_text: str) -> list[RawBlogEntry]:
        index_map = _parse_html_index_entries(html_text, spec.feed_url, spec)
        entries: list[RawBlogEntry] = []
        for canon_url, (published, title, abs_url) in index_map.items():
            entries.append(
                RawBlogEntry(
                    source=spec,
                    title=title or _title_from_slug(canon_url),
                    url=abs_url,
                    canonical_url=canon_url,
                    published=published,
                    authors=[],
                    feed_summary="",
                    feed_body_html="",
                )
            )
        return entries

    def _poll_source_entries(
        self,
        spec: BlogSourceSpec,
        store: WatermarkStore,
        *,
        days: int | None,
        ignore_watermark: bool,
        now: datetime,
    ) -> tuple[list[RawBlogEntry], str | None, str | None, bool]:
        headers: dict[str, str] = {}
        wm = None if ignore_watermark else store.get_source(spec.id)
        if wm is not None:
            if wm.etag:
                headers["If-None-Match"] = wm.etag
            if wm.last_modified:
                headers["If-Modified-Since"] = wm.last_modified

        resp = self._fetch_url(spec.feed_url, headers=headers or None, allow_304=True)
        resp_etag = resp.headers.get("ETag") if hasattr(resp, "headers") else None
        resp_lm = resp.headers.get("Last-Modified") if hasattr(resp, "headers") else None

        if resp.status_code == 304:
            logger.debug(f"Blog source '{spec.id}' returned 304 Not Modified; skipping parse.")
            store.record_source_poll(
                spec.id,
                spec.feed_url,
                etag=resp_etag or (wm.etag if wm else None),
                last_modified=resp_lm or (wm.last_modified if wm else None),
                polled_at=now,
            )
            return [], resp_etag, resp_lm, True

        raw_payload = getattr(resp, "content", None) or getattr(resp, "text", "")
        if spec.format in ("rss", "atom"):
            all_entries = self._parse_rss_or_atom(spec, raw_payload)
        elif spec.format == "sitemap":
            all_entries = self._parse_sitemap(spec, raw_payload)
        elif spec.format == "html_index":
            text_payload = _decode_html_response(resp)
            all_entries = self._parse_html_index(spec, text_payload)
        else:
            raise ValueError(f"Unsupported blog source format: {spec.format}")

        effective_days = days if days is not None else self.lookback_days
        cutoff_utc = now - timedelta(days=effective_days)

        filtered: list[RawBlogEntry] = []
        seen_keys: set[str] = set()
        seen_title_fps: set[str] = set()

        for entry in all_entries:
            cid = canonical_key(url=entry.canonical_url, title=entry.title)
            tfp = normalize_title(entry.title)

            if cid and cid in seen_keys:
                continue
            if tfp and tfp in seen_title_fps:
                continue

            if not ignore_watermark and store.is_seen(
                cid,
                source_id=spec.id,
                title_fp=tfp,
                url=entry.canonical_url,
            ):
                continue

            if entry.published is not None:
                if entry.published < cutoff_utc:
                    continue
                if not ignore_watermark and days is None and store.is_before_high_water(spec.id, entry.published):
                    continue

            if cid:
                seen_keys.add(cid)
            if tfp:
                seen_title_fps.add(tfp)
            filtered.append(entry)

        return filtered, resp_etag, resp_lm, False

    def convert_to_paper(
        self,
        raw_paper: RawBlogEntry,
        *,
        cutoff_utc: datetime | None = None,
    ) -> Paper | None:
        """Fetch full article HTML (with feed fallback) and construct a blog Paper."""
        spec = raw_paper.source
        raw_html = ""
        try:
            resp = self._fetch_url(raw_paper.url)
            raw_html = _decode_html_response(resp)
        except Exception as exc:
            if raw_paper.feed_body_html or raw_paper.feed_summary:
                logger.warning(
                    f"Article HTML fetch failed for '{raw_paper.title or raw_paper.url}' "
                    f"({spec.id}): {exc}; falling back to feed body/summary."
                )
            else:
                logger.warning(
                    f"Article HTML fetch failed for '{raw_paper.title or raw_paper.url}' "
                    f"({spec.id}) with no feed fallback: {exc}"
                )
                self.has_failures = True
                return None

        html_title, html_authors, html_published = _extract_html_metadata(raw_html)
        fallback_slug_title = _title_from_slug(raw_paper.canonical_url)

        title = raw_paper.title.strip()
        if (not title or title == fallback_slug_title) and html_title:
            title = html_title
        if not title:
            title = fallback_slug_title

        authors = list(raw_paper.authors) or html_authors or [spec.name]
        if spec.format == "sitemap" and html_published is not None:
            published_dt: datetime | None = html_published
        else:
            published_dt = raw_paper.published or html_published

        if cutoff_utc is not None and published_dt is not None and published_dt < cutoff_utc:
            logger.debug(
                f"Skipping stale blog post '{title}' ({spec.id}): "
                f"published {published_dt.isoformat()} < cutoff {cutoff_utc.isoformat()}"
            )
            return None

        published_iso = published_dt.isoformat() if published_dt is not None else None

        extracted_md = extract_blog_markdown(
            raw_html,
            feed_body=raw_paper.feed_body_html or raw_paper.feed_summary,
        )
        lead_excerpt = _build_lead_excerpt(extracted_md, raw_paper.feed_summary)
        if not extracted_md and lead_excerpt:
            extracted_md = lead_excerpt

        arxiv_scan_blob = "\n".join(
            part for part in (extracted_md, raw_html, raw_paper.feed_body_html, raw_paper.feed_summary) if part
        )
        linked_arxiv_ids = extract_linked_arxiv_ids(arxiv_scan_blob)

        return Paper(
            source="blog",
            item_kind="blog",
            source_id=spec.id,
            source_name=spec.name,
            trust_tier=spec.tier,
            title=title,
            authors=authors,
            abstract=lead_excerpt,
            url=raw_paper.canonical_url,
            pdf_url=None,
            full_text=extracted_md,
            published=published_iso,
            canonical_id=canonical_key(url=raw_paper.canonical_url, title=title),
            linked_arxiv_ids=linked_arxiv_ids,
            lane="blog",
        )

    def _retrieve_raw_papers(self) -> list[RawBlogEntry]:
        now = datetime.now(timezone.utc)
        entries: list[RawBlogEntry] = []
        with WatermarkStore(self.watermark_path, read_only=True) as store:
            for spec in self.sources:
                if not spec.enabled:
                    continue
                try:
                    source_entries, _, _, _ = self._poll_source_entries(
                        spec,
                        store,
                        days=None,
                        ignore_watermark=False,
                        now=now,
                    )
                    entries.extend(source_entries)
                except Exception as exc:
                    logger.warning(f"Failed to poll blog source '{spec.id}' ({spec.feed_url}): {exc}")
                    self.has_failures = True
        if self.config.executor.debug:
            entries = entries[:10]
        return entries

    def retrieve_blog_posts(
        self,
        *,
        days: int | None = None,
        update_watermark: bool = True,
        watermark_path: Path | None = None,
        ignore_watermark: bool = False,
        now: datetime | None = None,
    ) -> list[Paper]:
        """Poll all enabled blog sources, extract Markdown, and optionally commit watermarks."""
        self.has_failures = False
        current_now = _ensure_utc(now or datetime.now(timezone.utc))
        resolved_wm_path = Path(watermark_path).expanduser() if watermark_path is not None else self.watermark_path
        effective_days = days if days is not None else self.lookback_days
        cutoff_utc = current_now - timedelta(days=effective_days)

        papers: list[Paper] = []
        debug_mode = bool(getattr(self.config.executor, "debug", False))

        with WatermarkStore(resolved_wm_path, read_only=not update_watermark) as store:
            for spec in self.sources:
                if not spec.enabled:
                    continue
                if debug_mode and len(papers) >= 10:
                    break

                try:
                    candidates, resp_etag, resp_lm, was_304 = self._poll_source_entries(
                        spec,
                        store,
                        days=days,
                        ignore_watermark=ignore_watermark,
                        now=current_now,
                    )
                except Exception as exc:
                    logger.warning(f"Failed to poll blog source '{spec.id}' ({spec.feed_url}): {exc}")
                    self.has_failures = True
                    continue

                if was_304:
                    continue

                max_published: datetime | None = None
                for idx, entry in enumerate(candidates):
                    if debug_mode and len(papers) >= 10:
                        break
                    if idx > 0 and spec.pace_seconds > 0:
                        time.sleep(spec.pace_seconds)

                    try:
                        paper = self.convert_to_paper(entry, cutoff_utc=cutoff_utc)
                    except Exception as exc:
                        logger.warning(f"Failed converting blog entry {entry.url} ({spec.id}): {exc}")
                        self.has_failures = True
                        continue

                    if paper is None:
                        continue

                    paper_pub = _parse_datetime(paper.published)
                    if paper_pub is not None and (entry.published is None or spec.format == "sitemap"):
                        if paper_pub < cutoff_utc:
                            continue
                        if not ignore_watermark and days is None and store.is_before_high_water(spec.id, paper_pub):
                            continue

                    papers.append(paper)
                    if paper_pub is not None and (max_published is None or paper_pub > max_published):
                        max_published = paper_pub

                    if update_watermark:
                        store.mark_seen(
                            canonical_id=paper.canonical_id or "",
                            source_id=spec.id,
                            canonical_url=paper.url,
                            title=paper.title,
                            published=paper_pub,
                            feed_url=spec.feed_url,
                            seen_at=current_now,
                        )

                if update_watermark:
                    store.record_source_poll(
                        source_id=spec.id,
                        feed_url=spec.feed_url,
                        etag=resp_etag,
                        last_modified=resp_lm,
                        high_water_published=max_published,
                        polled_at=current_now,
                    )

        return papers

    def retrieve_papers(
        self,
        *,
        days: int | None = None,
        update_watermark: bool = True,
        watermark_path: Path | None = None,
        ignore_watermark: bool = False,
        now: datetime | None = None,
    ) -> list[Paper]:
        return self.retrieve_blog_posts(
            days=days,
            update_watermark=update_watermark,
            watermark_path=watermark_path,
            ignore_watermark=ignore_watermark,
            now=now,
        )
