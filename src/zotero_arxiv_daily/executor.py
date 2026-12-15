from datetime import datetime, timezone
import json
from pathlib import Path
import random
from typing import Any

from loguru import logger
from omegaconf import DictConfig, ListConfig, open_dict
from openai import OpenAI
from pyzotero import zotero
from tqdm import tqdm

from .canonical import (
    canonical_key,
    clean_zotero_note,
    is_generic_arxiv_tag,
    is_substantive_zotero_note,
    merge_companion_items,
)
from .construct_email import render_email
from .protocol import CorpusPaper, Paper, RankedDigest
from .reranker import get_reranker_cls
from .retriever import get_retriever_cls
from .summary import (
    RadarDigest,
    RadarItem,
    build_radar_digest,
    render_radar_markdown,
    select_radar_papers,
)
from .utils import glob_match, normalize_bool, send_email
from .zotero_writer import SafeZoteroWriter

_ZOTERO_CORPUS_ITEM_TYPES = "conferencePaper || journalArticle || preprint || blogPost || webpage"
_ZOTERO_NON_BIBLIOGRAPHIC_TYPES = frozenset({"note", "attachment", "annotation"})
_ZOTERO_TITLE_ONLY_TYPES = frozenset({"blogPost", "webpage"})


def _cfg_int(mapping: Any, key: str, default: int) -> int:
    if mapping is None:
        return default
    raw = mapping.get(key) if hasattr(mapping, "get") else getattr(mapping, key, None)
    if raw is None or raw == "":
        return default
    return int(raw)


def _parse_zotero_datetime(raw_date: str | None) -> datetime:
    cleaned = (raw_date or "1970-01-01T00:00:00Z").strip()
    try:
        return datetime.strptime(cleaned, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        normalized = cleaned.replace("T", " ").rstrip("Z")
        try:
            return datetime.strptime(normalized[:19], "%Y-%m-%d %H:%M:%S")
        except ValueError:
            return datetime(1970, 1, 1)


def _paper_lookup_key(paper: Paper) -> str:
    if paper.canonical_id and paper.canonical_id.strip():
        return paper.canonical_id.strip().lower()
    computed = canonical_key(url=paper.url, doi=paper.doi, title=paper.title)
    return computed or (paper.url or paper.title or "").strip().lower()


def serialize_radar_item(item: RadarItem, paper: Paper | None = None) -> dict[str, Any]:
    """Serialize a RadarItem (paired with its source Paper) for snapshots, grounding, and Zotero write-back."""
    source = (
        paper.source
        if paper is not None and paper.source
        else ("blog" if item.item_kind in ("blog", "companion_pair") else "arxiv")
    )
    return {
        "index": item.index,
        "source": source,
        "item_kind": item.item_kind,
        "source_id": paper.source_id if paper is not None else None,
        "source_name": paper.source_name if paper is not None else item.source_label,
        "source_label": item.source_label,
        "trust_tier": paper.trust_tier if paper is not None else None,
        "lane": item.lane,
        "score": round(float(item.score), 4) if item.score is not None else None,
        "action": item.action,
        "theme": item.theme,
        "title": item.title,
        "authors": list(item.authors),
        "affiliations": list(item.affiliations) if item.affiliations is not None else None,
        "abstract": paper.abstract if paper is not None else "",
        "tldr": paper.tldr if paper is not None else None,
        "full_text": paper.full_text if paper is not None else None,
        "url": item.url,
        "pdf_url": item.pdf_url,
        "doi": paper.doi if paper is not None else None,
        "canonical_id": item.canonical_id,
        "published": item.published,
        "linked_arxiv_ids": list(paper.linked_arxiv_ids) if paper is not None else [],
        "companion_url": item.companion_url,
        "companion_title": paper.companion_title if paper is not None else None,
        "companion_arxiv_id": item.companion_arxiv_id,
        "mechanism": item.mechanism,
        "evidence_and_caveats": item.evidence_and_caveats,
        "zotero_delta": item.zotero_delta,
        "one_line_summary": item.one_line_summary,
        "zotero_neighbors": [
            {
                "key": n.key,
                "title": n.title,
                "date_added": n.date_added,
                "similarity": round(float(n.similarity), 4),
            }
            for n in item.zotero_neighbors
        ],
    }


def _serialize_paper_record(idx: int, p: Paper) -> dict[str, Any]:
    return {
        "rank": idx,
        "score": round(float(p.score), 4) if p.score is not None else None,
        "source": p.source,
        "item_kind": p.item_kind,
        "lane": p.lane,
        "title": p.title,
        "authors": p.authors,
        "affiliations": p.affiliations,
        "tldr": p.tldr,
        "url": p.url,
        "pdf_url": p.pdf_url,
        "companion_url": p.companion_url,
        "theme": p.theme,
        "source_name": p.source_name,
        "trust_tier": p.trust_tier,
        "zotero_neighbors": [
            {
                "key": n.key,
                "title": n.title,
                "date_added": n.date_added,
                "similarity": round(float(n.similarity), 4),
            }
            for n in p.zotero_neighbors
        ],
    }


def _build_zotero_by_key(
    corpus: list[CorpusPaper] | None,
    radar_digest: RadarDigest | None,
) -> dict[str, dict[str, str]]:
    by_key: dict[str, dict[str, str]] = {}
    for c in corpus or []:
        if c.key:
            by_key[c.key] = {
                "key": c.key,
                "title": c.title,
                "url": c.url,
                "doi": c.doi,
                "date_added": c.added_date.strftime("%Y-%m-%d") if c.added_date else "",
            }
    if radar_digest is not None:
        for item in radar_digest.all_items:
            for n in item.zotero_neighbors:
                if n.key and n.key not in by_key:
                    by_key[n.key] = {
                        "key": n.key,
                        "title": n.title,
                        "url": "",
                        "doi": "",
                        "date_added": n.date_added,
                    }
    return by_key


def _count_retrieved_sources(papers: list[Paper]) -> tuple[int, int]:
    arxiv_count = 0
    blog_count = 0
    for p in papers:
        if p.item_kind == "companion_pair":
            arxiv_count += 1
            blog_count += 1
        elif p.item_kind == "blog" or p.source == "blog":
            blog_count += 1
        else:
            arxiv_count += 1
    return arxiv_count, blog_count


def filter_corpus(
    corpus: list[CorpusPaper],
    *,
    include_path_patterns: list[str] | None = None,
    ignore_path_patterns: list[str] | None = None,
) -> list[CorpusPaper]:
    if include_path_patterns:
        logger.info(f"Selecting zotero papers matching include_path: {include_path_patterns}")
        corpus = [
            c
            for c in corpus
            if any(
                glob_match(path, pattern)
                for path in c.paths
                for pattern in include_path_patterns
            )
        ]
    if ignore_path_patterns:
        logger.info(f"Excluding zotero papers matching ignore_path: {ignore_path_patterns}")
        corpus = [
            c
            for c in corpus
            if not any(
                glob_match(path, pattern)
                for path in c.paths
                for pattern in ignore_path_patterns
            )
        ]
    if include_path_patterns or ignore_path_patterns:
        samples = random.sample(corpus, min(5, len(corpus)))
        samples_str = "\n".join([c.title + " - " + "\n".join(c.paths) for c in samples])
        logger.info(f"Selected {len(corpus)} zotero papers:\n{samples_str}\n...")
    return corpus


def normalize_path_patterns(patterns: list[str] | ListConfig | None, config_key: str) -> list[str] | None:
    if patterns is None:
        return None

    if not isinstance(patterns, (list, ListConfig)):
        raise TypeError(
            f"config.zotero.{config_key} must be a list of glob patterns or null, "
            'for example ["2026/survey/**"]. Single strings are not supported.'
        )

    if any(not isinstance(pattern, str) for pattern in patterns):
        raise TypeError(f"config.zotero.{config_key} must contain only glob pattern strings.")

    return list(patterns)


class Executor:
    def __init__(self, config:DictConfig):
        self.config = config
        if hasattr(config, "executor") and hasattr(config.executor, "debug"):
            config.executor.debug = normalize_bool(config.executor.debug, default=False)
        self.include_path_patterns = normalize_path_patterns(config.zotero.include_path, "include_path")
        self.ignore_path_patterns = normalize_path_patterns(config.zotero.ignore_path, "ignore_path")
        self.retrievers = {
            source: get_retriever_cls(source)(config) for source in config.executor.source
        }
        self.reranker = get_reranker_cls(config.executor.reranker)(config)
        openai_client_kwargs: dict[str, Any] = {
            "api_key": config.llm.api.key,
            "base_url": config.llm.api.base_url,
        }
        user_agent = config.llm.api.get("user_agent")
        if user_agent is not None and not isinstance(user_agent, str):
            raise TypeError("config.llm.api.user_agent must be a string or null.")
        if user_agent:
            openai_client_kwargs["default_headers"] = {"User-Agent": user_agent}
        self.openai_client = OpenAI(**openai_client_kwargs)
        import os
        base_url_str = str(config.llm.api.get("base_url") or "")
        gen_kwargs = config.llm.get("generation_kwargs")
        if gen_kwargs is not None:
            current_model = gen_kwargs.get("model")
            if not current_model or (
                current_model == "gpt-4o-mini"
                and "siliconflow" in base_url_str.lower()
                and not os.environ.get("MODEL_NAME")
            ):
                gen_kwargs["model"] = (
                    "Qwen/Qwen3-8B"
                    if "siliconflow" in base_url_str.lower()
                    else "gpt-4o-mini"
                )
            if "siliconflow" in base_url_str.lower():
                if gen_kwargs.get("max_tokens", 0) > 4096:
                    gen_kwargs["max_tokens"] = 4096
                if "qwen3" in str(gen_kwargs.get("model", "")).lower() and "extra_body" not in gen_kwargs:
                    if isinstance(gen_kwargs, DictConfig):
                        with open_dict(gen_kwargs):
                            gen_kwargs["extra_body"] = {"enable_thinking": False}
                    else:
                        gen_kwargs["extra_body"] = {"enable_thinking": False}
        if not config.llm.get("language"):
            config.llm["language"] = "English"
    def fetch_zotero_corpus(self) -> list[CorpusPaper]:
        logger.info("Fetching zotero corpus")
        zot = zotero.Zotero(self.config.zotero.user_id, 'user', self.config.zotero.api_key)
        raw_collections = zot.everything(zot.collections())
        collections = {c['key']: c for c in raw_collections}
        raw_items = zot.everything(zot.items(itemType=_ZOTERO_CORPUS_ITEM_TYPES))

        notes_by_parent: dict[str, list[str]] = {}
        try:
            raw_notes = zot.everything(zot.items(itemType="note"))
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
        except Exception as exc:
            logger.warning(f"Failed to fetch Zotero child notes (continuing without notes): {exc}")

        def get_collection_path(col_key: str) -> str:
            parent_key = collections[col_key]["data"].get("parentCollection")
            if parent_key and parent_key in collections:
                return get_collection_path(parent_key) + "/" + collections[col_key]["data"]["name"]
            return collections[col_key]["data"]["name"]

        corpus_objs: list[CorpusPaper] = []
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

            item_key = str(item.get("key") or data.get("key") or "").strip()
            paths = [
                get_collection_path(col)
                for col in (data.get("collections") or [])
                if col in collections
            ]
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
            corpus_objs.append(
                CorpusPaper(
                    title=title,
                    abstract=abstract,
                    added_date=_parse_zotero_datetime(data.get("dateAdded")),
                    paths=paths,
                    key=item_key,
                    item_type=item_type or "preprint",
                    url=str(data.get("url") or "").strip(),
                    doi=str(data.get("DOI") or "").strip(),
                    tags=tags,
                    notes=notes,
                )
            )

        logger.info(f"Fetched {len(corpus_objs)} zotero items")
        return corpus_objs

    def filter_corpus(self, corpus: list[CorpusPaper]) -> list[CorpusPaper]:
        return filter_corpus(
            corpus,
            include_path_patterns=self.include_path_patterns,
            ignore_path_patterns=self.ignore_path_patterns,
        )

    def save_digest_snapshot(
        self,
        reranked_papers: list[Paper],
        *,
        radar_digest: RadarDigest | None = None,
        ranked_digest: RankedDigest | None = None,
        corpus: list[CorpusPaper] | None = None,
    ) -> None:
        raw_path = (
            self.config.executor.get("digest_output_path")
            if hasattr(self.config, "executor") and hasattr(self.config.executor, "get")
            else None
        )
        out_path = Path(raw_path or "outputs/latest_digest.json")
        brief_format = str(
            (
                self.config.executor.get("brief_format")
                if hasattr(self.config, "executor") and hasattr(self.config.executor, "get")
                else None
            )
            or ("radar" if radar_digest is not None else "legacy")
        ).strip().lower()

        payload: dict[str, Any] = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "brief_format": brief_format,
            "total_retrieved": len(getattr(self, "papers", [])),
            "sent_count": len(reranked_papers),
            "papers": [
                _serialize_paper_record(idx, p)
                for idx, p in enumerate(reranked_papers, start=1)
            ],
        }

        if radar_digest is not None:
            paper_by_key: dict[str, Paper] = {}
            source_pool: list[Paper] = []
            if ranked_digest is not None:
                source_pool.extend(ranked_digest.core_papers)
                source_pool.extend(ranked_digest.tail_rescues)
                source_pool.extend(ranked_digest.blog_posts)
                source_pool.extend(ranked_digest.all_ranked)
            source_pool.extend(reranked_papers)
            for p in source_pool:
                k = _paper_lookup_key(p)
                if k and k not in paper_by_key:
                    paper_by_key[k] = p

            payload["date"] = radar_digest.date
            payload["is_quiet_day"] = radar_digest.is_quiet_day
            payload["total_arxiv_screened"] = radar_digest.total_arxiv_screened
            payload["total_blogs_screened"] = radar_digest.total_blogs_screened
            payload["companion_pairs"] = [list(pair) for pair in radar_digest.companion_pairs]
            payload["zotero_by_key"] = _build_zotero_by_key(corpus, radar_digest)
            payload["radar_markdown"] = render_radar_markdown(radar_digest)
            payload["radar_items"] = [
                serialize_radar_item(
                    item,
                    paper_by_key.get(item.canonical_id.lower())
                    or paper_by_key.get(canonical_key(url=item.url, title=item.title)),
                )
                for item in radar_digest.all_items
            ]

        if ranked_digest is not None:
            payload["tail_rescues"] = [
                _serialize_paper_record(idx, p)
                for idx, p in enumerate(ranked_digest.tail_rescues, start=1)
            ]
            payload["blog_posts"] = [
                _serialize_paper_record(idx, p)
                for idx, p in enumerate(ranked_digest.blog_posts, start=1)
            ]
            payload["arxiv_score_percentiles"] = dict(ranked_digest.arxiv_score_percentiles)

        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            logger.info(f"Saved digest snapshot ({len(reranked_papers)} papers) to {out_path}")
        except Exception as e:
            logger.warning(f"Failed to write digest snapshot to {out_path}: {e}")

    def _enrich_shortlist_llm(self, papers: list[Paper]) -> bool:
        has_failures = False
        if not papers:
            return False
        logger.info(f"Generating TLDR and affiliations for {len(papers)} item(s)...")
        for p in tqdm(papers):
            try:
                p.generate_tldr(self.openai_client, self.config.llm)
                if getattr(p, "has_failures", False):
                    has_failures = True
            except Exception as e:
                logger.error(f"Failed to generate TLDR for {p.title}: {e}")
                has_failures = True
            try:
                p.generate_affiliations(self.openai_client, self.config.llm)
                if getattr(p, "has_failures", False):
                    has_failures = True
            except Exception as e:
                logger.error(f"Failed to generate affiliations for {p.title}: {e}")
                has_failures = True
        return has_failures

    def _maybe_auto_write_zotero(self, papers: list[Paper]) -> bool:
        zot_cfg = getattr(self.config, "zotero", None)
        wb_cfg = zot_cfg.get("write_back") if (zot_cfg is not None and hasattr(zot_cfg, "get")) else None
        if wb_cfg is None or not papers:
            return False
        enabled = normalize_bool(
            wb_cfg.get("enabled") if hasattr(wb_cfg, "get") else getattr(wb_cfg, "enabled", False),
            default=False,
        )
        mode = str(
            (wb_cfg.get("mode") if hasattr(wb_cfg, "get") else getattr(wb_cfg, "mode", "confirm")) or "confirm"
        ).strip().lower()
        if not (enabled and mode == "auto"):
            return False
        attach_note = normalize_bool(
            wb_cfg.get("attach_summary_note")
            if hasattr(wb_cfg, "get")
            else getattr(wb_cfg, "attach_summary_note", True),
            default=True,
        )
        try:
            writer = SafeZoteroWriter.from_config(self.config)
            result = writer.write_items(papers, attach_summary_note=attach_note)
            if result.errors:
                logger.warning(f"Zotero auto write-back reported errors: {result.errors}")
                return True
            logger.info(
                f"Zotero auto write-back completed via {result.transport}: "
                f"{len(result.created_keys)} created, {len(result.skipped_duplicates)} skipped"
            )
            return False
        except Exception as exc:
            logger.error(f"Zotero auto write-back failed: {exc}")
            return True

    def run(self):
        has_failures = False
        self.papers = []
        corpus = self.fetch_zotero_corpus()
        corpus = self.filter_corpus(corpus)
        if len(corpus) == 0:
            logger.error(f"No zotero papers found. Please check your zotero settings:\n{self.config.zotero}")
            return True
        all_papers: list[Paper] = []
        for source, retriever in self.retrievers.items():
            logger.info(f"Retrieving {source} papers...")
            try:
                papers = retriever.retrieve_papers()
                if getattr(retriever, "has_failures", False):
                    has_failures = True
                if len(papers) == 0:
                    logger.info(f"No {source} papers found")
                    continue
                logger.info(f"Retrieved {len(papers)} {source} papers")
                all_papers.extend(papers)
            except Exception as e:
                logger.error(f"Retriever {source} failed completely: {e}")
                has_failures = True
        logger.info(f"Total {len(all_papers)} papers retrieved from all sources")
        self.papers = all_papers

        if len(all_papers) == 0 and not self.config.executor.send_empty:
            logger.info("No new papers found. No email will be sent.")
            return has_failures

        brief_format = str(
            (self.config.executor.get("brief_format") if hasattr(self.config.executor, "get") else None)
            or "radar"
        ).strip().lower()

        if brief_format == "legacy":
            reranked_papers: list[Paper] = []
            if len(all_papers) > 0:
                logger.info("Reranking papers (legacy mode)...")
                try:
                    reranked_papers = self.reranker.rerank(all_papers, corpus)
                    if getattr(self.reranker, "has_failures", False):
                        has_failures = True
                except Exception as e:
                    logger.error(f"Reranker failed completely: {e}")
                    has_failures = True
                    reranked_papers = []

                reranked_papers = reranked_papers[: self.config.executor.max_paper_num]
                if self._enrich_shortlist_llm(reranked_papers):
                    has_failures = True

            self.save_digest_snapshot(reranked_papers, corpus=corpus)

            try:
                logger.info("Sending email...")
                email_content = render_email(reranked_papers)
                send_email(self.config, email_content)
                logger.info("Email sent successfully")
            except Exception as e:
                logger.error(f"Failed to send email: {e}")
                has_failures = True

            if self._maybe_auto_write_zotero(reranked_papers):
                has_failures = True

            return has_failures

        max_deep_cards = _cfg_int(self.config.executor, "radar_max_deep_cards", 4)
        max_quick_radar = _cfg_int(self.config.executor, "radar_max_quick_radar", 4)
        quiet_day_max_items = _cfg_int(self.config.executor, "quiet_day_max_items", 2)
        total_arxiv_screened, total_blogs_screened = _count_retrieved_sources(all_papers)

        ranked_digest: RankedDigest | None = None
        reranked_papers = []
        shortlist_papers: list[Paper] = []
        radar_digest: RadarDigest | None = None

        if len(all_papers) > 0:
            logger.info("Reranking papers (multi-lane radar mode)...")
            try:
                if hasattr(self.reranker, "rerank_multi_lane"):
                    ranked_digest = self.reranker.rerank_multi_lane(
                        all_papers,
                        corpus,
                        top_k_core=self.config.executor.max_paper_num,
                    )
                else:
                    flat_ranked = merge_companion_items(self.reranker.rerank(all_papers, corpus))
                    core_fb = [
                        p for p in flat_ranked if p.item_kind != "blog" and p.source != "blog"
                    ][: self.config.executor.max_paper_num]
                    blog_fb = [
                        p for p in flat_ranked if p.item_kind == "blog" or p.source == "blog"
                    ]
                    ranked_digest = RankedDigest(
                        core_papers=core_fb,
                        tail_rescues=[],
                        blog_posts=blog_fb,
                        all_ranked=flat_ranked,
                        arxiv_score_percentiles={},
                    )
                if getattr(self.reranker, "has_failures", False):
                    has_failures = True
            except Exception as e:
                logger.error(f"Reranker failed completely: {e}")
                has_failures = True
                ranked_digest = None

            if ranked_digest is not None:
                reranked_papers = ranked_digest.all_ranked[: self.config.executor.max_paper_num]
                deep_shortlist, quick_shortlist = select_radar_papers(
                    ranked_digest,
                    max_deep_cards=max_deep_cards,
                    max_quick_radar=max_quick_radar,
                )
                shortlist_papers = [*deep_shortlist, *quick_shortlist]
                if self._enrich_shortlist_llm(shortlist_papers):
                    has_failures = True

                shortlist_by_key = {_paper_lookup_key(p): p for p in shortlist_papers}
                for p in reranked_papers:
                    matched = shortlist_by_key.get(_paper_lookup_key(p))
                    if matched is not None and matched is not p:
                        p.tldr = matched.tldr
                        p.affiliations = matched.affiliations

                radar_digest = build_radar_digest(
                    ranked_digest,
                    openai_client=self.openai_client,
                    llm_params=self.config.llm,
                    total_arxiv_screened=total_arxiv_screened,
                    total_blogs_screened=total_blogs_screened,
                    max_deep_cards=max_deep_cards,
                    max_quick_radar=max_quick_radar,
                    quiet_day_max_items=quiet_day_max_items,
                )
                if radar_digest.has_failures:
                    has_failures = True

        if radar_digest is None:
            radar_digest = RadarDigest(
                date=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                total_arxiv_screened=total_arxiv_screened,
                total_blogs_screened=total_blogs_screened,
                is_quiet_day=False,
                synthesis_bullets=[],
                deep_cards=[],
                quick_radar=[],
                all_items=[],
                companion_pairs=[],
            )

        self.save_digest_snapshot(
            reranked_papers,
            radar_digest=radar_digest,
            ranked_digest=ranked_digest,
            corpus=corpus,
        )

        try:
            logger.info("Sending email...")
            email_content = render_email(radar_digest)
            send_email(self.config, email_content)
            logger.info("Email sent successfully")
        except Exception as e:
            logger.error(f"Failed to send email: {e}")
            has_failures = True

        if self._maybe_auto_write_zotero(shortlist_papers):
            has_failures = True

        return has_failures
