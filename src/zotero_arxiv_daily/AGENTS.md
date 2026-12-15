# OVERVIEW
Core package implementing retrieval, 3-lane Zotero-guided ranking, Prototype C grounded summarization, safe confirm-before-save Zotero write-back, and email notification for academic preprints and vetted technical blogs.

# STRUCTURE
- `executor.py`: Main pipeline orchestrator connecting retrievers, multi-lane/legacy rerankers, Prototype C summary synthesis, snapshot persistence, and email dispatch.
- `protocol.py`: Core data models (`Paper`, `CorpusPaper`, `ZoteroNeighbor`, `RankedDigest`), `E2_clean` corpus embedding text, and LLM prompt logic for TLDRs and affiliations.
- `canonical.py`: Single owner of canonical identity (`extract_arxiv_id`, `normalize_doi`, `canonicalize_url`, `canonical_key`), Zotero note/tag hygiene, `deduplicate_corpus`, and `merge_companion_items`.
- `retriever/`: Source-specific fetchers inheriting from `base.py` — arXiv, bioRxiv, medRxiv, chemRxiv, and `blog_retriever.py` (19 vetted non-arXiv blogs via RSS/Atom/sitemap/HTML index, M3 hybrid HTML-to-Markdown extraction, SQLite watermarking).
- `reranker/`: Scoring implementations (API-based or local) inheriting from `base.py`, supporting both flat `rerank()` and 3-lane `rerank_multi_lane()` (Core + Tail-Rescue + `B1_chunk_top2` Blog lanes + Top-2 Zotero neighbors + companion merging).
- `summary.py`: Prototype C Action-First Tiered Radar summary builder (`build_radar_digest`), English Markdown renderer (`render_radar_markdown`), and deterministic grounding verifier (`verify_radar_grounding`).
- `zotero_writer.py`: Safe, idempotent HTTP-only Zotero write-back (`SafeZoteroWriter`, intake isolation against the seed corpus, Zotero v3 schema allowlists, deterministic `Zotero-Write-Token`, `parse_selection`, and offline pending queue).
- `construct_email.py`: HTML email rendering (`render_email` dispatching both legacy `list[Paper]` and Prototype C `RadarDigest` via `render_radar_email`).
- `utils.py`: Shared helpers for email dispatch, boolean normalization, and glob matching.
- `digest_cli.py`: Local CLI for staging arXiv + blog bundles (`stage`), bibliography stripping (`clean-html`), grounding verification (`verify-summary`), and confirm-before-save Zotero write-back (`save-to-zotero`) for local paper/blog curation.
- `main.py`: Hydra-based entry point that configures logging and initializes the `Executor`.

# WHERE TO LOOK
- **Pipeline Logic**: `executor.py` defines the step-by-step execution flow (fetch enriched Zotero corpus -> retrieve arXiv/blogs -> 3-lane or legacy rerank -> shortlist LLM enrichment -> Prototype C summary & snapshot -> email).
- **Canonical Identity & Companion Merging**: `canonical.py` handles arXiv ID/DOI/URL normalization, Zotero note/tag cleanup, corpus dedup, and blog+arXiv companion pairing.
- **Data Models & LLM Prompts**: `protocol.py` contains `Paper`, `CorpusPaper`, `ZoteroNeighbor`, and `RankedDigest`, plus `tiktoken`-bounded TLDR/affiliation prompts.
- **Adding Sources**: Look at `retriever/base.py` to implement new sources; see `retriever/blog_retriever.py` for non-arXiv M3 extraction and watermarking.
- **Adding Scoring**: Look at `reranker/base.py` for `get_similarity_score` and the 3-lane `rerank_multi_lane()` contract.
- **Summaries & Grounding Verification**: `summary.py` owns Prototype C selection, LLM synthesis with one-shot grounding repair, Markdown rendering, and `verify_radar_grounding`.
- **Safe Zotero Write-Back**: `zotero_writer.py` owns HTTP-only Zotero Local/Web v3 writes, non-poisoning intake checks, deduplication, and selection parsing.
- **Configuration**: `main.py` uses Hydra to load configurations from `../../config` (`config/base.yaml`) and initialize the `Executor`.
- **Email Templates**: `construct_email.py` contains both legacy flat cards and `render_radar_email` inline-CSS Prototype C templates.
- **Utilities**: `utils.py` contains standalone functions like `send_email`, `normalize_bool`, and `glob_match`.

# ANTI-PATTERNS
- **Logging**: Do not use the standard `logging` module. Always use `loguru.logger`. The standard logger is explicitly suppressed in `main.py` for external libraries.
- **Configuration**: Avoid hardcoding parameters. Rely on the Hydra `DictConfig` passed through the `Executor`.
- **LLM Logic Placement**: Do not place prompt construction in the executor or retrievers; keep entity-specific LLM generation within the `Paper` class methods in `protocol.py`.
- **Token Limits**: Do not send unbounded text to the LLM. `protocol.py` explicitly truncates prompts using `tiktoken` before API calls to prevent context window overflow.
- **Error Handling**: Do not let LLM generation failures crash the pipeline. `protocol.py` catches exceptions and falls back to the abstract if TLDR generation fails.
- **Module Coupling**: Do not tightly couple retrievers and rerankers. They should remain independent and only interact through the `Executor` and `protocol.py` data models.
