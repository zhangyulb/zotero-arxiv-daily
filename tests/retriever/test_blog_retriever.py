from __future__ import annotations

from datetime import datetime, timezone
import sqlite3
from types import SimpleNamespace

import pytest
import requests
from omegaconf import open_dict

from zotero_arxiv_daily.canonical import canonical_key, canonicalize_url, normalize_title
from zotero_arxiv_daily.retriever import get_retriever_cls
import zotero_arxiv_daily.retriever.blog_retriever as blog_mod
from zotero_arxiv_daily.retriever.blog_retriever import (
    BlogRetriever,
    BlogSourceSpec,
    WatermarkStore,
    extract_blog_markdown,
)

FIXED_NOW = datetime(2026, 12, 15, 12, 0, 0, tzinfo=timezone.utc)


def _make_response(
    *,
    status_code: int = 200,
    text: str = "",
    headers: dict[str, str] | None = None,
    url: str = "https://example.com/",
) -> SimpleNamespace:
    encoded = text.encode("utf-8")

    def _raise_for_status() -> None:
        if status_code >= 400:
            err = requests.HTTPError(f"{status_code} Error for {url}")
            err.response = SimpleNamespace(status_code=status_code)
            raise err

    return SimpleNamespace(
        status_code=status_code,
        text=text,
        content=encoded,
        headers=headers or {},
        url=url,
        raise_for_status=_raise_for_status,
    )


def _configure_blog_retriever(
    config,
    tmp_path,
    sources: list[dict],
    *,
    lookback_days: int = 7,
) -> BlogRetriever:
    wm_path = tmp_path / "watermarks.sqlite"
    with open_dict(config.source):
        config.source.blog = {
            "watermark_path": str(wm_path),
            "lookback_days": lookback_days,
            "timeout_seconds": 5,
            "sources": sources,
        }
    return BlogRetriever(config)


def _patch_session_get(monkeypatch, retriever: BlogRetriever, handler):
    calls: list[tuple[str, dict[str, str]]] = []

    def _get(url: str, *, headers=None, timeout=None):
        calls.append((url, dict(headers or {})))
        return handler(url, dict(headers or {}))

    monkeypatch.setattr(retriever.session, "get", _get)
    return calls


def test_blog_retriever_is_registered():
    assert get_retriever_cls("blog") is BlogRetriever


def test_blog_source_spec_parses_all_base_yaml_sources(config):
    retriever = BlogRetriever(config)
    assert len(retriever.sources) == 19
    by_id = {s.id: s for s in retriever.sources}
    assert by_id["thinking_machines"].format == "sitemap"
    assert by_id["thinking_machines"].date_index_url == "https://thinkingmachines.ai/blog/"
    assert by_id["thinking_machines"].tier == 1
    assert by_id["jianlin_su"].pace_seconds == pytest.approx(3.5)
    assert by_id["lmsys_blog"].exclude_patterns == ["/blog$", "/blog/$"]
    assert by_id["anthropic_research"].tier == 2
    assert by_id["pytorch_blog"].tier == 3


def test_blog_source_spec_rejects_invalid_format_or_tier():
    with pytest.raises(ValueError):
        BlogSourceSpec.from_config(
            {
                "id": "bad",
                "name": "Bad",
                "home_url": "https://example.com/",
                "feed_url": "https://example.com/feed",
                "format": "graphql",
                "tier": 1,
            }
        )
    with pytest.raises(ValueError):
        BlogSourceSpec.from_config(
            {
                "id": "bad_tier",
                "name": "Bad Tier",
                "home_url": "https://example.com/",
                "feed_url": "https://example.com/feed",
                "format": "rss",
                "tier": 9,
            }
        )


def test_extract_blog_markdown_rescues_katex_and_mathjax():
    html = """
    <html><body><article>
      <h1>Attention Scaling and Variance Analysis</h1>
      <p>We normalize dot-product attention using inline KaTeX
        <span class="katex">
          <span class="katex-mathml"><math><semantics><mrow><mi>d</mi></mrow>
            <annotation encoding="application/x-tex">\\frac{1}{\\sqrt{d_k}}</annotation>
          </semantics></math></span>
          <span class="katex-html">1/sqrt(dk) DUPLICATE_JUNK</span>
        </span>
        to keep logits well-conditioned across deep transformer layers.
      </p>
      <div class="katex-display">
        <span class="katex">
          <span class="katex-mathml"><math display="block"><semantics><mrow><mi>A</mi></mrow>
            <annotation encoding="application/x-tex">\\mathrm{Attn}(Q,K,V) = \\mathrm{softmax}\\left(\\frac{QK^\\top}{\\sqrt{d_k}}\\right)V</annotation>
          </semantics></math></span>
          <span class="katex-html">RENDERED_DISPLAY_JUNK</span>
        </span>
      </div>
      <p>Policy gradient via MathJax v2:
        <span class="MathJax_Preview">PREVIEW_GARBAGE</span>
        <script type="math/tex; mode=display">\\nabla_\\theta J(\\theta) = \\mathbb{E}[R_t \\nabla_\\theta \\log \\pi_\\theta(a_t | s_t)]</script>
      </p>
      <p>And MathJax v3 assistive MathML:
        <mjx-container class="MathJax" jax="CHTML">
          <mjx-math>RENDERED_V3_JUNK</mjx-math>
          <mjx-assistive-mml><math><semantics><mrow><mi>x</mi></mrow>
            <annotation encoding="application/x-tex">\\alpha_i + \\beta_{i,j}</annotation>
          </semantics></math></mjx-assistive-mml>
        </mjx-container>
        completes the derivation for multi-head routing and stabilization.
      </p>
    </article></body></html>
    """
    md = extract_blog_markdown(html)
    assert r"$\frac{1}{\sqrt{d_k}}$" in md
    assert r"$$\mathrm{Attn}(Q,K,V) = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$" in md
    assert r"$$\nabla_\theta J(\theta) = \mathbb{E}[R_t \nabla_\theta \log \pi_\theta(a_t | s_t)]$$" in md
    assert r"$\alpha_i + \beta_{i,j}$" in md
    assert "DUPLICATE_JUNK" not in md
    assert "PREVIEW_GARBAGE" not in md
    assert "RENDERED_V3_JUNK" not in md


def test_extract_blog_markdown_protects_raw_latex_without_mangling():
    html = """
    <html><body><article>
      <h1>GRPO Objective Without Critic Networks</h1>
      <p>BAIR and Lil'Log blogs ship client-side LaTeX directly in HTML text nodes.
      Here is the raw display block:
      $$\\mathcal{L}_{\\text{GRPO}}(\\theta) = \\mathbb{E}\\left[\\frac{\\pi_\\theta(a_i | s)}{\\pi_{\\text{old}}(a_i | s)} A_i - \\beta D_{\\text{KL}}(\\pi_\\theta \\| \\pi_{\\text{ref}})\\right]$$
      Inline paren math \\(\\hat{A}_{i,t} = \\frac{r_i - \\mu_r}{\\sigma_r + \\epsilon}\\)
      and bracket display \\[\\sum_{k=1}^{G} w_k x_k^*\\]
      plus single-dollar inline math $\\theta_{t+1} = \\theta_t - \\eta \\nabla_\\theta \\mathcal{L}$.
      Meanwhile currency like $5 to $10 per million tokens and inline code <code>$HOME/bin</code> remain untouched.</p>
    </article></body></html>
    """
    md = extract_blog_markdown(html)
    assert r"$$\mathcal{L}_{\text{GRPO}}(\theta) = \mathbb{E}\left[\frac{\pi_\theta(a_i | s)}{\pi_{\text{old}}(a_i | s)} A_i - \beta D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})\right]$$" in md
    assert r"\(\hat{A}_{i,t} = \frac{r_i - \mu_r}{\sigma_r + \epsilon}\)" in md
    assert r"\[\sum_{k=1}^{G} w_k x_k^*\]" in md
    assert r"$\theta_{t+1} = \theta_t - \eta \nabla_\theta \mathcal{L}$" in md
    assert r"\_" not in md
    assert r"\\" not in md.replace(r"\|", "")
    assert "$5 to $10" in md
    assert "$HOME/bin" in md


def test_extract_blog_markdown_rescues_gfm_tables_and_skips_nav_tables():
    html = """
    <html><body>
      <nav><table><tr><td>NavCol1</td><td>NavCol2</td></tr></table></nav>
      <article>
        <h1>Quantization Throughput Benchmarks</h1>
        <p>We measure decode throughput and GPU memory footprint across quantization formats on H100 nodes under sustained batch serving traffic.</p>
        <figure>
          <table>
            <tr><td>Format</td><td>Throughput (tok/s)</td><td>VRAM (GB)</td></tr>
            <tr><td><p>FP16</p></td><td><p>120.5</p></td><td><p>16.0</p></td></tr>
            <tr><td>INT4 (\\(w_4 a_{16}\\))</td><td>310.2</td><td>4.8</td></tr>
          </table>
          <figcaption>Table 1: Decode speedups at batch size 32.</figcaption>
        </figure>
        <p>Fused dequantization inside the GEMM epilogue removes shared-memory round-trips and yields near-linear bandwidth gains.</p>
      </article>
    </body></html>
    """
    md = extract_blog_markdown(html)
    assert "| Format | Throughput (tok/s) | VRAM (GB) |" in md
    assert "| --- | --- | --- |" in md
    assert "| FP16 | 120.5 | 16.0 |" in md
    assert r"| INT4 (\(w_4 a_{16}\)) | 310.2 | 4.8 |" in md
    assert "NavCol1" not in md


def test_extract_blog_markdown_rescues_fenced_code_blocks_including_nested_spans():
    html = """
    <html><body><article>
      <h1>PagedAttention Kernel Walkthrough</h1>
      <p>Below we show both a standard pre/code block and a Shiki/Starlight-style nested span wrapper with a Copy button, plus a custom div code container.</p>
      <pre class="language-python"><code>def paged_attn(q, k_cache):
    scale = q.shape[-1] ** -0.5
    return (q @ k_cache.T) * scale
</code></pre>
      <div class="codeBlock" data-language="python">
        <button class="copy-btn">COPY_BTN_JUNK</button>
        <pre><code><span class="line"><span>import</span> <span>torch</span></span><span class="line"><span>def</span> <span>run</span>():</span><span class="line">    <span>return</span> torch.zeros(4)</span></code></pre>
      </div>
      <div data-language="bash">
        <div class="code-line">uv run pytest tests/</div>
        <div class="code-line">echo "ok"</div>
      </div>
      <table class="rouge-table"><tbody><tr>
        <td class="rouge-gutter"><pre>1\n2</pre></td>
        <td class="rouge-code"><pre class="language-cpp">int x = 1;\nreturn x;</pre></td>
      </tr></tbody></table>
      <p>All four code blocks preserve indentation, line breaks, and language fences without leaking UI copy buttons or line numbers.</p>
    </article></body></html>
    """
    md = extract_blog_markdown(html)
    assert "```python\ndef paged_attn(q, k_cache):\n    scale = q.shape[-1] ** -0.5\n    return (q @ k_cache.T) * scale\n```" in md
    assert "```python\nimport torch\ndef run():\n    return torch.zeros(4)\n```" in md
    assert '```bash\nuv run pytest tests/\necho "ok"\n```' in md
    assert "```cpp\nint x = 1;\nreturn x;\n```" in md
    assert "COPY_BTN_JUNK" not in md
    assert "| 1" not in md


def test_extract_blog_markdown_falls_back_to_feed_body_when_html_empty_or_tiny():
    feed_html = "<p>We analyze <strong>Muon</strong> optimizer dynamics with \\(\\eta_t = 0.02\\) across 7B runs.</p>"
    md_empty = extract_blog_markdown("", feed_body=feed_html)
    assert "Muon" in md_empty
    assert r"\(\eta_t = 0.02\)" in md_empty

    md_tiny = extract_blog_markdown("<html><body><div>Loading...</div></body></html>", feed_body=feed_html)
    assert "Muon" in md_tiny
    assert r"\(\eta_t = 0.02\)" in md_tiny


def test_watermark_store_schema_and_read_only_safety(tmp_path):
    missing_db = tmp_path / "never_created.sqlite"
    with WatermarkStore(missing_db, read_only=True) as ro_store:
        assert ro_store.get_source("s1") is None
        assert ro_store.is_seen("url:https://example.com/a", source_id="s1", title="A") is False
        ro_store.record_source_poll("s1", "https://example.com/feed.xml", etag='"e1"')
        ro_store.mark_seen(
            source_id="s1",
            canonical_url="https://example.com/a",
            title="A",
            feed_url="https://example.com/feed.xml",
        )
    assert not missing_db.exists()

    db_path = tmp_path / "wm.sqlite"
    with WatermarkStore(db_path) as store:
        store.record_source_poll(
            "lilian_weng",
            "https://lilianweng.github.io/index.xml",
            etag='"abc"',
            last_modified="Mon, 14 Dec 2026 00:00:00 GMT",
            high_water_published="2026-12-14T10:00:00+00:00",
        )
    conn = sqlite3.connect(str(db_path))
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert {"sources", "seen_items"} <= tables
        indexes = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()}
        assert "idx_seen_items_source_title" in indexes
    finally:
        conn.close()

    with WatermarkStore(db_path, read_only=True) as ro_existing:
        src = ro_existing.get_source("lilian_weng")
        assert src is not None
        assert src.feed_url == "https://lilianweng.github.io/index.xml"
        assert src.etag == '"abc"'
        ro_existing.mark_seen(
            source_id="lilian_weng",
            canonical_url="https://lilianweng.github.io/posts/should-not-write",
            title="Should Not Write",
        )
    with WatermarkStore(db_path) as verify_store:
        assert not verify_store.is_seen(
            url="https://lilianweng.github.io/posts/should-not-write",
            source_id="lilian_weng",
            title="Should Not Write",
        )


def test_watermark_store_three_cycle_idempotency_and_audit_fixes(tmp_path):
    db_path = tmp_path / "cycles.sqlite"
    feed_url = "https://lilianweng.github.io/index.xml"
    source_id = "lilian_weng"

    cycle1_items = [
        ("https://lilianweng.github.io/posts/2026-12-10-agents/", "LLM Agents Revisited", "2026-12-10T08:00:00+00:00"),
        ("https://lilianweng.github.io/posts/2026-12-12-verifiers/", "Verifier Guided RL", "2026-12-12T09:30:00+00:00"),
    ]

    emitted_c1: list[str] = []
    with WatermarkStore(db_path) as store:
        for url, title, pub in cycle1_items:
            canon = canonicalize_url(url)
            cid = canonical_key(url=canon, title=title)
            if not store.is_seen(cid, source_id=source_id, title=title):
                emitted_c1.append(title)
                store.mark_seen(
                    canonical_id=cid,
                    source_id=source_id,
                    canonical_url=canon,
                    title=title,
                    published=pub,
                    feed_url=feed_url,
                )
        store.record_source_poll(
            source_id,
            feed_url,
            etag='"etag-c1"',
            high_water_published="2026-12-12T09:30:00+00:00",
        )
    assert emitted_c1 == ["LLM Agents Revisited", "Verifier Guided RL"]

    with WatermarkStore(db_path) as store:
        store.record_source_poll(
            source_id,
            feed_url,
            high_water_published="2026-12-01T00:00:00+00:00",
        )
        wm = store.get_source(source_id)
        assert wm is not None
        assert wm.feed_url == feed_url
        assert wm.etag == '"etag-c1"'
        assert wm.high_water_published == "2026-12-12T09:30:00+00:00"
        assert store.is_before_high_water(source_id, "2026-12-11T00:00:00+00:00") is True
        assert store.is_before_high_water(source_id, "2026-12-12T09:30:00+00:00") is False
        assert store.is_before_high_water(source_id, "2026-12-13T00:00:00+00:00") is False

    emitted_c2: list[str] = []
    with WatermarkStore(db_path) as store:
        for url, title, pub in cycle1_items:
            canon = canonicalize_url(url)
            cid = canonical_key(url=canon, title=title)
            if not store.is_seen(cid, source_id=source_id, title=title):
                emitted_c2.append(title)
    assert emitted_c2 == []

    cycle3_items = [
        (
            "http://www.lilianweng.github.io/posts/2026-12-10-agents/?utm_source=hn&ref=front#section-2",
            "LLM Agents Revisited (Updated Headline)",
            "2026-12-10T08:00:00+00:00",
        ),
        (
            "https://lilianweng.github.io/posts/verifier-guided-rl-v2/",
            "Verifier-Guided RL!",
            "2026-12-12T09:30:00+00:00",
        ),
        (
            "https://lilianweng.github.io/posts/2026-12-14-memory/",
            "Persistent Agent Memory",
            "2026-12-14T15:00:00+00:00",
        ),
    ]
    assert normalize_title("Verifier-Guided RL!") == normalize_title("Verifier Guided RL")

    emitted_c3: list[str] = []
    with WatermarkStore(db_path) as store:
        for url, title, pub in cycle3_items:
            canon = canonicalize_url(url)
            cid = canonical_key(url=canon, title=title)
            if not store.is_seen(cid, source_id=source_id, title=title):
                emitted_c3.append(title)
                store.mark_seen(
                    canonical_id=cid,
                    source_id=source_id,
                    canonical_url=canon,
                    title=title,
                    published=pub,
                    feed_url=feed_url,
                )
        wm = store.get_source(source_id)
        assert wm is not None
        assert wm.feed_url == feed_url
        assert wm.high_water_published == "2026-12-14T15:00:00+00:00"
    assert emitted_c3 == ["Persistent Agent Memory"]


def test_blog_retriever_rss_conditional_get_304_and_linked_arxiv_ids(config, tmp_path, monkeypatch):
    feed_url = "https://lilianweng.github.io/index.xml"
    post_url = "https://lilianweng.github.io/posts/2026-12-13-rl-verifiers/"
    rss_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <title>Lil'Log</title>
      <item>
        <title>RL Verifiers in Practice</title>
        <link>{post_url}?utm_source=rss#top</link>
        <pubDate>Sun, 13 Dec 2026 10:00:00 GMT</pubDate>
        <author>Lilian Weng</author>
        <description>Deep dive into verifier-guided RL post-training for reasoning models.</description>
      </item>
      <item>
        <title>Ancient Post Outside Window</title>
        <link>https://lilianweng.github.io/posts/2025-01-01-old/</link>
        <pubDate>Wed, 01 Jan 2025 10:00:00 GMT</pubDate>
        <description>Too old for 7-day lookback.</description>
      </item>
    </channel></rss>
    """
    article_html = """
    <html><body><article>
      <h1>RL Verifiers in Practice</h1>
      <p>We compare reward models from <a href="https://arxiv.org/abs/2501.12345v2">GRPO</a>
      and <a href="https://arxiv.org/pdf/2502.54321.pdf">Process Verifiers</a>,
      plus arXiv:2412.99999v1 for step-level calibration across long reasoning trajectories.</p>
      <p>Loss: $$\\mathcal{L}_\\theta = -\\mathbb{E}[\\log \\pi_\\theta(y|x)]$$</p>
    </article></body></html>
    """

    retriever = _configure_blog_retriever(
        config,
        tmp_path,
        [
            {
                "id": "lilian_weng",
                "name": "Lilian Weng - Lil'Log",
                "home_url": "https://lilianweng.github.io/",
                "feed_url": feed_url,
                "format": "rss",
                "tier": 1,
            }
        ],
    )

    def _handler(url: str, headers: dict[str, str]):
        if url == feed_url:
            if headers.get("If-None-Match") == '"weng-v1"':
                return _make_response(status_code=304, headers={"ETag": '"weng-v1"'}, url=url)
            return _make_response(
                status_code=200,
                text=rss_xml,
                headers={
                    "ETag": '"weng-v1"',
                    "Last-Modified": "Sun, 13 Dec 2026 10:05:00 GMT",
                },
                url=url,
            )
        if url.startswith(post_url):
            return _make_response(status_code=200, text=article_html, url=url)
        raise AssertionError(f"Unexpected URL: {url}")

    calls = _patch_session_get(monkeypatch, retriever, _handler)

    papers_c1 = retriever.retrieve_papers(now=FIXED_NOW)
    assert retriever.has_failures is False
    assert len(papers_c1) == 1
    p = papers_c1[0]
    assert p.source == "blog"
    assert p.item_kind == "blog"
    assert p.lane == "blog"
    assert p.source_id == "lilian_weng"
    assert p.source_name == "Lilian Weng - Lil'Log"
    assert p.trust_tier == 1
    assert p.title == "RL Verifiers in Practice"
    assert p.authors == ["Lilian Weng"]
    assert p.url == "https://lilianweng.github.io/posts/2026-12-13-rl-verifiers"
    assert p.pdf_url is None
    assert p.canonical_id == "url:https://lilianweng.github.io/posts/2026-12-13-rl-verifiers"
    assert p.published == "2026-12-13T10:00:00+00:00"
    assert p.linked_arxiv_ids == ["2501.12345", "2502.54321", "2412.99999"]
    assert p.full_text is not None and r"$$\mathcal{L}_\theta = -\mathbb{E}[\log \pi_\theta(y|x)]$$" in p.full_text
    assert p.abstract != ""

    calls.clear()
    papers_c2 = retriever.retrieve_papers(now=FIXED_NOW)
    assert papers_c2 == []
    assert retriever.has_failures is False
    assert len(calls) == 1
    assert calls[0][0] == feed_url
    assert calls[0][1]["If-None-Match"] == '"weng-v1"'
    assert calls[0][1]["If-Modified-Since"] == "Sun, 13 Dec 2026 10:05:00 GMT"

    with WatermarkStore(retriever.watermark_path, read_only=True) as store:
        wm = store.get_source("lilian_weng")
        assert wm is not None
        assert wm.feed_url == feed_url
        assert wm.high_water_published == "2026-12-13T10:00:00+00:00"


def test_blog_retriever_sitemap_filtering_and_dynamic_date_index(config, tmp_path, monkeypatch):
    sitemap_url = "https://thinkingmachines.ai/sitemap.xml"
    date_index_url = "https://thinkingmachines.ai/blog/"

    # Deploy timestamp makes every sitemap <lastmod> look like today (Thinking Machines pattern).
    sitemap_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <url><loc>https://thinkingmachines.ai/about/</loc><lastmod>2026-12-15T00:00:00Z</lastmod></url>
      <url><loc>https://thinkingmachines.ai/blog/</loc><lastmod>2026-12-15T00:00:00Z</lastmod></url>
      <url><loc>https://thinkingmachines.ai/blog/old-post/</loc><lastmod>2026-12-15T00:00:00Z</lastmod></url>
      <url><loc>https://thinkingmachines.ai/blog/batch-invariance/</loc><lastmod>2026-12-15T00:00:00Z</lastmod></url>
    </urlset>
    """
    blog_index_html = """
    <html><body><main>
      <div class="post-list">
        <article>
          <a href="/blog/old-post/"><h2>Legacy Launch Notes</h2></a>
          <time datetime="2025-10-01">Oct 1, 2025</time>
        </article>
        <article>
          <a href="/blog/batch-invariance/"><h2>Defeating Nondeterminism in LLM Inference</h2></a>
          <span class="post-date">Dec 12, 2026</span>
        </article>
      </div>
    </main></body></html>
    """
    new_post_html = """
    <html><head><meta name="author" content="Horace He"></head>
    <body><article>
      <h1>Defeating Nondeterminism in LLM Inference</h1>
      <p>Batch-invariant matrix multiplication kernels guarantee bit-identical outputs regardless of concurrent request batching in GPU inference servers.</p>
    </article></body></html>
    """

    retriever = _configure_blog_retriever(
        config,
        tmp_path,
        [
            {
                "id": "thinking_machines",
                "name": "Thinking Machines Lab",
                "home_url": "https://thinkingmachines.ai/blog/",
                "feed_url": sitemap_url,
                "format": "sitemap",
                "tier": 1,
                "url_pattern": "/blog/",
                "exclude_patterns": ["/blog$", "/blog/$"],
                "date_index_url": date_index_url,
            }
        ],
    )

    def _handler(url: str, _headers: dict[str, str]):
        if url == sitemap_url:
            return _make_response(text=sitemap_xml, url=url)
        if url == date_index_url:
            return _make_response(text=blog_index_html, url=url)
        if url == "https://thinkingmachines.ai/blog/batch-invariance/":
            return _make_response(text=new_post_html, url=url)
        raise AssertionError(f"Should not have fetched filtered/stale URL: {url}")

    _patch_session_get(monkeypatch, retriever, _handler)
    papers = retriever.retrieve_papers(now=FIXED_NOW)

    assert retriever.has_failures is False
    assert len(papers) == 1
    p = papers[0]
    assert p.source_id == "thinking_machines"
    assert p.title == "Defeating Nondeterminism in LLM Inference"
    assert p.authors == ["Horace He"]
    assert p.published == "2026-12-12T00:00:00+00:00"
    assert p.url == "https://thinkingmachines.ai/blog/batch-invariance"
    assert "Batch-invariant matrix multiplication" in (p.full_text or "")


def test_blog_retriever_spaces_ac_cn_403_fallback_and_pacing(config, tmp_path, monkeypatch):
    feed_url = "https://spaces.ac.cn/feed"
    rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <title>Scientific Spaces</title>
      <item>
        <title>Muon Optimizer Scaling Laws</title>
        <link>https://spaces.ac.cn/archives/10901</link>
        <pubDate>Mon, 14 Dec 2026 08:00:00 GMT</pubDate>
        <author>Jianlin Su</author>
        <description><![CDATA[<p>Orthogonalized momentum updates maintain spectral norm balance across wide transformer layers.</p>]]></description>
      </item>
      <item>
        <title>RoPE Extrapolation Notes</title>
        <link>https://spaces.ac.cn/archives/10902</link>
        <pubDate>Tue, 15 Dec 2026 06:00:00 GMT</pubDate>
        <author>Jianlin Su</author>
        <description><![CDATA[<p>Frequency base scaling analysis for long-context attention with minimal perplexity drift.</p>]]></description>
      </item>
    </channel></rss>
    """

    sleeps: list[float] = []
    monkeypatch.setattr(blog_mod.time, "sleep", lambda s: sleeps.append(s))

    retriever = _configure_blog_retriever(
        config,
        tmp_path,
        [
            {
                "id": "jianlin_su",
                "name": "Jianlin Su - Scientific Spaces",
                "home_url": "https://spaces.ac.cn/",
                "feed_url": feed_url,
                "format": "rss",
                "tier": 1,
                "pace_seconds": 3.5,
            }
        ],
    )

    article_attempts: dict[str, int] = {}

    def _handler(url: str, _headers: dict[str, str]):
        if url == feed_url:
            return _make_response(text=rss_xml, url=url)
        article_attempts[url] = article_attempts.get(url, 0) + 1
        return _make_response(status_code=403, text="Forbidden", url=url)

    _patch_session_get(monkeypatch, retriever, _handler)
    papers = retriever.retrieve_papers(now=FIXED_NOW)

    assert len(papers) == 2
    assert [p.title for p in papers] == ["Muon Optimizer Scaling Laws", "RoPE Extrapolation Notes"]
    assert "Orthogonalized momentum updates" in (papers[0].full_text or "")
    assert "Orthogonalized momentum updates" in papers[0].abstract
    assert "Frequency base scaling" in (papers[1].full_text or "")
    assert sleeps == [3.5]
    assert article_attempts == {
        "https://spaces.ac.cn/archives/10901": 1,
        "https://spaces.ac.cn/archives/10902": 1,
    }


def test_blog_retriever_isolates_single_source_failure(config, tmp_path, monkeypatch):
    bad_feed = "https://broken.example.com/feed.xml"
    good_feed = "https://sander.ai/feed.xml"
    good_post = "https://sander.ai/2026/12/14/diffusion-schedules.html"

    atom_xml = f"""<?xml version="1.0" encoding="utf-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <title>Sander Dieleman</title>
      <entry>
        <title>Noise Schedules for Diffusion Models</title>
        <link href="{good_post}"/>
        <updated>2026-12-14T11:00:00Z</updated>
        <author><name>Sander Dieleman</name></author>
        <summary>Why log-SNR shift schedules matter across image resolutions.</summary>
      </entry>
    </feed>
    """
    good_html = """
    <html><body><article>
      <h1>Noise Schedules for Diffusion Models</h1>
      <p>High-resolution diffusion training requires shifting the log-SNR schedule to preserve coarse global structure during denoising.</p>
    </article></body></html>
    """

    monkeypatch.setattr(blog_mod.time, "sleep", lambda _: None)

    retriever = _configure_blog_retriever(
        config,
        tmp_path,
        [
            {
                "id": "broken_source",
                "name": "Broken Blog",
                "home_url": "https://broken.example.com/",
                "feed_url": bad_feed,
                "format": "rss",
                "tier": 2,
            },
            {
                "id": "sander_dieleman",
                "name": "Sander Dieleman",
                "home_url": "https://sander.ai/",
                "feed_url": good_feed,
                "format": "atom",
                "tier": 1,
            },
        ],
    )

    def _handler(url: str, _headers: dict[str, str]):
        if url == bad_feed:
            return _make_response(status_code=404, text="Not Found", url=url)
        if url == good_feed:
            return _make_response(text=atom_xml, url=url)
        if url == good_post:
            return _make_response(text=good_html, url=url)
        raise AssertionError(f"Unexpected URL: {url}")

    _patch_session_get(monkeypatch, retriever, _handler)
    papers = retriever.retrieve_papers(now=FIXED_NOW)

    assert retriever.has_failures is True
    assert len(papers) == 1
    assert papers[0].source_id == "sander_dieleman"
    assert papers[0].title == "Noise Schedules for Diffusion Models"


def test_blog_retriever_days_override_and_dry_run_watermark(config, tmp_path, monkeypatch):
    feed_url = "https://example.ai/index.html"
    post_10d = "https://example.ai/posts/ten-days-ago"
    index_html = """
    <html><body>
      <ul>
        <li>
          <a href="/posts/ten-days-ago">Ten Day Old Systems Note</a>
          <time datetime="2026-12-05">Dec 5, 2026</time>
        </li>
      </ul>
    </body></html>
    """
    post_html = """
    <html><body><article>
      <h1>Ten Day Old Systems Note</h1>
      <p>Detailed systems note on KV-cache paging and prefix sharing across multi-turn agent workloads.</p>
    </article></body></html>
    """

    retriever = _configure_blog_retriever(
        config,
        tmp_path,
        [
            {
                "id": "example_html",
                "name": "Example Systems Blog",
                "home_url": "https://example.ai/",
                "feed_url": feed_url,
                "format": "html_index",
                "tier": 2,
                "url_pattern": "/posts/",
            }
        ],
        lookback_days=7,
    )

    def _handler(url: str, _headers: dict[str, str]):
        if url == feed_url:
            return _make_response(text=index_html, url=url)
        if url == post_10d:
            return _make_response(text=post_html, url=url)
        raise AssertionError(f"Unexpected URL: {url}")

    _patch_session_get(monkeypatch, retriever, _handler)

    assert retriever.retrieve_papers(update_watermark=False, now=FIXED_NOW) == []
    assert not retriever.watermark_path.exists()

    preview = retriever.retrieve_papers(days=14, update_watermark=False, now=FIXED_NOW)
    assert len(preview) == 1
    assert preview[0].title == "Ten Day Old Systems Note"
    assert not retriever.watermark_path.exists()


def test_blog_retriever_three_cycle_end_to_end_and_high_water_filtering(config, tmp_path, monkeypatch):
    feed_url = "https://bair.berkeley.edu/blog/feed.xml"
    sleeps: list[float] = []
    monkeypatch.setattr(blog_mod.time, "sleep", lambda s: sleeps.append(s))

    feed_state = {"xml": ""}

    def _rss(items_xml: str) -> str:
        return f'<?xml version="1.0" encoding="UTF-8"?><rss version="2.0" xmlns:content="http://purl.org/rss/1.0/modules/content/"><channel><title>BAIR</title>{items_xml}</channel></rss>'

    article_bodies = {
        "https://bair.berkeley.edu/blog/2026/12/11/post-a/": "<html><body><article><h1>Post A</h1><p>Full text for Post A covering offline RL dynamics and value iteration bounds.</p></article></body></html>",
        "https://bair.berkeley.edu/blog/2026/12/13/post-b/": "<html><body><article><h1>Post B</h1><p>Full text for Post B covering diffusion policy guidance and action chunking.</p></article></body></html>",
        "https://bair.berkeley.edu/blog/2026/12/14/post-c/": "<html><body><article><h1>Post C</h1><p>Full text for Post C covering speculative decoding trees on edge NPUs.</p></article></body></html>",
    }

    retriever = _configure_blog_retriever(
        config,
        tmp_path,
        [
            {
                "id": "bair_blog",
                "name": "BAIR Blog",
                "home_url": "https://bair.berkeley.edu/blog/",
                "feed_url": feed_url,
                "format": "rss",
                "tier": 2,
            }
        ],
    )

    def _handler(url: str, _headers: dict[str, str]):
        if url == feed_url:
            return _make_response(text=feed_state["xml"], url=url)
        clean = canonicalize_url(url) + "/"
        if clean in article_bodies:
            return _make_response(text=article_bodies[clean], url=url)
        raise AssertionError(f"Unexpected URL fetched: {url}")

    _patch_session_get(monkeypatch, retriever, _handler)

    feed_state["xml"] = _rss(
        """
        <item><title>Post A</title><link>https://bair.berkeley.edu/blog/2026/12/11/post-a/</link><pubDate>Fri, 11 Dec 2026 09:00:00 GMT</pubDate><description>Short summary A</description></item>
        <item><title>Post B</title><link>https://bair.berkeley.edu/blog/2026/12/13/post-b/</link><pubDate>Sun, 13 Dec 2026 09:00:00 GMT</pubDate><description>Short summary B</description></item>
        """
    )
    c1 = retriever.retrieve_papers(now=FIXED_NOW)
    assert [p.title for p in c1] == ["Post A", "Post B"]
    assert sleeps == []

    c2 = retriever.retrieve_papers(now=FIXED_NOW)
    assert c2 == []

    feed_state["xml"] = _rss(
        """
        <item><title>Post A Updated</title><link>http://www.bair.berkeley.edu/blog/2026/12/11/post-a/?utm_source=x#intro</link><pubDate>Fri, 11 Dec 2026 09:00:00 GMT</pubDate></item>
        <item><title>Unseen Stale Post</title><link>https://bair.berkeley.edu/blog/2026/12/10/stale/</link><pubDate>Thu, 10 Dec 2026 09:00:00 GMT</pubDate></item>
        <item><title>Post C</title><link>https://bair.berkeley.edu/blog/2026/12/14/post-c/</link><pubDate>Mon, 14 Dec 2026 09:00:00 GMT</pubDate></item>
        """
    )
    c3 = retriever.retrieve_papers(now=FIXED_NOW)
    assert [p.title for p in c3] == ["Post C"]


def test_blog_retriever_retries_transient_503_but_fails_fast_on_403_and_value_error(config, tmp_path, monkeypatch):
    monkeypatch.setattr(blog_mod.time, "sleep", lambda _: None)
    retriever = _configure_blog_retriever(config, tmp_path, [])

    attempts = {"503": 0, "403": 0, "val": 0}

    def _handler(url: str, _headers: dict[str, str]):
        if url == "https://transient.example/feed":
            attempts["503"] += 1
            if attempts["503"] == 1:
                return _make_response(status_code=503, text="Service Unavailable", url=url)
            return _make_response(status_code=200, text="ok", url=url)
        if url == "https://forbidden.example/feed":
            attempts["403"] += 1
            return _make_response(status_code=403, text="Forbidden", url=url)
        if url == "https://badval.example/feed":
            attempts["val"] += 1
            raise ValueError("invalid config")
        raise AssertionError(url)

    _patch_session_get(monkeypatch, retriever, _handler)
    monkeypatch.setattr(retriever._fetch_url.retry, "sleep", lambda _: None)

    resp = retriever._fetch_url("https://transient.example/feed")
    assert resp.status_code == 200
    assert attempts["503"] == 2

    with pytest.raises(requests.HTTPError):
        retriever._fetch_url("https://forbidden.example/feed")
    assert attempts["403"] == 1

    with pytest.raises(ValueError):
        retriever._fetch_url("https://badval.example/feed")
    assert attempts["val"] == 1


def test_blog_retriever_sitemap_falls_back_to_lastmod_when_date_index_unavailable(config, tmp_path, monkeypatch):
    sitemap_url = "https://thinkingmachines.ai/sitemap.xml"
    date_index_url = "https://thinkingmachines.ai/blog/"
    post_url = "https://thinkingmachines.ai/blog/fallback-post/"

    sitemap_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
    <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <url><loc>{post_url}</loc><lastmod>2026-12-14T00:00:00Z</lastmod></url>
    </urlset>
    """
    post_html = """
    <html><body><article>
      <h1>Fallback Post Title</h1>
      <p>Content extracted cleanly even when the blog index page returns 503 during sitemap polling.</p>
    </article></body></html>
    """

    retriever = _configure_blog_retriever(
        config,
        tmp_path,
        [
            {
                "id": "thinking_machines",
                "name": "Thinking Machines Lab",
                "home_url": "https://thinkingmachines.ai/blog/",
                "feed_url": sitemap_url,
                "format": "sitemap",
                "tier": 1,
                "url_pattern": "/blog/",
                "date_index_url": date_index_url,
            }
        ],
    )
    monkeypatch.setattr(retriever._fetch_url.retry, "sleep", lambda _: None)

    def _handler(url: str, _headers: dict[str, str]):
        if url == sitemap_url:
            return _make_response(text=sitemap_xml, url=url)
        if url == date_index_url:
            return _make_response(status_code=403, text="Forbidden", url=url)
        if url == post_url:
            return _make_response(text=post_html, url=url)
        raise AssertionError(url)

    _patch_session_get(monkeypatch, retriever, _handler)
    papers = retriever.retrieve_papers(now=FIXED_NOW)
    assert len(papers) == 1
    assert papers[0].title == "Fallback Post Title"
    assert papers[0].published == "2026-12-14T00:00:00+00:00"


def test_blog_retriever_utf8_without_charset_stale_html_pubdate_and_gfm_math_pipe(config, tmp_path, monkeypatch):
    math_table_html = """
    <html><body><article>
      <h1>RL Objectives</h1>
      <table>
        <tr><th>Method</th><th>Objective</th><th>Penalty</th></tr>
        <tr>
          <td>GRPO</td>
          <td><span class="katex"><annotation encoding="application/x-tex">\\pi_\\theta(a | s)</annotation></span></td>
          <td>\\(\\|\\pi_\\theta - \\pi_{\\text{ref}}\\|_1\\)</td>
        </tr>
      </table>
    </article></body></html>
    """
    md = extract_blog_markdown(math_table_html)
    table_lines = [ln for ln in md.splitlines() if ln.startswith("|")]
    assert len(table_lines) == 3
    for row in table_lines:
        unescaped = sum(1 for i, ch in enumerate(row) if ch == "|" and (i == 0 or row[i - 1] != "\\"))
        assert unescaped == 4, f"Malformed GFM table row: {row}"

    sitemap_url = "https://example.org/sitemap.xml"
    fresh_url = "https://example.org/research/fresh-post"
    stale_url = "https://example.org/research/stale-post"
    sitemap_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
    <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <url><loc>{fresh_url}</loc><lastmod>2026-12-14T00:00:00Z</lastmod></url>
      <url><loc>{stale_url}</loc><lastmod>2026-12-14T00:00:00Z</lastmod></url>
    </urlset>
    """
    fresh_bytes = (
        "<html><head><meta charset='utf-8'><meta property='article:published_time' content='2026-12-13T00:00:00Z'/></head>"
        "<body><article><h1>Fresh Post</h1><p>This post originally appeared on Amil\u2019s blog with clean UTF-8 quotes.</p></article></body></html>"
    ).encode("utf-8")
    stale_bytes = (
        "<html><head><meta property='article:published_time' content='2026-01-15T00:00:00Z'/></head>"
        "<body><article><h1>Old Working Paper</h1><p>Published eleven months ago.</p></article></body></html>"
    ).encode("utf-8")

    retriever = _configure_blog_retriever(
        config,
        tmp_path,
        [
            {
                "id": "example_lab",
                "name": "Example Lab",
                "home_url": "https://example.org/research",
                "feed_url": sitemap_url,
                "format": "sitemap",
                "tier": 2,
                "url_pattern": "/research/",
            }
        ],
    )

    def _handler(url: str, _headers: dict[str, str]):
        if url == sitemap_url:
            return _make_response(text=sitemap_xml, url=url)
        if url == fresh_url:
            return SimpleNamespace(
                status_code=200,
                content=fresh_bytes,
                text=fresh_bytes.decode("latin-1"),  # simulates requests ISO-8859-1 fallback
                encoding="ISO-8859-1",
                apparent_encoding="utf-8",
                headers={"Content-Type": "text/html"},
                url=url,
                raise_for_status=lambda: None,
            )
        if url == stale_url:
            return SimpleNamespace(
                status_code=200,
                content=stale_bytes,
                text=stale_bytes.decode("utf-8"),
                encoding="utf-8",
                apparent_encoding="utf-8",
                headers={"Content-Type": "text/html; charset=utf-8"},
                url=url,
                raise_for_status=lambda: None,
            )
        raise AssertionError(url)

    _patch_session_get(monkeypatch, retriever, _handler)
    posts = retriever.retrieve_blog_posts(days=7, update_watermark=False, now=FIXED_NOW)
    assert [p.title for p in posts] == ["Fresh Post"]
    assert "Amil\u2019s blog" in (posts[0].full_text or "")
    assert "â" not in (posts[0].full_text or "")


