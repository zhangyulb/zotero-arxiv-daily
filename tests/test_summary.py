from __future__ import annotations

from datetime import datetime
import json
import time
from types import SimpleNamespace

import httpx
import openai
import tiktoken

from zotero_arxiv_daily.construct_email import render_radar_email
from zotero_arxiv_daily.protocol import CorpusPaper, Paper, RankedDigest, ZoteroNeighbor
from zotero_arxiv_daily.summary import (
    build_radar_digest,
    render_radar_markdown,
    verify_radar_grounding,
)


def _make_stub_llm_client(responses: list[str], captured_calls: list[dict] | None = None):
    idx = {"n": 0}

    def create(**kwargs):
        if captured_calls is not None:
            captured_calls.append(kwargs)
        pos = min(idx["n"], len(responses) - 1)
        idx["n"] += 1
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=responses[pos]))]
        )

    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
        responses=SimpleNamespace(create=lambda **kw: SimpleNamespace(output_text=responses[0])),
    )


def _llm_params(api_key: str | None = "sk-test") -> dict:
    return {
        "api": {"key": api_key, "base_url": "https://api.openai.com/v1"},
        "api_mode": "chat_completion",
        "language": "English",
        "generation_kwargs": {"model": "gpt-4o-mini", "max_tokens": 4096},
    }


def _sample_ranked_digest() -> tuple[RankedDigest, dict[str, CorpusPaper]]:
    z1 = ZoteroNeighbor(
        key="ZKEY0001",
        title="Fast Diffusion Sampling with Distillation",
        date_added="2026-01-10",
        similarity=0.8421,
    )
    z2 = ZoteroNeighbor(
        key="ZKEY0002",
        title="KV-Cache Quantization at Scale",
        date_added="2026-02-04",
        similarity=0.7912,
    )
    z3 = ZoteroNeighbor(
        key="ZKEY0003",
        title="Persistent Memory for Coding Agents",
        date_added="2026-03-01",
        similarity=0.7345,
    )
    z4 = ZoteroNeighbor(
        key="ZKEY0004",
        title="Reinforcement Learning Post-Training Survey",
        date_added="2026-03-12",
        similarity=0.6810,
    )

    zotero_by_key = {
        "ZKEY0001": CorpusPaper(
            title=z1.title,
            abstract="Prior distillation baseline.",
            added_date=datetime(2026, 1, 10),
            paths=["2026/diffusion"],
            key="ZKEY0001",
            url="https://arxiv.org/abs/2501.00001",
        ),
        "ZKEY0002": CorpusPaper(
            title=z2.title,
            abstract="Prior KV-cache baseline.",
            added_date=datetime(2026, 2, 4),
            paths=["2026/inference"],
            key="ZKEY0002",
            url="https://arxiv.org/abs/2502.00002",
        ),
        "ZKEY0003": CorpusPaper(
            title=z3.title,
            abstract="Prior agent memory baseline.",
            added_date=datetime(2026, 3, 1),
            paths=["2026/agents"],
            key="ZKEY0003",
        ),
        "ZKEY0004": CorpusPaper(
            title=z4.title,
            abstract="Prior RL post-training baseline.",
            added_date=datetime(2026, 3, 12),
            paths=["2026/rl"],
            key="ZKEY0004",
        ),
    }

    core1 = Paper(
        source="arxiv",
        title="FlashStep Diffusion",
        authors=["Alice Chen", "Bob Li"],
        abstract=(
            "We propose FlashStep, a progressive trajectory rectifier that generates high-fidelity images "
            "in 10 steps with a 6.70x speedup over DDIM. On ImageNet, it reaches PSNR 16.35 dB and FID 12.4 "
            "while using a 4B parameter backbone, though long-horizon video stability remains open."
        ),
        url="https://arxiv.org/abs/2603.10001",
        pdf_url="https://arxiv.org/pdf/2603.10001",
        canonical_id="arxiv:2603.10001",
        score=0.91,
        lane="core",
        affiliations=["MIT", "Stanford University"],
        published="2026-12-15",
        zotero_neighbors=[z1],
    )
    core2 = Paper(
        source="arxiv",
        title="Sub-Bit KV Compression",
        authors=["Carol Wu"],
        abstract=(
            "Sub-Bit KV Compression quantizes attention caches across long contexts. "
            "It saves 2,033 GB across cluster traces and achieves 86.8% accuracy at 3.2 tokens per millisecond "
            "with a 24.82 min calibration budget."
        ),
        url="https://arxiv.org/abs/2603.10002",
        pdf_url="https://arxiv.org/pdf/2603.10002",
        canonical_id="arxiv:2603.10002",
        score=0.87,
        lane="core",
        zotero_neighbors=[z2],
    )
    core3 = Paper(
        source="arxiv",
        title="Sparse Attention Kernels",
        authors=["Dan Park"],
        abstract="Block-sparse attention kernels reduce prefill latency by 2.4x without accuracy loss.",
        url="https://arxiv.org/abs/2603.10003",
        pdf_url="https://arxiv.org/pdf/2603.10003",
        canonical_id="arxiv:2603.10003",
        score=0.79,
        lane="core",
        zotero_neighbors=[z2],
    )
    tail1 = Paper(
        source="arxiv",
        title="Verified Memory Graphs for Coding Agents",
        authors=["Eva Gomez"],
        abstract=(
            "We introduce verified memory graphs that audit tool traces before committing facts. "
            "On SWE tasks, precision rises by 14.2% with 18 ms lookup overhead."
        ),
        url="https://arxiv.org/abs/2603.20001",
        pdf_url="https://arxiv.org/pdf/2603.20001",
        canonical_id="arxiv:2603.20001",
        score=0.72,
        lane="tail_rescue",
        zotero_neighbors=[z3],
    )
    tail2 = Paper(
        source="arxiv",
        title="Reward Verifier Rollouts for GRPO",
        authors=["Frank Xu"],
        abstract="Adaptive verifier budgets cut RL rollout compute by 35% on math reasoning.",
        url="https://arxiv.org/abs/2603.20002",
        pdf_url="https://arxiv.org/pdf/2603.20002",
        canonical_id="arxiv:2603.20002",
        score=0.68,
        lane="tail_rescue",
        zotero_neighbors=[z4],
    )
    companion_blog = Paper(
        source="blog",
        item_kind="companion_pair",
        source_id="thinking_machines",
        source_name="Thinking Machines Lab",
        trust_tier=1,
        title="Deterministic Inference Notes",
        authors=["Thinking Machines Team"],
        abstract=(
            "We dissect batch-invariant attention kernels that eliminate nondeterminism across serving runs. "
            "Overhead stays under 4.5% on production clusters."
        ),
        url="https://thinkingmachines.ai/blog/deterministic-inference",
        companion_url="https://arxiv.org/abs/2603.30001",
        companion_title="Batch-Invariant Attention Kernels",
        pdf_url="https://arxiv.org/pdf/2603.30001",
        canonical_id="arxiv:2603.30001",
        linked_arxiv_ids=["2603.30001"],
        score=0.88,
        lane="blog",
        zotero_neighbors=[z2],
    )
    blog2 = Paper(
        source="blog",
        item_kind="blog",
        source_id="lilian_weng",
        source_name="Lilian Weng - Lil'Log",
        trust_tier=1,
        title="Notes on Self-Verifying Agents",
        authors=["Lilian Weng"],
        abstract="A deep survey of test-time verification loops and structured memory retrieval for agents.",
        url="https://lilianweng.github.io/posts/2026-self-verifying-agents",
        canonical_id="url:https://lilianweng.github.io/posts/2026-self-verifying-agents",
        score=0.76,
        lane="blog",
        zotero_neighbors=[z3],
    )
    blog3 = Paper(
        source="blog",
        item_kind="blog",
        source_id="vllm_blog",
        source_name="vLLM Blog",
        trust_tier=2,
        title="FP8 Disaggregated Prefill",
        authors=["vLLM Team"],
        abstract="Disaggregated prefill cuts tail latency by 31% under bursty traffic.",
        url="https://blog.vllm.ai/2026/12/fp8-prefill",
        canonical_id="url:https://blog.vllm.ai/2026/12/fp8-prefill",
        score=0.70,
        lane="blog",
        zotero_neighbors=[z2],
    )

    ranked = RankedDigest(
        core_papers=[core1, core2, core3],
        tail_rescues=[tail1, tail2],
        blog_posts=[companion_blog, blog2, blog3],
        all_ranked=[core1, companion_blog, core2, core3, blog2, tail1, blog3, tail2],
        arxiv_score_percentiles={"p50": 0.60, "p65": 0.70, "p85": 0.85},
    )
    return ranked, zotero_by_key


def test_build_radar_digest_with_stub_openai_client_passes_grounding():
    ranked, zotero_by_key = _sample_ranked_digest()
    llm_payload = {
        "synthesis_bullets": [
            "Inference serving gains pair #3's 2,033 GB cache savings with #2's under 4.5% determinism overhead.",
            "#1 FlashStep Diffusion reaches 6.70x speedup in 10 steps on a 4B backbone.",
            "#4 Agent memory verification improves precision by 14.2% at 18 ms lookup overhead.",
        ],
        "items": [
            {
                "index": 1,
                "theme": "Diffusion Speedup",
                "action": "Deep-Read",
                "mechanism": "Progressive trajectory rectifier cuts denoising to 10 steps on a 4B backbone.",
                "evidence_and_caveats": "Achieves 6.70x speedup, PSNR 16.35 dB, and FID 12.4; video stability remains open.",
                "zotero_delta": "Extends [ZKEY0001] *Fast Diffusion Sampling with Distillation* (sim 0.8421).",
                "one_line_summary": "Rectified sampling hits 6.70x speedup in 10 steps.",
            },
            {
                "index": 2,
                "theme": "Deterministic Serving",
                "action": "Deep-Read",
                "mechanism": "Batch-invariant attention kernels remove nondeterminism across serving runs.",
                "evidence_and_caveats": "Production overhead stays under 4.5%.",
                "zotero_delta": "Complements [ZKEY0002] *KV-Cache Quantization at Scale* (sim 0.7912).",
                "one_line_summary": "Batch-invariant kernels keep overhead under 4.5%.",
            },
            {
                "index": 3,
                "theme": "KV Compression",
                "action": "Deep-Read",
                "mechanism": "Sub-bit cache quantization compresses long-context attention states.",
                "evidence_and_caveats": "Saves 2,033 GB with 86.8% accuracy at 3.2 tokens/ms after 24.82 min calibration.",
                "zotero_delta": "Builds on [ZKEY0002] *KV-Cache Quantization at Scale* (sim 0.7912).",
                "one_line_summary": "Saves 2,033 GB at 86.8% accuracy.",
            },
            {
                "index": 4,
                "theme": "Agent Memory",
                "action": "Save-to-Inbox",
                "mechanism": "Verified memory graphs audit tool traces prior to storing facts.",
                "evidence_and_caveats": "Precision rises by 14.2% with 18 ms lookup overhead.",
                "zotero_delta": "Related to [ZKEY0003] *Persistent Memory for Coding Agents* (sim 0.7345).",
                "one_line_summary": "Audited memory raises precision by 14.2%.",
            },
        ],
    }

    captured: list[dict] = []
    client = _make_stub_llm_client([json.dumps(llm_payload)], captured_calls=captured)

    digest = build_radar_digest(
        ranked,
        openai_client=client,
        llm_params=_llm_params(),
        date_str="2026-12-15",
        total_arxiv_screened=95,
        total_blogs_screened=12,
    )

    assert digest.has_failures is False
    assert digest.is_quiet_day is False
    assert len(digest.deep_cards) == 4
    assert len(digest.quick_radar) == 4
    assert [item.index for item in digest.all_items] == list(range(1, 9))
    deep_lanes = {item.lane for item in digest.deep_cards}
    assert "core" in deep_lanes
    assert "tail_rescue" in deep_lanes
    assert "blog" in deep_lanes
    assert digest.deep_cards[0].theme == "Diffusion Speedup"
    assert len(digest.synthesis_bullets) == 3
    assert digest.companion_pairs == [
        ("https://thinkingmachines.ai/blog/deterministic-inference", "2603.30001")
    ]
    assert len(captured) == 1

    md = render_radar_markdown(digest)
    report = verify_radar_grounding(
        md,
        ranked.all_ranked,
        zotero_by_key=zotero_by_key,
        companion_pairs=digest.companion_pairs,
        is_quiet_day=digest.is_quiet_day,
    )
    assert report.passed is True, f"Unexpected grounding failures: {report.failures}"
    assert report.urls_verified == report.urls_total and report.urls_total > 0
    assert report.arxiv_ids_verified == report.arxiv_ids_total and report.arxiv_ids_total > 0
    assert report.zotero_keys_verified == report.zotero_keys_total and report.zotero_keys_total > 0
    assert report.zotero_titles_verified > 0
    assert report.layer1_quant_checked > 0
    assert report.quant_claims_verified == report.quant_claims_total
    assert report.companion_pairs_merged == 1
    assert report.companion_pairs_total == 1
    assert report.layer1_readable_words <= 300


def test_build_radar_digest_deterministic_fallback_when_no_client():
    ranked, zotero_by_key = _sample_ranked_digest()
    digest = build_radar_digest(ranked, openai_client=None, date_str="2026-12-15")

    assert digest.has_failures is False
    assert len(digest.all_items) == 8
    assert digest.synthesis_bullets

    md = render_radar_markdown(digest)
    report = verify_radar_grounding(
        md,
        ranked.all_ranked,
        zotero_by_key=zotero_by_key,
        companion_pairs=digest.companion_pairs,
        is_quiet_day=digest.is_quiet_day,
    )
    assert report.passed is True, f"Fallback failed grounding: {report.failures}"


def test_build_radar_digest_skips_llm_when_api_key_missing():
    ranked, _ = _sample_ranked_digest()
    called = []
    client = _make_stub_llm_client(["{}"], captured_calls=called)

    digest = build_radar_digest(
        ranked,
        openai_client=client,
        llm_params=_llm_params(api_key=None),
        date_str="2026-12-15",
    )

    assert len(called) == 0
    assert digest.has_failures is False
    assert len(digest.all_items) == 8


def test_build_radar_digest_falls_back_and_sets_has_failures_on_llm_error(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _: None)
    ranked, zotero_by_key = _sample_ranked_digest()

    broken_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kw: (_ for _ in ()).throw(RuntimeError("upstream timeout"))
            )
        )
    )

    digest = build_radar_digest(
        ranked,
        openai_client=broken_client,
        llm_params=_llm_params(),
        date_str="2026-12-15",
    )

    assert digest.has_failures is True
    assert len(digest.all_items) == 8
    md = render_radar_markdown(digest)
    report = verify_radar_grounding(
        md,
        ranked.all_ranked,
        zotero_by_key=zotero_by_key,
        companion_pairs=digest.companion_pairs,
    )
    assert report.passed is True, f"Error fallback failed grounding: {report.failures}"


def test_build_radar_digest_does_not_retry_permanent_403():
    ranked, _ = _sample_ranked_digest()
    calls = []
    req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    resp = httpx.Response(403, request=req, json={"error": "forbidden"})

    def create_403(**kwargs):
        calls.append(kwargs)
        raise openai.PermissionDeniedError("403", response=resp, body={"error": "forbidden"})

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_403)))
    digest = build_radar_digest(ranked, openai_client=client, llm_params=_llm_params(), date_str="2026-12-15")

    assert digest.has_failures is True
    assert len(calls) == 1


def test_build_radar_digest_bounds_prompt_tokens_under_6000():
    z1 = ZoteroNeighbor(key="ZKEY0001", title="Base Paper", date_added="2026-01-01", similarity=0.8000)
    huge_paper = Paper(
        source="arxiv",
        title="Very Long Paper",
        authors=["Author A"],
        abstract="Achieves 86.8% accuracy in 10 steps.",
        full_text=("detailed experimental token " * 8000),
        url="https://arxiv.org/abs/2603.40001",
        canonical_id="arxiv:2603.40001",
        score=0.9,
        lane="core",
        zotero_neighbors=[z1],
    )
    ranked = RankedDigest(
        core_papers=[huge_paper],
        tail_rescues=[],
        blog_posts=[],
        all_ranked=[huge_paper],
        arxiv_score_percentiles={},
    )
    valid_json = json.dumps(
        {
            "synthesis_bullets": ["#1 focuses on efficient 10 steps sampling."],
            "items": [
                {
                    "index": 1,
                    "theme": "Core Research",
                    "action": "Deep-Read",
                    "mechanism": "Runs in 10 steps.",
                    "evidence_and_caveats": "Achieves 86.8% accuracy.",
                    "zotero_delta": "[ZKEY0001] *Base Paper* (sim 0.8000)",
                    "one_line_summary": "Achieves 86.8% accuracy in 10 steps.",
                }
            ],
        }
    )
    captured: list[dict] = []
    client = _make_stub_llm_client([valid_json], captured_calls=captured)

    digest = build_radar_digest(ranked, openai_client=client, llm_params=_llm_params(), date_str="2026-12-15")
    assert digest.has_failures is False
    assert len(captured) == 1
    enc = tiktoken.encoding_for_model("gpt-4o")
    total_tokens = sum(len(enc.encode(m["content"])) for m in captured[0]["messages"])
    assert total_tokens <= 6000


def test_build_radar_digest_grounding_gate_repairs_or_falls_back():
    z1 = ZoteroNeighbor(key="ZKEY0001", title="Base Diffusion", date_added="2026-01-01", similarity=0.8123)
    paper = Paper(
        source="arxiv",
        title="Clean Diffusion",
        authors=["Author A"],
        abstract="Clean Diffusion reaches 86.8% accuracy in 10 steps.",
        url="https://arxiv.org/abs/2603.50001",
        canonical_id="arxiv:2603.50001",
        score=0.9,
        lane="core",
        zotero_neighbors=[z1],
    )
    ranked = RankedDigest(
        core_papers=[paper],
        tail_rescues=[],
        blog_posts=[],
        all_ranked=[paper],
        arxiv_score_percentiles={},
    )

    hallucinated = json.dumps(
        {
            "synthesis_bullets": ["Hallucinated 99.9% gain from https://fake.example.com/nope."],
            "items": [
                {
                    "index": 1,
                    "theme": "Diffusion",
                    "action": "Deep-Read",
                    "mechanism": "Uses fake 99.9% trick.",
                    "evidence_and_caveats": "Fake 42x speedup.",
                    "zotero_delta": "[FAKEKEY9] *Wrong* (sim 0.9999)",
                    "one_line_summary": "Fake.",
                }
            ],
        }
    )
    repaired = json.dumps(
        {
            "synthesis_bullets": ["Clean Diffusion hits 86.8% accuracy in 10 steps."],
            "items": [
                {
                    "index": 1,
                    "theme": "Diffusion",
                    "action": "Deep-Read",
                    "mechanism": "Runs clean denoising in 10 steps.",
                    "evidence_and_caveats": "Reaches 86.8% accuracy.",
                    "zotero_delta": "[ZKEY0001] *Base Diffusion* (sim 0.8123)",
                    "one_line_summary": "Reaches 86.8% accuracy in 10 steps.",
                }
            ],
        }
    )

    calls_repair: list[dict] = []
    client_repair = _make_stub_llm_client([hallucinated, repaired], captured_calls=calls_repair)
    digest_ok = build_radar_digest(
        ranked, openai_client=client_repair, llm_params=_llm_params(), date_str="2026-12-15"
    )
    assert len(calls_repair) == 2
    assert digest_ok.has_failures is False
    assert "86.8%" in digest_ok.deep_cards[0].evidence_and_caveats

    calls_fail: list[dict] = []
    client_fail = _make_stub_llm_client([hallucinated, hallucinated], captured_calls=calls_fail)
    digest_fb = build_radar_digest(
        ranked, openai_client=client_fail, llm_params=_llm_params(), date_str="2026-12-15"
    )
    assert len(calls_fail) == 2
    assert digest_fb.has_failures is True
    md_fb = render_radar_markdown(digest_fb)
    assert "99.9%" not in md_fb
    assert "FAKEKEY9" not in md_fb
    assert verify_radar_grounding(md_fb, [paper], is_quiet_day=digest_fb.is_quiet_day).passed is True


def test_build_radar_digest_merges_unmerged_companion_pair_across_lanes():
    arxiv_paper = Paper(
        source="arxiv",
        title="Kernel Invariance Paper",
        authors=["Author A"],
        abstract="Batch-invariant kernels keep overhead under 4.5%.",
        url="https://arxiv.org/abs/2603.60001",
        pdf_url="https://arxiv.org/pdf/2603.60001",
        score=0.88,
        lane="core",
    )
    blog_post = Paper(
        source="blog",
        item_kind="blog",
        source_name="Thinking Machines Lab",
        trust_tier=1,
        title="Kernel Invariance Blog",
        authors=["Team"],
        abstract="See https://arxiv.org/abs/2603.60001 for full proofs.",
        url="https://thinkingmachines.ai/blog/kernel-invariance",
        linked_arxiv_ids=["2603.60001"],
        score=0.85,
        lane="blog",
    )
    ranked = RankedDigest(
        core_papers=[arxiv_paper],
        tail_rescues=[],
        blog_posts=[blog_post],
        all_ranked=[arxiv_paper, blog_post],
        arxiv_score_percentiles={},
    )
    digest = build_radar_digest(ranked, date_str="2026-12-15")
    assert len(digest.all_items) == 1
    assert digest.all_items[0].item_kind == "companion_pair"
    assert digest.companion_pairs == [("https://thinkingmachines.ai/blog/kernel-invariance", "2603.60001")]

    md = render_radar_markdown(digest)
    report = verify_radar_grounding(md, [arxiv_paper, blog_post], is_quiet_day=digest.is_quiet_day)
    assert report.passed is True, f"Failures: {report.failures}"
    assert report.companion_pairs_merged == 1
    assert report.companion_pairs_total == 1


def test_quiet_day_auto_detection_compact_budget_and_html_badge():
    z1 = ZoteroNeighbor(key="ZKEY0001", title="Diffusion Distillation", date_added="2026-01-10", similarity=0.8421)
    p1 = Paper(
        source="arxiv",
        title="Fast Rectified Flow",
        authors=["Alice Chen"],
        abstract="Rectified flow cuts sampling to 10 steps with 6.70x speedup.",
        url="https://arxiv.org/abs/2603.70001",
        pdf_url="https://arxiv.org/pdf/2603.70001",
        canonical_id="arxiv:2603.70001",
        score=0.89,
        lane="core",
        zotero_neighbors=[z1],
    )
    p2 = Paper(
        source="blog",
        item_kind="blog",
        source_name="Sander Dieleman",
        trust_tier=1,
        title="Diffusion Scaling Notes",
        authors=["Sander Dieleman"],
        abstract="Analyzes noise schedules across 4B models with minimal overhead.",
        url="https://sander.ai/2026/12/scaling",
        canonical_id="url:https://sander.ai/2026/12/scaling",
        score=0.81,
        lane="blog",
    )
    ranked = RankedDigest(
        core_papers=[p1],
        tail_rescues=[],
        blog_posts=[p2],
        all_ranked=[p1, p2],
        arxiv_score_percentiles={},
    )

    digest = build_radar_digest(
        ranked,
        date_str="2026-12-15",
        total_arxiv_screened=40,
        total_blogs_screened=5,
        quiet_day_max_items=2,
    )
    assert digest.is_quiet_day is True
    assert len(digest.all_items) == 2

    md = render_radar_markdown(digest)
    assert "# Daily Research Brief — Quiet Day (2026-12-15)" in md
    report = verify_radar_grounding(md, [p1, p2], is_quiet_day=True)
    assert report.passed is True, f"Quiet-day grounding failed: {report.failures}"
    assert report.total_readable_words <= 250

    email_html = render_radar_email(digest)
    assert "Quiet Day" in email_html
    assert "Fast Rectified Flow" in email_html
    assert "Diffusion Scaling Notes" in email_html
    assert "40 arXiv papers and 5 blog posts" in email_html


def test_empty_digest_markdown_and_email_fallback():
    ranked = RankedDigest(
        core_papers=[],
        tail_rescues=[],
        blog_posts=[],
        all_ranked=[],
        arxiv_score_percentiles={},
    )
    digest = build_radar_digest(ranked, date_str="2026-12-15")
    assert digest.is_quiet_day is False
    assert digest.all_items == []

    md = render_radar_markdown(digest)
    assert "No high-signal items surfaced today." in md

    email_html = render_radar_email(digest)
    assert "No Papers Today" in email_html


def test_render_radar_email_prototype_c_structure_companion_links_and_html_escaping():
    ranked, _ = _sample_ranked_digest()
    xss_paper = Paper(
        source="arxiv",
        title='Safe <script>alert("xss")</script> & "Quoted" Title',
        authors=["Alice <img src=x onerror=alert(1)>"],
        abstract="Evaluates <b>bold</b> metrics cleanly.",
        url="https://arxiv.org/abs/2603.80001",
        pdf_url="javascript:alert(1)",
        canonical_id="arxiv:2603.80001",
        score=0.99,
        lane="core",
        affiliations=["Lab <A&B>"],
    )
    ranked.core_papers.insert(0, xss_paper)
    ranked.all_ranked.insert(0, xss_paper)

    digest = build_radar_digest(
        ranked,
        date_str="2026-12-15",
        total_arxiv_screened=120,
        total_blogs_screened=14,
    )
    html = render_radar_email(digest)

    assert "Layer 1 &mdash; Triage Table" in html
    assert "Cross-Source Synthesis" in html
    assert "Layer 2 &mdash; Deep-Read Cards" in html
    assert "Quick Radar" in html
    assert "120 arXiv papers and 14 blog posts" in html
    assert "Reply with item numbers to save to Zotero" in html

    assert "https://thinkingmachines.ai/blog/deterministic-inference" in html
    assert "https://arxiv.org/abs/2603.30001" in html
    assert "Companion arXiv:2603.30001" in html

    assert "<script>" not in html
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in html
    assert "&lt;img src=x onerror=alert(1)&gt;" in html
    assert 'href="javascript:' not in html
    assert "Lab &lt;A&amp;B&gt;" in html


def _build_valid_baseline_for_mutation():
    ranked, zotero_by_key = _sample_ranked_digest()
    digest = build_radar_digest(
        ranked,
        date_str="2026-12-15",
        total_arxiv_screened=95,
        total_blogs_screened=12,
    )
    md = render_radar_markdown(digest)
    baseline_report = verify_radar_grounding(
        md,
        ranked.all_ranked,
        zotero_by_key=zotero_by_key,
        companion_pairs=digest.companion_pairs,
        is_quiet_day=digest.is_quiet_day,
    )
    assert baseline_report.passed is True, f"Baseline should pass: {baseline_report.failures}"
    return md, digest, ranked.all_ranked, zotero_by_key


def test_verifier_catches_hallucinated_url_and_arxiv_id():
    md, digest, items, zotero_by_key = _build_valid_baseline_for_mutation()

    bad_url_md = md.replace(
        "https://blog.vllm.ai/2026/12/fp8-prefill",
        "https://hallucinated.example.com/fake-post",
    )
    r_url = verify_radar_grounding(
        bad_url_md, items, zotero_by_key=zotero_by_key, companion_pairs=digest.companion_pairs
    )
    assert r_url.passed is False
    assert r_url.urls_verified < r_url.urls_total
    assert any("Ungrounded URL" in f for f in r_url.failures)

    bad_arxiv_md = md + "\n- Extra reference to arXiv:2609.99999.\n"
    r_ax = verify_radar_grounding(
        bad_arxiv_md, items, zotero_by_key=zotero_by_key, companion_pairs=digest.companion_pairs
    )
    assert r_ax.passed is False
    assert r_ax.arxiv_ids_verified < r_ax.arxiv_ids_total
    assert any("Ungrounded arXiv ID" in f and "2609.99999" in f for f in r_ax.failures)


def test_verifier_catches_zotero_key_title_and_similarity_mismatches():
    md, digest, items, zotero_by_key = _build_valid_baseline_for_mutation()

    bad_key_md = md.replace("[ZKEY0001]", "[FAKE9999]", 1)
    r_key = verify_radar_grounding(
        bad_key_md, items, zotero_by_key=zotero_by_key, companion_pairs=digest.companion_pairs
    )
    assert r_key.passed is False
    assert any("Ungrounded Zotero key: [FAKE9999]" in f for f in r_key.failures)

    bad_title_md = md.replace(
        "[ZKEY0001] *Fast Diffusion Sampling with Distillation*",
        "[ZKEY0001] *Completely Fabricated Paper Title*",
        1,
    )
    r_title = verify_radar_grounding(
        bad_title_md, items, zotero_by_key=zotero_by_key, companion_pairs=digest.companion_pairs
    )
    assert r_title.passed is False
    assert any("Zotero title mismatch for [ZKEY0001]" in f for f in r_title.failures)

    bad_sim_md = md.replace("(sim 0.8421)", "(sim 0.9123)", 1)
    r_sim = verify_radar_grounding(
        bad_sim_md, items, zotero_by_key=zotero_by_key, companion_pairs=digest.companion_pairs
    )
    assert r_sim.passed is False
    assert any("Zotero similarity mismatch for [ZKEY0001]" in f for f in r_sim.failures)

    ok_sim_md = md.replace("(sim 0.8421)", "(sim 0.8426)", 1)
    r_ok = verify_radar_grounding(
        ok_sim_md, items, zotero_by_key=zotero_by_key, companion_pairs=digest.companion_pairs
    )
    assert r_ok.passed is True, f"Tolerance <= 0.001 should pass: {r_ok.failures}"


def test_verifier_catches_hallucinated_number_in_layer1():
    md, digest, items, zotero_by_key = _build_valid_baseline_for_mutation()

    mutated_row_md = md.replace(
        "| 1 | [FlashStep Diffusion](https://arxiv.org/abs/2603.10001) | Paper |",
        "| 1 | [FlashStep Diffusion](https://arxiv.org/abs/2603.10001) | Paper |",
    ).replace(
        "[ZKEY0001] *Fast Diffusion Sampling with Distillation* (sim 0.8421) | Deep-Read |",
        "[ZKEY0001] *Fast Diffusion Sampling with Distillation* (sim 0.8421), 9.99x faster | Deep-Read |",
        1,
    )
    r_row = verify_radar_grounding(
        mutated_row_md, items, zotero_by_key=zotero_by_key, companion_pairs=digest.companion_pairs
    )
    assert r_row.passed is False
    assert r_row.layer1_quant_checked >= 1
    assert any("Layer 1" in f and "9.99x" in f for f in r_row.failures)

    mutated_synth_md = md.replace(
        "**Cross-Source Synthesis:**\n",
        "**Cross-Source Synthesis:**\n- Hallucinated 77.7% leap across all benchmarks.\n",
        1,
    )
    r_synth = verify_radar_grounding(
        mutated_synth_md, items, zotero_by_key=zotero_by_key, companion_pairs=digest.companion_pairs
    )
    assert r_synth.passed is False
    assert r_synth.layer1_quant_checked >= 1
    assert any("Layer 1" in f and "77.7%" in f for f in r_synth.failures)


def test_verifier_catches_unit_proximity_mismatch_and_boundary_errors():
    source_paper = Paper(
        source="arxiv",
        title="Audit Paper",
        authors=["Author A"],
        abstract=(
            "Section 10 describes dataset splits, preprocessing, hardware topology, hyperparameters, "
            "and logging details in depth. Elsewhere, baseline optimization runs for 100 steps. "
            "Table 4 shows results for method B without scaling claims."
        ),
        url="https://arxiv.org/abs/2603.90001",
        canonical_id="arxiv:2603.90001",
        score=0.90,
        lane="core",
    )

    bad_steps_md = (
        "# Daily Research Radar — 2026-12-15\n\n"
        "Screened 10 arXiv papers and 0 blog posts.\n\n"
        "## Layer 1 — Triage Table\n\n"
        "| # | Item | Type | Theme | Delta vs. Zotero [KEY] | Action |\n"
        "| --- | --- | --- | --- | --- | --- |\n"
        "| 1 | [Audit Paper](https://arxiv.org/abs/2603.90001) | Paper | Core | Runs in 10 steps. | Deep-Read |\n\n"
        "## Layer 2 — Deep-Read Cards\n\n"
        "### 1. [Audit Paper](https://arxiv.org/abs/2603.90001)\n"
        "- **Mechanism:** Converges in 10 steps on a 4B model.\n"
        "- **Verified Evidence & Caveats:** Uses 10 steps.\n"
        "- **Zotero Delta:** No close neighbor.\n"
    )

    report = verify_radar_grounding(bad_steps_md, [source_paper])
    assert report.passed is False
    assert report.layer1_quant_checked >= 1
    assert any("10 steps" in f and "±60" in f for f in report.failures)
    assert any("4B" in f and "±60" in f for f in report.failures)

    valid_paper = Paper(
        source="arxiv",
        title="Audit Paper",
        authors=["Author A"],
        abstract="Converges in 10 denoising steps using a 4B-parameter transformer.",
        url="https://arxiv.org/abs/2603.90001",
        canonical_id="arxiv:2603.90001",
        score=0.90,
        lane="core",
    )
    valid_report = verify_radar_grounding(bad_steps_md, [valid_paper])
    assert valid_report.passed is True, f"Valid proximity should pass: {valid_report.failures}"


def test_verifier_catches_unmerged_duplicate_companion_pair():
    md, digest, items, zotero_by_key = _build_valid_baseline_for_mutation()

    dup_md = md.replace(
        "**Cross-Source Synthesis:**",
        "| 9 | [Batch-Invariant Attention Kernels](https://arxiv.org/abs/2603.30001) | Paper | Systems | Duplicate | Skim |\n\n**Cross-Source Synthesis:**",
        1,
    )
    report = verify_radar_grounding(
        dup_md,
        items,
        zotero_by_key=zotero_by_key,
        companion_pairs=digest.companion_pairs,
    )
    assert report.passed is False
    assert report.companion_pairs_merged == 0
    assert any("Unmerged companion pair" in f for f in report.failures)


def test_verifier_catches_layer1_and_quiet_day_word_budget_violations():
    md, digest, items, zotero_by_key = _build_valid_baseline_for_mutation()

    filler = " ".join(["concise"] * 260)
    bloated_layer1_md = md.replace(
        "**Cross-Source Synthesis:**\n",
        f"**Cross-Source Synthesis:**\n- {filler}.\n",
        1,
    )
    r_l1 = verify_radar_grounding(
        bloated_layer1_md,
        items,
        zotero_by_key=zotero_by_key,
        companion_pairs=digest.companion_pairs,
        is_quiet_day=False,
    )
    assert r_l1.passed is False
    assert r_l1.layer1_readable_words > 300
    assert any("Layer 1 word budget exceeded" in f for f in r_l1.failures)

    r_quiet = verify_radar_grounding(
        md,
        items,
        zotero_by_key=zotero_by_key,
        companion_pairs=digest.companion_pairs,
        is_quiet_day=True,
    )
    assert r_quiet.total_readable_words > 250
    assert r_quiet.passed is False
    assert any("Quiet-day total word budget exceeded" in f for f in r_quiet.failures)


def test_build_radar_digest_malformed_json_falls_back_with_has_failures():
    ranked, zotero_by_key = _sample_ranked_digest()
    bad_json_client = _make_stub_llm_client(["Not valid JSON at all"])

    digest = build_radar_digest(
        ranked,
        openai_client=bad_json_client,
        llm_params=_llm_params(),
        date_str="2026-12-15",
    )
    assert digest.has_failures is True
    assert len(digest.all_items) == 8
    md = render_radar_markdown(digest)
    report = verify_radar_grounding(
        md, ranked.all_ranked, zotero_by_key=zotero_by_key, companion_pairs=digest.companion_pairs
    )
    assert report.passed is True, f"Malformed JSON fallback failed grounding: {report.failures}"


def test_verifier_allows_numbers_in_verified_zotero_title_and_catches_wrong_unit_and_quoted_title():
    z_num = ZoteroNeighbor(
        key="QWEN2500",
        title="Qwen 2.5 Technical Report",
        date_added="2026-01-01",
        similarity=0.8100,
    )
    paper = Paper(
        source="arxiv",
        title="Audio Denoiser",
        authors=["Author A"],
        abstract="Improves perceptual quality to PSNR 16.35 dB and SSIM 0.94 with LPIPS 0.08.",
        url="https://arxiv.org/abs/2603.91001",
        canonical_id="arxiv:2603.91001",
        score=0.88,
        lane="core",
        zotero_neighbors=[z_num],
    )
    ranked = RankedDigest(
        core_papers=[paper],
        tail_rescues=[],
        blog_posts=[],
        all_ranked=[paper],
        arxiv_score_percentiles={},
    )
    digest = build_radar_digest(ranked, date_str="2026-12-15")
    md = render_radar_markdown(digest)
    ok_report = verify_radar_grounding(md, [paper], is_quiet_day=digest.is_quiet_day)
    assert ok_report.passed is True, f"Valid Zotero title with number failed: {ok_report.failures}"

    wrong_unit_md = md.replace("16.35 dB", "16.35%")
    r_unit = verify_radar_grounding(wrong_unit_md, [paper], is_quiet_day=digest.is_quiet_day)
    assert r_unit.passed is False
    assert any("16.35%" in f for f in r_unit.failures)

    wrong_quoted_md = md.replace(
        "[QWEN2500] *Qwen 2.5 Technical Report*",
        '[QWEN2500] "Totally Different Report"',
        1,
    )
    r_quoted = verify_radar_grounding(wrong_quoted_md, [paper], is_quiet_day=digest.is_quiet_day)
    assert r_quoted.passed is False
    assert any("Zotero title mismatch for [QWEN2500]" in f for f in r_quoted.failures)


def test_verifier_catches_unmerged_companion_pair_in_layer2_cards():
    md, digest, items, zotero_by_key = _build_valid_baseline_for_mutation()

    extra_card = (
        "\n### 9. [Batch-Invariant Attention Kernels](https://arxiv.org/abs/2603.30001)\n"
        "- **Source:** arXiv | **Lane:** core | **Action:** Skim\n"
        "- **Mechanism:** Duplicate companion arXiv card.\n"
        "- **Verified Evidence & Caveats:** Overhead stays under 4.5%.\n"
        "- **Zotero Delta:** [ZKEY0002] *KV-Cache Quantization at Scale* (sim 0.7912)\n"
    )
    dup_layer2_md = md.replace("\n## Quick Radar", f"{extra_card}\n## Quick Radar", 1)
    report = verify_radar_grounding(
        dup_layer2_md,
        items,
        zotero_by_key=zotero_by_key,
        companion_pairs=digest.companion_pairs,
    )
    assert report.passed is False
    assert any("Unmerged companion pair" in f for f in report.failures)


def test_long_titles_stay_within_layer1_and_quiet_day_word_budgets():
    papers = []
    for i in range(1, 9):
        z = ZoteroNeighbor(
            key=f"ZKEY100{i}",
            title=f"Scaling Efficient Transformer Inference with Adaptive Sub-Bit Compression Part {i}",
            date_added="2026-01-10",
            similarity=0.80 + i * 0.01,
        )
        papers.append(
            Paper(
                source="arxiv" if i <= 6 else "blog",
                item_kind="paper" if i <= 6 else "blog",
                source_name="Thinking Machines Lab" if i == 7 else ("vLLM Blog" if i == 8 else None),
                trust_tier=1 if i == 7 else (2 if i == 8 else None),
                title=f"Adaptive Multi-Scale Quantized Attention Kernels for Ultra-Long Context Serving Systems Study {i}",
                authors=["Alice Chen"],
                abstract="Adaptive quantized kernels achieve 6.70x speedup in 10 steps on a 4B model with 86.8% accuracy.",
                url=f"https://arxiv.org/abs/2603.1100{i}" if i <= 6 else f"https://blog.example.com/p-{i}",
                pdf_url=f"https://arxiv.org/pdf/2603.1100{i}" if i <= 6 else None,
                score=0.95 - i * 0.02,
                lane="core" if i <= 4 else ("tail_rescue" if i <= 6 else "blog"),
                zotero_neighbors=[z],
            )
        )
    ranked = RankedDigest(
        core_papers=papers[:4],
        tail_rescues=papers[4:6],
        blog_posts=papers[6:],
        all_ranked=papers,
        arxiv_score_percentiles={},
    )
    digest = build_radar_digest(ranked, date_str="2026-12-15")
    md = render_radar_markdown(digest)
    rep = verify_radar_grounding(md, papers)
    assert rep.passed is True, f"8-item long-title budget failed: {rep.failures}"
    assert rep.layer1_readable_words <= 300

    quiet_ranked = RankedDigest(
        core_papers=[papers[0]],
        tail_rescues=[],
        blog_posts=[papers[6]],
        all_ranked=[papers[0], papers[6]],
        arxiv_score_percentiles={},
    )
    q_digest = build_radar_digest(quiet_ranked, date_str="2026-12-15")
    q_md = render_radar_markdown(q_digest)
    q_rep = verify_radar_grounding(q_md, [papers[0], papers[6]], is_quiet_day=True)
    assert q_rep.passed is True, f"Quiet-day long-title budget failed: {q_rep.failures}"
    assert q_rep.total_readable_words <= 250


def test_verifier_hardening_regressions():
    z_long = ZoteroNeighbor(
        key="ZKEY9999",
        title=" ".join([f"Word{i}" for i in range(1, 25)]),
        date_added="2026-01-01",
        similarity=0.8123,
    )
    p1 = Paper(
        source="arxiv",
        title="CanoST: Learning Canonical Generative States for Continuous Space-Time Video Super-Resolution",
        authors=["Alice"],
        abstract=(
            "Continuous video super-resolution achieves 11.9% LPIPS reduction. "
            "Code is at https://github.com/example/canost."
        ),
        tldr="Hallucinated 42% speedup only in LLM TLDR.",
        url="https://arxiv.org/abs/2612.21557",
        pdf_url="https://arxiv.org/pdf/2612.21557",
        canonical_id="arxiv:2612.21557",
        score=5.1,
        lane="core",
        zotero_neighbors=[z_long],
    )
    p2 = Paper(
        source="arxiv",
        title="DIFF-AE: Filling the Detail Gap in Visual Tokenizers with Diffusion Decoding",
        authors=["Bob"],
        abstract="Visual tokenizer saves 2,033 GB cache across 8 GPUs.",
        url="https://arxiv.org/abs/2612.20848",
        pdf_url="https://arxiv.org/pdf/2612.20848",
        canonical_id="arxiv:2612.20848",
        score=5.0,
        lane="core",
        zotero_neighbors=[z_long],
    )
    p3 = Paper(
        source="arxiv",
        title="FaithfulEdit: Training-free Source-to-Target Image Editing via Schrodinger Bridge",
        authors=["Carol"],
        abstract="Training-free diffusion image editing preserves structure at 15% lower cost.",
        url="https://arxiv.org/abs/2612.20373",
        pdf_url="https://arxiv.org/pdf/2612.20373",
        canonical_id="arxiv:2612.20373",
        score=4.9,
        lane="core",
        zotero_neighbors=[z_long],
    )
    ranked = RankedDigest(
        core_papers=[p1, p2, p3],
        tail_rescues=[],
        blog_posts=[],
        all_ranked=[p1, p2, p3],
        arxiv_score_percentiles={},
    )
    digest = build_radar_digest(ranked, date_str="2026-12-15")
    themes = {item.title.split(":")[0]: item.theme for item in digest.all_items}
    assert themes["CanoST"] in ("Vision & Restoration", "Generative & Flow")
    assert themes["DIFF-AE"] in ("Vision & Restoration", "Generative & Flow")
    assert themes["FaithfulEdit"] in ("Vision & Restoration", "Generative & Flow")

    md = render_radar_markdown(digest)
    zot_map = {z_long.key: {"title": z_long.title}}
    ok_rep = verify_radar_grounding(md, [p1, p2, p3], zotero_by_key=zot_map)
    assert ok_rep.passed is True, f"Expected pass, got: {ok_rep.failures}"
    assert ok_rep.layer1_readable_words <= 300

    tldr_md = md.replace("11.9% LPIPS reduction", "42% speedup")
    tldr_rep = verify_radar_grounding(tldr_md, [p1, p2, p3], zotero_by_key=zot_map)
    assert tldr_rep.passed is False

    launder_md = md.replace(
        "**Cross-Source Synthesis:**",
        "**Cross-Source Synthesis:**\n- #1 CanoST saves 2,033 GB cache.",
    )
    launder_rep = verify_radar_grounding(launder_md, [p1, p2, p3], zotero_by_key=zot_map)
    assert launder_rep.passed is False

    footer_md = md + "\n\nPostscript: achieves 9.81x speedup in 32 steps.\n"
    footer_rep = verify_radar_grounding(footer_md, [p1, p2, p3], zotero_by_key=zot_map)
    assert footer_rep.passed is False

