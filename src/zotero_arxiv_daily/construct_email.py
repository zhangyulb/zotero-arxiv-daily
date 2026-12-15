import html as html_lib
import math
import re

from .protocol import Paper
from .summary import RadarDigest, RadarItem


framework = """
<!DOCTYPE HTML>
<html>
<head>
  <style>
    .star-wrapper {
      font-size: 1.3em; /* 调整星星大小 */
      line-height: 1; /* 确保垂直对齐 */
      display: inline-flex;
      align-items: center; /* 保持对齐 */
    }
    .half-star {
      display: inline-block;
      width: 0.5em; /* 半颗星的宽度 */
      overflow: hidden;
      white-space: nowrap;
      vertical-align: middle;
    }
    .full-star {
      vertical-align: middle;
    }
  </style>
</head>
<body>

<div>
    __CONTENT__
</div>

<br><br>
<div>
To unsubscribe, remove your email in your Github Action setting.
</div>

</body>
</html>
"""

def get_empty_html():
  block_template = """
  <table border="0" cellpadding="0" cellspacing="0" width="100%" style="font-family: Arial, sans-serif; border: 1px solid #ddd; border-radius: 8px; padding: 16px; background-color: #f9f9f9;">
  <tr>
    <td style="font-size: 20px; font-weight: bold; color: #333;">
        No Papers Today. Take a Rest!
    </td>
  </tr>
  </table>
  """
  return block_template

def get_block_html(
    title: str,
    authors: str,
    rate: str | float,
    tldr: str | None,
    pdf_url: str | None,
    affiliations: str | None = None,
) -> str:
    block_template = """
    <table border="0" cellpadding="0" cellspacing="0" width="100%" style="font-family: Arial, sans-serif; border: 1px solid #ddd; border-radius: 8px; padding: 16px; background-color: #f9f9f9;">
    <tr>
        <td style="font-size: 20px; font-weight: bold; color: #333;">
            {title}
        </td>
    </tr>
    <tr>
        <td style="font-size: 14px; color: #666; padding: 8px 0;">
            {authors}
            <br>
            <i>{affiliations}</i>
        </td>
    </tr>
    <tr>
        <td style="font-size: 14px; color: #333; padding: 8px 0;">
            <strong>Relevance:</strong> {rate}
        </td>
    </tr>
    <tr>
        <td style="font-size: 14px; color: #333; padding: 8px 0;">
            <strong>TLDR:</strong> {tldr}
        </td>
    </tr>

    <tr>
        <td style="padding: 8px 0;">
            <a href="{pdf_url}" style="display: inline-block; text-decoration: none; font-size: 14px; font-weight: bold; color: #fff; background-color: #d9534f; padding: 8px 16px; border-radius: 4px;">PDF</a>
        </td>
    </tr>
</table>
"""
    return block_template.format(title=title, authors=authors,rate=rate, tldr=tldr, pdf_url=pdf_url, affiliations=affiliations)

def get_stars(score:float):
    full_star = '<span class="full-star">⭐</span>'
    half_star = '<span class="half-star">⭐</span>'
    low = 6
    high = 8
    if score <= low:
        return ''
    elif score >= high:
        return full_star * 5
    else:
        interval = (high-low) / 10
        star_num = math.ceil((score-low) / interval)
        full_star_num = int(star_num/2)
        half_star_num = star_num - full_star_num * 2
        return '<div class="star-wrapper">'+full_star * full_star_num + half_star * half_star_num + '</div>'


def render_email(papers: list[Paper] | RadarDigest) -> str:
    if isinstance(papers, RadarDigest):
        return render_radar_email(papers)
    parts = []
    if len(papers) == 0 :
        return framework.replace('__CONTENT__', get_empty_html())
    
    for p in papers:
        #rate = get_stars(p.score)
        rate = round(p.score, 1) if p.score is not None else 'Unknown'
        author_list = [a for a in p.authors]
        num_authors = len(author_list)
        if num_authors <= 5:
            authors = ', '.join(author_list)
        else:
            authors = ', '.join(author_list[:3] + ['...'] + author_list[-2:])
        if p.affiliations is not None:
            affiliations = p.affiliations[:5]
            affiliations = ', '.join(affiliations)
            if len(p.affiliations) > 5:
                affiliations += ', ...'
        else:
            affiliations = 'Unknown Affiliation'
        parts.append(get_block_html(p.title, authors, rate, p.tldr, p.pdf_url, affiliations))

    content = '<br>' + '</br><br>'.join(parts) + '</br>'
    return framework.replace('__CONTENT__', content)


_SYSTEM_FONT_STACK = (
    "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
)

_ACTION_BADGE_STYLES: dict[str, tuple[str, str]] = {
    "Deep-Read": ("#1d4ed8", "#dbeafe"),
    "Save-to-Inbox": ("#047857", "#d1fae5"),
    "Skim": ("#475569", "#f1f5f9"),
}

_INLINE_ITALIC_RE = re.compile(r"\*([^*\n]+)\*")
_INLINE_ZOTERO_KEY_RE = re.compile(r"(\[[A-Z0-9]{4,16}\])")


def _esc(text: str | None) -> str:
    return html_lib.escape(str(text or ""), quote=True)


def _safe_href(url: str | None) -> str:
    raw = (url or "").strip()
    if raw.lower().startswith(("http://", "https://")):
        return html_lib.escape(raw, quote=True)
    return "#"


def _format_inline_rich_text(text: str | None) -> str:
    escaped = _esc(text)
    escaped = _INLINE_ITALIC_RE.sub(r"<em>\1</em>", escaped)
    escaped = _INLINE_ZOTERO_KEY_RE.sub(
        r'<code style="background-color:#f1f5f9;color:#0f172a;padding:1px 4px;border-radius:3px;font-size:12px;">\1</code>',
        escaped,
    )
    return escaped


def _format_authors_short(authors: list[str]) -> str:
    if len(authors) <= 5:
        return ", ".join(authors)
    return ", ".join(authors[:3] + ["..."] + authors[-2:])


def _format_affiliations_short(affiliations: list[str] | None) -> str:
    if not affiliations:
        return ""
    shown = ", ".join(affiliations[:5])
    if len(affiliations) > 5:
        shown += ", ..."
    return shown


def _radar_type_badge(item: RadarItem) -> str:
    if item.item_kind == "companion_pair":
        label, fg, bg = "Companion", "#7c2d12", "#ffedd5"
    elif item.item_kind == "blog":
        label, fg, bg = "Blog", "#6d28d9", "#ede9fe"
    else:
        label, fg, bg = "Paper", "#0f766e", "#ccfbf1"
    return (
        f'<span style="display:inline-block;padding:2px 7px;border-radius:999px;'
        f'font-size:11px;font-weight:600;color:{fg};background-color:{bg};white-space:nowrap;">'
        f"{_esc(label)}</span>"
    )


def _radar_action_badge(action: str) -> str:
    fg, bg = _ACTION_BADGE_STYLES.get(action, ("#334155", "#f1f5f9"))
    return (
        f'<span style="display:inline-block;padding:3px 9px;border-radius:999px;'
        f'font-size:11px;font-weight:700;color:{fg};background-color:{bg};white-space:nowrap;">'
        f"{_esc(action)}</span>"
    )


def _render_radar_deep_card(item: RadarItem) -> str:
    title_html = (
        f'<a href="{_safe_href(item.url)}" style="color:#0f172a;text-decoration:none;font-weight:700;">'
        f"{item.index}. {_esc(item.title)}</a>"
    )
    badges = [
        f'<span style="display:inline-block;padding:2px 8px;border-radius:4px;font-size:11px;'
        f'font-weight:600;color:#334155;background-color:#e2e8f0;">{_esc(item.source_label)}</span>',
        _radar_type_badge(item),
        _radar_action_badge(item.action),
    ]
    if item.theme:
        badges.append(
            f'<span style="display:inline-block;padding:2px 8px;border-radius:4px;font-size:11px;'
            f'color:#475569;background-color:#f1f5f9;">{_esc(item.theme)}</span>'
        )

    meta_bits: list[str] = []
    if item.authors:
        meta_bits.append(_esc(_format_authors_short(item.authors)))
    affil_str = _format_affiliations_short(item.affiliations)
    if affil_str:
        meta_bits.append(f"<i>{_esc(affil_str)}</i>")
    if item.published:
        meta_bits.append(_esc(item.published))
    meta_row = (
        f'<tr><td style="font-size:12px;color:#64748b;padding:4px 0 8px 0;">{" &middot; ".join(meta_bits)}</td></tr>'
        if meta_bits
        else ""
    )

    primary_btn_label = "Open Article" if item.item_kind in ("blog", "companion_pair") else "Open Paper"
    links_html = [
        f'<a href="{_safe_href(item.url)}" style="display:inline-block;text-decoration:none;font-size:12px;'
        f'font-weight:600;color:#ffffff;background-color:#1e293b;padding:6px 12px;border-radius:4px;margin-right:6px;">'
        f"{primary_btn_label}</a>"
    ]
    if item.companion_url:
        comp_label = f"Companion arXiv:{item.companion_arxiv_id}" if item.companion_arxiv_id else "Companion arXiv"
        links_html.append(
            f'<a href="{_safe_href(item.companion_url)}" style="display:inline-block;text-decoration:none;font-size:12px;'
            f'font-weight:600;color:#1d4ed8;background-color:#dbeafe;padding:6px 12px;border-radius:4px;margin-right:6px;">'
            f"{_esc(comp_label)}</a>"
        )
    if item.pdf_url:
        links_html.append(
            f'<a href="{_safe_href(item.pdf_url)}" style="display:inline-block;text-decoration:none;font-size:12px;'
            f'font-weight:600;color:#ffffff;background-color:#dc2626;padding:6px 12px;border-radius:4px;">PDF</a>'
        )

    return (
        f'<table border="0" cellpadding="0" cellspacing="0" width="100%" '
        f'style="font-family:{_SYSTEM_FONT_STACK};border:1px solid #e2e8f0;border-radius:8px;'
        f'background-color:#ffffff;margin-bottom:14px;padding:16px;">'
        f'<tr><td style="font-size:17px;line-height:1.35;color:#0f172a;padding-bottom:6px;">{title_html}</td></tr>'
        f'<tr><td style="padding:2px 0 6px 0;">{" ".join(badges)}</td></tr>'
        f"{meta_row}"
        f'<tr><td style="font-size:14px;line-height:1.5;color:#1e293b;padding:5px 0;">'
        f'<strong>Mechanism:</strong> {_format_inline_rich_text(item.mechanism)}</td></tr>'
        f'<tr><td style="font-size:14px;line-height:1.5;color:#1e293b;padding:5px 0;">'
        f'<strong>Verified Evidence &amp; Caveats:</strong> {_format_inline_rich_text(item.evidence_and_caveats)}</td></tr>'
        f'<tr><td style="font-size:14px;line-height:1.5;color:#1e293b;padding:5px 0;">'
        f'<strong>Zotero Delta:</strong> {_format_inline_rich_text(item.zotero_delta)}</td></tr>'
        f'<tr><td style="padding-top:10px;">{"".join(links_html)}</td></tr>'
        f"</table>"
    )


def render_radar_email(digest: RadarDigest) -> str:
    """Render a Prototype C RadarDigest as email-client-safe inline-CSS HTML."""
    if not digest.all_items:
        return framework.replace("__CONTENT__", get_empty_html())

    quiet_badge = (
        '<span style="display:inline-block;margin-left:8px;padding:3px 9px;border-radius:999px;'
        'font-size:12px;font-weight:700;color:#92400e;background-color:#fef3c7;vertical-align:middle;">'
        "Quiet Day</span>"
        if digest.is_quiet_day
        else ""
    )
    heading_text = (
        f"Daily Research Brief &mdash; {_esc(digest.date)}"
        if digest.is_quiet_day
        else f"Daily Research Radar &mdash; {_esc(digest.date)}"
    )

    triage_rows: list[str] = []
    for item in digest.all_items:
        comp_link = ""
        if item.companion_url:
            comp_label = f"arXiv:{item.companion_arxiv_id}" if item.companion_arxiv_id else "arXiv"
            comp_link = (
                f' <a href="{_safe_href(item.companion_url)}" '
                f'style="color:#1d4ed8;text-decoration:none;font-size:12px;">({_esc(comp_label)})</a>'
            )
        triage_rows.append(
            "<tr>"
            f'<td style="padding:8px 6px;border-bottom:1px solid #e2e8f0;font-size:13px;font-weight:700;color:#475569;vertical-align:top;">{item.index}</td>'
            f'<td style="padding:8px 6px;border-bottom:1px solid #e2e8f0;font-size:13px;line-height:1.4;vertical-align:top;">'
            f'<a href="{_safe_href(item.url)}" style="color:#0f172a;font-weight:600;text-decoration:none;">{_esc(item.title)}</a>{comp_link}</td>'
            f'<td style="padding:8px 6px;border-bottom:1px solid #e2e8f0;vertical-align:top;">{_radar_type_badge(item)}</td>'
            f'<td style="padding:8px 6px;border-bottom:1px solid #e2e8f0;font-size:12px;color:#334155;vertical-align:top;">{_esc(item.theme)}</td>'
            f'<td style="padding:8px 6px;border-bottom:1px solid #e2e8f0;font-size:12px;color:#334155;line-height:1.4;vertical-align:top;">{_format_inline_rich_text(item.zotero_delta)}</td>'
            f'<td style="padding:8px 6px;border-bottom:1px solid #e2e8f0;vertical-align:top;">{_radar_action_badge(item.action)}</td>'
            "</tr>"
        )

    synthesis_html = ""
    if digest.synthesis_bullets:
        bullet_items = "".join(
            f'<li style="margin-bottom:6px;font-size:13px;line-height:1.5;color:#1e293b;">'
            f"{_format_inline_rich_text(b)}</li>"
            for b in digest.synthesis_bullets[:3]
        )
        synthesis_html = (
            '<div style="background-color:#f8fafc;border-left:4px solid #2563eb;border-radius:4px;'
            'padding:12px 16px;margin:16px 0 22px 0;">'
            '<div style="font-size:13px;font-weight:700;color:#1e3a8a;margin-bottom:6px;">Cross-Source Synthesis</div>'
            f'<ul style="margin:0;padding-left:18px;">{bullet_items}</ul>'
            "</div>"
        )

    deep_section_html = ""
    if digest.deep_cards:
        cards_joined = "".join(_render_radar_deep_card(item) for item in digest.deep_cards)
        deep_section_html = (
            '<h2 style="font-size:16px;font-weight:700;color:#0f172a;margin:20px 0 12px 0;'
            'border-bottom:2px solid #e2e8f0;padding-bottom:6px;">Layer 2 &mdash; Deep-Read Cards</h2>'
            f"{cards_joined}"
        )

    quick_section_html = ""
    if digest.quick_radar:
        quick_items: list[str] = []
        for item in digest.quick_radar:
            comp_link = ""
            if item.companion_url:
                comp_label = f"arXiv:{item.companion_arxiv_id}" if item.companion_arxiv_id else "arXiv"
                comp_link = (
                    f' <a href="{_safe_href(item.companion_url)}" '
                    f'style="color:#1d4ed8;text-decoration:none;font-size:12px;">({_esc(comp_label)})</a>'
                )
            quick_items.append(
                f'<li style="margin-bottom:10px;font-size:13px;line-height:1.5;color:#1e293b;">'
                f'<strong>{item.index}. <a href="{_safe_href(item.url)}" style="color:#0f172a;text-decoration:none;">'
                f"{_esc(item.title)}</a></strong>{comp_link} "
                f'{_radar_type_badge(item)} {_radar_action_badge(item.action)} '
                f'<span style="color:#64748b;font-size:12px;">({_esc(item.source_label)} &middot; {_esc(item.theme)})</span>: '
                f"{_format_inline_rich_text(item.one_line_summary)} "
                f'<span style="color:#475569;">{_format_inline_rich_text(item.zotero_delta)}</span>'
                "</li>"
            )
        quick_section_html = (
            '<h2 style="font-size:16px;font-weight:700;color:#0f172a;margin:22px 0 10px 0;'
            'border-bottom:2px solid #e2e8f0;padding-bottom:6px;">Quick Radar</h2>'
            '<div style="background-color:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:14px 16px;">'
            f'<ul style="margin:0;padding-left:18px;">{"".join(quick_items)}</ul>'
            "</div>"
        )

    body = (
        f'<div style="font-family:{_SYSTEM_FONT_STACK};max-width:760px;margin:0 auto;color:#0f172a;">'
        '<div style="background-color:#0f172a;color:#ffffff;border-radius:8px;padding:18px 20px;margin-bottom:18px;">'
        f'<div style="font-size:20px;font-weight:700;line-height:1.3;">{heading_text}{quiet_badge}</div>'
        f'<div style="font-size:13px;color:#cbd5e1;margin-top:6px;">'
        f"Screened {digest.total_arxiv_screened} arXiv papers and {digest.total_blogs_screened} blog posts "
        f"&middot; {len(digest.all_items)} surfaced</div>"
        "</div>"
        '<h2 style="font-size:16px;font-weight:700;color:#0f172a;margin:0 0 10px 0;'
        'border-bottom:2px solid #e2e8f0;padding-bottom:6px;">Layer 1 &mdash; Triage Table</h2>'
        '<table border="0" cellpadding="0" cellspacing="0" width="100%" '
        'style="border-collapse:collapse;border:1px solid #e2e8f0;border-radius:8px;background-color:#ffffff;">'
        '<thead><tr style="background-color:#f8fafc;">'
        '<th align="left" style="padding:8px 6px;border-bottom:2px solid #e2e8f0;font-size:12px;color:#475569;">#</th>'
        '<th align="left" style="padding:8px 6px;border-bottom:2px solid #e2e8f0;font-size:12px;color:#475569;">Item</th>'
        '<th align="left" style="padding:8px 6px;border-bottom:2px solid #e2e8f0;font-size:12px;color:#475569;">Type</th>'
        '<th align="left" style="padding:8px 6px;border-bottom:2px solid #e2e8f0;font-size:12px;color:#475569;">Theme</th>'
        '<th align="left" style="padding:8px 6px;border-bottom:2px solid #e2e8f0;font-size:12px;color:#475569;">Zotero Delta</th>'
        '<th align="left" style="padding:8px 6px;border-bottom:2px solid #e2e8f0;font-size:12px;color:#475569;">Action</th>'
        "</tr></thead>"
        f'<tbody>{"".join(triage_rows)}</tbody>'
        "</table>"
        f"{synthesis_html}"
        f"{deep_section_html}"
        f"{quick_section_html}"
        '<div style="margin-top:20px;padding:12px 14px;background-color:#f1f5f9;border-radius:6px;font-size:12px;color:#475569;">'
        "Reply with item numbers to save to Zotero <code>Inbox/Daily-Digest</code>, e.g. <code>1, 2, 4</code>, <code>all</code>, or <code>none</code>."
        "</div>"
        "</div>"
    )
    return (
        "<!DOCTYPE HTML>\n"
        "<html>\n"
        '<head><meta charset="utf-8"></head>\n'
        f'<body style="margin:0;padding:16px;background-color:#f8fafc;font-family:{_SYSTEM_FONT_STACK};">\n'
        f"{body}\n"
        '<div style="max-width:760px;margin:16px auto 0 auto;font-size:12px;color:#94a3b8;">'
        "To unsubscribe, remove your email in your Github Action setting."
        "</div>\n"
        "</body>\n"
        "</html>\n"
    )
