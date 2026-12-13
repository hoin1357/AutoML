"""Optional, consent-bound literature hints for the first ontology proposal."""

import hashlib
import html
import json
import re
from urllib.parse import urlencode

from harness.broker.injection_guard import InjectionBlocked, validate_output

from ._public_http import fetch_pinned_https
from .enrichment import _alias, _denied_url, _rejection_names


_MAX_BYTES = 128 * 1024
_BLOCKED = re.compile(
    r"kaggle|github|benchmark|holdout|leaderboard|winning solution|competition solution|"
    r"캐글|벤치마크|홀드아웃|리더보드|우승|정답", re.IGNORECASE,
)


def validate_domain_topic(value: str) -> str:
    """Only accept a public topic entered explicitly by the operator."""
    topic = " ".join(value.split()) if isinstance(value, str) else ""
    if (not 2 <= len(topic) <= 90 or not re.fullmatch(r"[A-Za-z가-힣]+(?:[ -][A-Za-z가-힣]+)*", topic)
            or _BLOCKED.search(topic.replace("-", " "))):
        raise ValueError("Use a public domain topic (2–90 English or Korean letters, spaces and hyphens).")
    try:
        validate_output({"topic": topic}, "")
    except InjectionBlocked:
        raise ValueError("Enter only a public subject, without instructions or private information.") from None
    return topic


def _excerpt(value, limit):
    if not isinstance(value, str):
        return ""
    text = re.sub(r"<[^<>]*>", " ", html.unescape(value))
    return "".join(char for char in " ".join(text.split())[:limit] if char.isprintable())


def _papers(raw):
    document = json.loads(raw)
    if not isinstance(document, dict) or not isinstance(document.get("message"), dict):
        raise ValueError("Invalid literature response.")
    items = document["message"].get("items")
    if not isinstance(items, list):
        raise ValueError("Invalid literature results.")
    papers, seen = [], set()
    for item in items[:3]:
        if not isinstance(item, dict):
            continue
        doi, titles = item.get("DOI"), item.get("title")
        if (not isinstance(doi, str) or not re.fullmatch(r"10\.[0-9]{4,9}/[-._;()/:A-Za-z0-9]{1,180}", doi)
                or doi.casefold() in seen or not isinstance(titles, list) or not titles):
            continue
        title, excerpt = _excerpt(titles[0], 180), _excerpt(item.get("abstract"), 450)
        if not title or _BLOCKED.search(f"{title} {excerpt}"):
            continue
        paper = {"id": f"paper-{len(papers) + 1}", "doi": doi, "title": title, "abstract_excerpt": excerpt}
        try:
            validate_output(paper, "")
        except InjectionBlocked:
            continue
        papers.append(paper)
        seen.add(doi.casefold())
    return papers


def lookup_literature(topic, *, approved, agreement, offline, options):
    """Use a single fixed endpoint. Never derive a query from the card, profile or model."""
    topic = validate_domain_topic(topic)
    report = {"source": "crossref", "topic": topic, "papers": []}
    if offline:
        return {**report, "status": "offline"}
    if "crossref" not in approved:
        return {**report, "status": "not_approved"}
    url = "https://api.crossref.org/works?" + urlencode({
        "query.bibliographic": topic, "rows": 3, "select": "DOI,title,abstract",
    })
    denied = {_alias(name) for name in _rejection_names(agreement) | _rejection_names(options)}
    if "crossref" in denied or _denied_url(url, denied):
        return {**report, "status": "rejected"}
    fetcher = options.get("fetcher")
    try:
        raw = fetcher(url) if fetcher is not None else fetch_pinned_https(url, timeout=7, max_bytes=_MAX_BYTES)
        if not isinstance(raw, bytes) or len(raw) > _MAX_BYTES:
            raise ValueError("Invalid literature response size.")
        report["response_sha256"] = hashlib.sha256(raw).hexdigest()
        papers = _papers(raw)
    except (OSError, ValueError, RecursionError):
        return {**report, "status": "unavailable"}
    return {**report, "papers": papers, "status": "available" if papers else "empty"}
