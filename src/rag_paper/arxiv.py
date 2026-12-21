"""Local arXiv metadata from identifiers and first-page stamps."""

import re

_ID = r"(?:[0-9]{2}(?:0[1-9]|1[0-2])\.[0-9]{4,5}|[a-z][a-z.\-]+/[0-9]{2}(?:0[1-9]|1[0-2])[0-9]{3})"
_IDENTIFIER = re.compile(
    rf"(?:arxiv:\s*|https?://(?:www\.)?arxiv\.org/(?:abs|pdf)/|10\.48550/arxiv\.)?"
    rf"(?P<base>{_ID})(?P<version>v[1-9]\d*)?(?:\.pdf)?",
    re.I,
)
_STAMP = re.compile(
    rf"^\s*arxiv:[ \t]*({_ID}(?:v[1-9]\d*)?)(?:[ \t]+\[([\w.\-]+)\])?"
    r"(?:[ \t]+\d{1,2}[ \t]+[a-z]{3,9}[ \t]+\d{4})?[ \t]*$",
    re.I | re.M,
)


def parse_arxiv(value: str) -> tuple[str, str] | None:
    match = _IDENTIFIER.fullmatch(value.strip())
    if not match:
        return None
    return match["base"].lower(), (match["version"] or "").lower()


def arxiv_metadata(stem: str, first: str, existing: str = "") -> dict:
    stamp = _STAMP.search(first)
    stamped = parse_arxiv(stamp[1]) if stamp else None
    filename = parse_arxiv(stem)
    parsed = parse_arxiv(existing) if existing else stamped or filename
    if not parsed:
        return {}
    base, version = parsed
    # The identifier encodes the first submission, even on a later revision.
    yy = int(base.split("/")[-1][:2])
    result = {"arxiv_id": base, "preprint_year": (1900 if yy >= 91 else 2000) + yy}
    if stamp and stamped and stamped[0] == base:
        version = version or stamped[1]
        if stamp[2]:
            result["arxiv_category"] = stamp[2]
    if not version and filename and filename[0] == base:
        version = filename[1]
    if version:
        result["arxiv_version"] = version
    return result
