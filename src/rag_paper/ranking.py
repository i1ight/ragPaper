"""Per-corpus lookup keys and section weights shared by both retrieval channels."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict

from rag_paper.arxiv import arxiv_metadata, parse_arxiv
from rag_paper.catalog import normalize_id

_SECTION = re.compile(
    r"^[ \t]*(?:\d+(?:\.\d+)*[.)]?[ \t]+)?"
    r"(?:(references|bibliography|参考文献)|(?:appendix|appendices|supplementary material|附录)\b[^\n]*)"
    r"[ \t:：]*$",
    re.I | re.M,
)
_CITATION = re.compile(r"^[ \t]*(?:\[\d+\]|\d+\.\s+[A-Z][a-z]+,)", re.M)
_ABSTRACT = re.compile(r"(?im)^\s*(?:abstract\b|摘要)")


def title_key(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"\w+", text))


def query_key(query):
    value = normalize_id(query)
    if value.startswith("10.") and "/" in value:
        return "doi", value
    arxiv = parse_arxiv(query)
    if arxiv:
        return "arxiv", "".join(arxiv)
    return "title", title_key(query)


class PaperRanking:
    def __init__(self, ids, documents, metadatas):
        self.lookup = defaultdict(list)
        self.weights = {}
        by_file = defaultdict(list)
        for i, meta in enumerate(metadatas):
            key = meta.get("source_path") or meta.get("paper_id") or meta.get("file_name") or ids[i]
            by_file[key].append(i)
        for indices in by_file.values():
            indices.sort(
                key=lambda i: (
                    metadatas[i].get("chunk_type") == "abstract",
                    metadatas[i].get("chunk_index", 0) or 0,
                )
            )
            first = indices[0]
            meta = metadatas[first]
            title = title_key(meta.get("title") or "")
            if title:
                self.lookup["title", title].append(first)
            doi = normalize_id(meta.get("doi") or "")
            if doi:
                self.lookup["doi", doi].append(first)
            arxiv = parse_arxiv(meta.get("arxiv_id") or "") or parse_arxiv(doi)
            if not arxiv:
                # Older indexes can still contain a stamp in their opening text.
                stamp = arxiv_metadata("", documents[first].split("[Page 2]", 1)[0])
                arxiv = parse_arxiv(stamp.get("arxiv_id", "") + stamp.get("arxiv_version", ""))
            if arxiv:
                self.lookup["arxiv", arxiv[0]].append(first)
                version = arxiv[1] or meta.get("arxiv_version")
                if version:
                    self.lookup["arxiv", arxiv[0] + version.lower()].append(first)

            references = False
            for i in indices:
                text = documents[i]
                m = metadatas[i]
                if m.get("chunk_type") == "abstract":
                    self.weights[ids[i]] = 1.15
                    continue
                for heading in _SECTION.finditer(text):
                    references = bool(heading[1])
                if (
                    references
                    or m.get("chunk_type") == "references"
                    or len(_CITATION.findall(text)) >= 3
                ):
                    self.weights[ids[i]] = 0.45
                elif (
                    m.get("chunk_index") == 0 or m.get("page_start") == 1 or _ABSTRACT.search(text)
                ):
                    self.weights[ids[i]] = 1.15
