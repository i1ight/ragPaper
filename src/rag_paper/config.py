from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator

MetadataProviderName = Literal["crossref", "openalex"]


class OllamaConfig(BaseModel):
    base_url: str = "http://127.0.0.1:11434"
    model: str = "qwen3-embedding:4b"
    timeout_seconds: int = 120


class OpenAIEmbeddingConfig(BaseModel):
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    model: str = "text-embedding-3-large"


class EmbeddingConfig(BaseModel):
    provider: Literal["ollama", "openai"] = "ollama"
    dimension: int | None = 2560
    openai: OpenAIEmbeddingConfig = Field(default_factory=OpenAIEmbeddingConfig)


class PaperRootConfig(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    root_path: list[str] = Field(
        default_factory=lambda: ["./papers"],
        validation_alias=AliasChoices("root_path", "pdf_dir", "path"),
        serialization_alias="root_path",
    )
    skip_marker_file: str = ""
    tags: list[str] = Field(default_factory=list)

    @field_validator("root_path", mode="before")
    @classmethod
    def normalize_root_path(cls, value: object) -> object:
        if isinstance(value, Path):
            return [str(value)]
        if isinstance(value, str):
            return [value]
        if isinstance(value, list):
            return [str(item) if isinstance(item, Path) else item for item in value]
        return value

    @property
    def root_paths(self) -> list[str]:
        return self.root_path


class ChromaConfig(BaseModel):
    persist_dir: str = "./rag_paper_data/chroma_db"
    collection: str = "papers"


class IndexingConfig(BaseModel):
    chunk_size: int = 1200
    chunk_overlap: int = 180
    metadata_path: str = "./rag_paper_data/paper_metadata.json"
    assume_yes: bool = False
    max_files: int | None = Field(default=None, ge=0)
    failed_path: str = "./rag_paper_data/logs/index_failed.jsonl"
    status_path: str = ""


class MetadataEnrichmentConfig(BaseModel):
    enabled: bool = True
    provider: MetadataProviderName = "crossref"
    providers: list[MetadataProviderName] = Field(default_factory=lambda: ["crossref", "openalex"])
    timing: Literal["per_file", "after_index", "manual"] = "per_file"
    base_url: str = "https://api.crossref.org"
    openalex_base_url: str = "https://api.openalex.org"
    user_agent: str = "rag-paper/0.1 (mailto:your-email@example.com)"
    mailto: str = ""
    openalex_email: str = ""
    timeout_seconds: int = 20
    requests_per_second: float = Field(default=1.0, gt=0)
    http_proxy: str = ""
    https_proxy: str = ""
    socks5_proxy: str = ""
    min_title_score: float = Field(default=3.0, ge=0)
    min_openalex_score: float = Field(default=0.5, ge=0)
    min_title_similarity: float = Field(default=0.6, ge=0, le=1)
    min_title_similarity_high: float = Field(default=0.85, ge=0, le=1)
    max_query_chars: int = Field(default=300, gt=0)
    cache_path: str = "./rag_paper_data/cache/metadata_enrichment.sqlite3"
    review_path: str = ""

    @model_validator(mode="before")
    @classmethod
    def migrate_legacy_provider(cls, value: object) -> object:
        if isinstance(value, dict) and "provider" in value and "providers" not in value:
            migrated = dict(value)
            provider = migrated.get("provider")
            if provider == "openalex":
                migrated["providers"] = ["openalex", "crossref"]
            elif provider == "crossref":
                migrated["providers"] = ["crossref", "openalex"]
            return migrated
        return value

    @field_validator("providers", mode="before")
    @classmethod
    def normalize_providers(cls, value: object) -> object:
        if value is None:
            return ["crossref", "openalex"]
        if isinstance(value, str):
            return [value]
        return value


class DedupConfig(BaseModel):
    # On by default so duplicate papers (e.g. the same paper in two roots) are
    # flagged during indexing. semantic dedup is opt-in: it embeds every
    # candidate's signature on each run, so it stays off by default to keep
    # `index` fast. Metadata dedup (DOI / title+year) already catches exact
    # duplicates cheaply; set semantic_enabled=true for a thorough sweep.
    enabled: bool = True
    semantic_enabled: bool = False
    action: Literal["report", "skip"] = "report"
    report_path: str = "./rag_paper_data/logs/duplicate_papers.json"
    similarity_threshold: float = Field(default=0.92, ge=0, le=1)
    signature_chars: int = Field(default=3000, gt=0)
    max_files: int | None = Field(default=None, ge=0)


class CitationGraphConfig(BaseModel):
    path: str = "./rag_paper_data/citation_graph/citation_graph.json"
    mermaid_path: str = "./rag_paper_data/citation_graph/citation_graph.md"
    include_external_nodes: bool = True


class DisplayConfig(BaseModel):
    datetime_timezone: str = "local"
    datetime_format: str = ""


class RetrievalConfig(BaseModel):
    vector_top_k: int = 12
    bm25_top_k: int = 12
    default_top_k: int = 8
    vector_weight: float = 0.65
    bm25_weight: float = 0.35
    fusion: Literal["rrf", "linear"] = "rrf"
    rrf_k: int = 60


class RerankerConfig(BaseModel):
    enabled: bool = True
    provider: Literal["ollama"] = "ollama"
    base_url: str = "http://127.0.0.1:11434"
    model: str = "dengcao/Qwen3-Reranker-4B:Q5_K_M"
    instruction: str = "Given a web search query, retrieve relevant passages that answer the query."
    top_k: int = Field(default=20, gt=0)  # candidates to rerank per query
    timeout_seconds: int = 60
    concurrency: int = Field(default=4, ge=1)
    top_logprobs: int = Field(default=10, ge=1)  # Ollama top_logprobs for P(yes)


class IPGrant(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    ip: str
    allow_pdf: bool = False
    allow_edits: bool = False


class McpConfig(BaseModel):
    # Never silently discard a misspelled access-control setting.
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    allow_pdf: bool = True
    allow_edits: bool = True
    host: str = "127.0.0.1"
    port: int = Field(default=8765, ge=1, le=65535)
    access_mode: Literal["loopback", "lan", "allowlist"] = "loopback"
    allowed_ips: list[str | IPGrant] = Field(default_factory=list)
    session_idle_seconds: int = Field(default=1800, gt=0)
    max_sessions: int = Field(default=128, gt=0)
    bearer_token_env: str | None = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    tls_certfile: str | None = Field(default=None, min_length=1)
    tls_keyfile: str | None = Field(default=None, min_length=1)
    transport: Literal["stdio", "sse", "streamable-http"] = "streamable-http"

    @property
    def endpoint_path(self) -> str | None:
        if self.transport == "streamable-http":
            return "/mcp"
        if self.transport == "sse":
            return "/sse"
        return None

    @property
    def endpoint_url(self) -> str | None:
        if self.endpoint_path is None:
            return None
        scheme = "https" if self.tls_certfile else "http"
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"{scheme}://{host}:{self.port}{self.endpoint_path}"


class LoggingConfig(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    level: str = "INFO"
    json_format: bool = Field(default=True, alias="json")
    stats_path: str = "./rag_paper_data/logs/retrieval_stats.jsonl"
    timezone: str | None = None
    server_path: str = Field(default="./rag_paper_data/logs/server.jsonl", min_length=1)
    max_bytes: int = Field(default=10485760, gt=0)
    backup_count: int = Field(default=5, ge=1)


class AppConfig(BaseModel):
    data_dir: str = "./rag_paper_data"
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    papers: list[PaperRootConfig] = Field(default_factory=lambda: [PaperRootConfig()])
    chroma: ChromaConfig = Field(default_factory=ChromaConfig)
    indexing: IndexingConfig = Field(default_factory=IndexingConfig)
    metadata_enrichment: MetadataEnrichmentConfig = Field(default_factory=MetadataEnrichmentConfig)
    dedup: DedupConfig = Field(default_factory=DedupConfig)
    citation_graph: CitationGraphConfig = Field(default_factory=CitationGraphConfig)
    display: DisplayConfig = Field(default_factory=DisplayConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    mcp: McpConfig = Field(default_factory=McpConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    @model_validator(mode="before")
    @classmethod
    def apply_data_dir_defaults(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        data_dir = str(value.get("data_dir") or "./rag_paper_data").rstrip("/")
        normalized = dict(value)

        chroma = dict(normalized.get("chroma") or {})
        chroma.setdefault("persist_dir", f"{data_dir}/chroma_db")
        normalized["chroma"] = chroma

        indexing = dict(normalized.get("indexing") or {})
        indexing.setdefault("metadata_path", f"{data_dir}/paper_metadata.json")
        indexing.setdefault("failed_path", f"{data_dir}/logs/index_failed.jsonl")
        indexing.setdefault("status_path", f"{data_dir}/logs/index_status.json")
        normalized["indexing"] = indexing

        enrichment = dict(normalized.get("metadata_enrichment") or {})
        enrichment.setdefault("cache_path", f"{data_dir}/cache/metadata_enrichment.sqlite3")
        enrichment.setdefault("review_path", f"{data_dir}/logs/enrichment_review.jsonl")
        normalized["metadata_enrichment"] = enrichment

        dedup = dict(normalized.get("dedup") or {})
        dedup.setdefault("report_path", f"{data_dir}/logs/duplicate_papers.json")
        normalized["dedup"] = dedup

        citation_graph = dict(normalized.get("citation_graph") or {})
        citation_graph.setdefault("path", f"{data_dir}/citation_graph/citation_graph.json")
        citation_graph.setdefault("mermaid_path", f"{data_dir}/citation_graph/citation_graph.md")
        normalized["citation_graph"] = citation_graph

        logging_config = dict(normalized.get("logging") or {})
        logging_config.setdefault("stats_path", f"{data_dir}/logs/retrieval_stats.jsonl")
        logging_config.setdefault("server_path", f"{data_dir}/logs/server.jsonl")
        normalized["logging"] = logging_config

        return normalized

    @field_validator("papers", mode="before")
    @classmethod
    def normalize_papers(cls, value: object) -> object:
        if isinstance(value, list):
            return value
        if isinstance(value, str):
            return [{"root_path": value}]
        if isinstance(value, dict):
            roots = value.get("roots")
            if roots is not None:
                return roots

            skip_marker_file = value.get("skip_marker_file", "")
            tags = value.get("tags", [])
            normalized_roots: list[dict[str, object]] = []
            pdf_dir = value.get("pdf_dir", "./papers")
            if pdf_dir:
                normalized_roots.append(
                    {
                        "root_path": pdf_dir,
                        "skip_marker_file": skip_marker_file,
                        "tags": tags,
                    }
                )

            zetro_database_dir = value.get("zetro_database_dir")
            if zetro_database_dir:
                normalized_roots.append(
                    {
                        "root_path": zetro_database_dir,
                        "skip_marker_file": skip_marker_file,
                        "tags": tags,
                    }
                )

            return normalized_roots or [{"root_path": "./papers"}]
        return value

    @property
    def pdf_dir(self) -> Path:
        return Path(self.papers[0].root_paths[0]).expanduser().resolve()

    @property
    def zetro_database_dir(self) -> Path | None:
        return None

    @property
    def paper_dirs(self) -> list[Path]:
        return [
            Path(root_path).expanduser().resolve()
            for root in self.papers
            for root_path in root.root_paths
        ]

    @property
    def chroma_dir(self) -> Path:
        return Path(self.chroma.persist_dir).expanduser().resolve()

    @property
    def metadata_path(self) -> Path:
        return Path(self.indexing.metadata_path).expanduser().resolve()

    @property
    def index_failed_path(self) -> Path:
        return Path(self.indexing.failed_path).expanduser().resolve()

    @property
    def index_status_path(self) -> Path:
        return Path(self.indexing.status_path).expanduser().resolve()

    @property
    def stats_path(self) -> Path:
        return Path(self.logging.stats_path).expanduser().resolve()

    @property
    def dedup_report_path(self) -> Path:
        return Path(self.dedup.report_path).expanduser().resolve()

    @property
    def citation_graph_path(self) -> Path:
        return Path(self.citation_graph.path).expanduser().resolve()

    @property
    def citation_graph_mermaid_path(self) -> Path:
        return Path(self.citation_graph.mermaid_path).expanduser().resolve()

    @property
    def metadata_cache_path(self) -> Path:
        return Path(self.metadata_enrichment.cache_path).expanduser().resolve()

    @property
    def enrichment_review_path(self) -> Path:
        return Path(self.metadata_enrichment.review_path).expanduser().resolve()


def _unique_mapping(pairs):
    result = {}
    for key, value in pairs:
        if not isinstance(key, str) or key in result:
            raise ValueError("Config keys must be unique strings")
        result[key] = value
    return result


class _ConfigLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        return _unique_mapping(self.construct_pairs(node, deep=deep))


def load_config(path: str | Path) -> AppConfig:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8-sig") as f:
        if config_path.suffix.lower() in (".yaml", ".yml"):
            data = yaml.load(f, Loader=_ConfigLoader)
        else:
            data = json.load(f, object_pairs_hook=_unique_mapping)
    return AppConfig.model_validate(data)


def write_default_config(path: str | Path, config: AppConfig | None = None) -> Path:
    config_path = Path(path).expanduser().absolute()
    config_path.parent.mkdir(parents=True, exist_ok=True)
    data = (config or AppConfig()).model_dump(by_alias=True, mode="json")
    if config_path.suffix.lower() in (".yaml", ".yml"):
        content = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    else:
        content = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    with config_path.open("x", encoding="utf-8") as f:
        f.write(content)
    return config_path
