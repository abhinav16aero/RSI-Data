import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class Settings:
    data_dir: Path = Path("data")
    db_path: Path = Path("data/rsi_service.db")
    export_dir: Path = Path("data/exports")
    cache_dir: Path = Path("data/cache")

    # Parsing
    poppler_dpi: int = 200
    line_merge_y_tolerance: float = 2.5
    line_join_x_gap: float = 8.0

    # Table heuristics
    min_table_rows: int = 3
    min_numeric_ratio: float = 0.25
    column_gap_threshold: float = 18.0
    header_row_scan: int = 2
    enable_image_table_detector: bool = True
    image_detector_page_cap: int = 120
    image_table_min_width_ratio: float = 0.12
    image_table_min_height_ratio: float = 0.05
    image_table_min_area_ratio: float = 0.008
    image_table_iou_threshold: float = 0.20

    # Retrieval
    max_results: int = 10

    # Vector retrieval / RAG
    enable_vector_index: bool = True
    vector_backend: str = "sqlite"
    vector_dim: int = 384
    vector_query_top_k: int = 12
    chroma_dir: Path = Path("data/chroma")
    chroma_collection: str = "rsi_chunks"
    rag_generator: str = "gemini"
    gemini_model: str = "gemini-2.5-flash"
    gemini_api_key: str | None = None

    @classmethod
    def from_env(cls) -> "Settings":
        defaults = cls()
        return cls(
            data_dir=Path(os.getenv("RSI_DATA_DIR", str(defaults.data_dir))),
            db_path=Path(os.getenv("RSI_DB_PATH", str(defaults.db_path))),
            export_dir=Path(os.getenv("RSI_EXPORT_DIR", str(defaults.export_dir))),
            cache_dir=Path(os.getenv("RSI_CACHE_DIR", str(defaults.cache_dir))),
            enable_image_table_detector=_env_bool(
                "RSI_ENABLE_IMAGE_TABLE_DETECTOR",
                defaults.enable_image_table_detector,
            ),
            image_detector_page_cap=_env_int("RSI_IMAGE_DETECTOR_PAGE_CAP", defaults.image_detector_page_cap),
            enable_vector_index=_env_bool("RSI_ENABLE_VECTOR_INDEX", defaults.enable_vector_index),
            vector_backend=os.getenv("RSI_VECTOR_BACKEND", defaults.vector_backend).strip().lower(),
            vector_dim=_env_int("RSI_VECTOR_DIM", defaults.vector_dim),
            vector_query_top_k=_env_int("RSI_VECTOR_QUERY_TOP_K", defaults.vector_query_top_k),
            chroma_dir=Path(os.getenv("RSI_CHROMA_DIR", str(defaults.chroma_dir))),
            chroma_collection=os.getenv("RSI_CHROMA_COLLECTION", defaults.chroma_collection).strip(),
            rag_generator=os.getenv("RSI_RAG_GENERATOR", defaults.rag_generator).strip().lower(),
            gemini_model=os.getenv("RSI_GEMINI_MODEL", defaults.gemini_model).strip(),
            gemini_api_key=_env_str(
                "RSI_GEMINI_API_KEY",
                os.getenv("GOOGLE_API_KEY", defaults.gemini_api_key),
            ),
        )


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    return value in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _env_str(name: str, default: str | None) -> str | None:
    raw = os.getenv(name)
    if raw is None:
        return default
    value = raw.strip()
    return value if value else default


DEFAULT_SETTINGS = Settings.from_env()
