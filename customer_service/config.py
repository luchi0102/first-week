"""集中读取 .env 与环境变量，避免在代码中硬编码密钥。"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]


def _path_from_env(name: str, default: str, root: Path) -> Path:
    value = Path(os.getenv(name, default)).expanduser()
    return value if value.is_absolute() else (root / value).resolve()


def _int_from_env(name: str, default: int) -> int:
    value = int(os.getenv(name, str(default)))
    if value <= 0:
        raise ValueError(f"{name} 必须是正整数，当前为 {value}")
    return value


def _float_from_env(name: str, default: float) -> float:
    value = float(os.getenv(name, str(default)))
    if not -1.0 <= value <= 1.0:
        raise ValueError(f"{name} 应在 -1 到 1 之间，当前为 {value}")
    return value


@dataclass(frozen=True)
class Settings:
    """一次运行所需的全部配置。"""

    root: Path
    knowledge_dir: Path
    chroma_dir: Path
    chroma_collection: str
    embedding_model: Path
    llm_provider: str
    local_model: Path
    api_model: str
    api_base_url: str
    api_key: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    max_new_tokens: int
    min_similarity: float
    device: str
    history_db: Path

    @classmethod
    def from_env(cls, root: Path | None = None) -> "Settings":
        root = (root or ROOT).resolve()
        load_dotenv(root / ".env", override=False)

        provider = os.getenv("CS_LLM_PROVIDER", "local").strip().lower()
        if provider not in {"local", "api"}:
            raise ValueError("CS_LLM_PROVIDER 只能为 local 或 api")

        device = os.getenv("CS_DEVICE", "auto").strip().lower()
        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError("CS_DEVICE 只能为 auto、cpu 或 cuda")

        chunk_size = _int_from_env("CS_CHUNK_SIZE", 320)
        chunk_overlap = _int_from_env("CS_CHUNK_OVERLAP", 48)
        if chunk_overlap >= chunk_size:
            raise ValueError("CS_CHUNK_OVERLAP 必须小于 CS_CHUNK_SIZE")

        api_key = (
            os.getenv("CS_API_KEY")
            or os.getenv("DEEPSEEK_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or ""
        )
        return cls(
            root=root,
            knowledge_dir=_path_from_env("CS_KNOWLEDGE_DIR", "knowledge_base", root),
            chroma_dir=_path_from_env("CS_CHROMA_DIR", "data/chroma", root),
            chroma_collection=os.getenv(
                "CS_CHROMA_COLLECTION", "xinghe_customer_service"
            ).strip()
            or "xinghe_customer_service",
            embedding_model=_path_from_env(
                "CS_EMBEDDING_MODEL", "models/bge-small-zh-v1.5", root
            ),
            llm_provider=provider,
            local_model=_path_from_env(
                "CS_LOCAL_MODEL", "models/Qwen2.5-1.5B-Instruct", root
            ),
            api_model=os.getenv("CS_API_MODEL", "deepseek-chat"),
            api_base_url=os.getenv("CS_API_BASE_URL", "https://api.deepseek.com/v1"),
            api_key=api_key,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            top_k=_int_from_env("CS_TOP_K", 4),
            max_new_tokens=_int_from_env("CS_MAX_NEW_TOKENS", 280),
            min_similarity=_float_from_env("CS_MIN_SIMILARITY", 0.40),
            device=device,
            history_db=_path_from_env("CS_HISTORY_DB", "data/chat_history.sqlite3", root),
        )

    @property
    def chroma_db_path(self) -> Path:
        return self.chroma_dir / "chroma.sqlite3"

    def resolve_device(self) -> str:
        """auto：优先使用可用的 CUDA 显卡，否则回退到 CPU。"""
        if self.device != "auto":
            return self.device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def require_embedding_model(self) -> None:
        if not self.embedding_model.exists():
            raise FileNotFoundError(
                f"未找到本地 Embedding 模型：{self.embedding_model}\n"
                "请先执行：python scripts/download_models.py --model embedding"
            )

    def require_chat_model(self) -> None:
        if self.llm_provider == "api":
            if not self.api_key:
                raise ValueError("CS_LLM_PROVIDER=api 时，请在 .env 中配置 CS_API_KEY")
            return
        if not self.local_model.exists():
            raise FileNotFoundError(
                f"未找到本地生成模型：{self.local_model}\n"
                "请先执行：python scripts/download_models.py --model llm"
            )
