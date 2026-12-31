"""Central configuration for FashionGraph.

Loads settings once from environment / ``.env`` via pydantic-settings, so no
module reaches for ``os.environ`` directly. Import the singleton:

    from fg.config import settings
    print(settings.chroma_dir)

Everything is overridable by an env var with the ``FG_`` prefix, e.g.
``FG_LLM_BACKEND=api`` or ``FG_OLLAMA_MODEL=qwen2.5:7b``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Repo root = two levels up from this file (fg/config.py -> repo/)
REPO_ROOT: Path = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime configuration, populated from env / .env.

    Attributes are grouped by concern: paths, LLM, embeddings, RAG.
    """

    model_config = SettingsConfigDict(
        env_prefix="FG_",
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---- Paths --------------------------------------------------------
    repo_root: Path = REPO_ROOT
    data_dir: Path = REPO_ROOT / "data"
    chroma_dir: Path = REPO_ROOT / "data" / "chroma"
    embeddings_dir: Path = REPO_ROOT / "data" / "embeddings"
    checkpoints_dir: Path = REPO_ROOT / "data" / "checkpoints"
    #: FashionDealRadar's database (opened read-only): the live product catalogue behind ``fg.shop``.
    radar_db: Path = REPO_ROOT.parent / "FashionDealRadar" / "data" / "deal_radar.db"

    # ---- LLM ----------------------------------------------------------
    #: Which backend the LLM factory builds by default.
    llm_backend: Literal["ollama", "openai", "gemini"] = "ollama"
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b-instruct"
    #: Vision-language model for image tasks (look review). Qwen2.5-VL 7B is the
    #: 24GB sweet spot; llama3.2-vision is the safe fallback.
    ollama_vision_model: str = "qwen2.5vl:7b"
    #: Seconds to wait for one Ollama answer; larger models on a laptop need longer.
    ollama_timeout: float = 240.0
    #: Let a reasoning model (qwen3, gemma 4 …) think before it answers. Off: thinking is slow on a laptop and
    #: spends the token budget, so the answer can come back empty.
    ollama_think: bool = False
    #: How long Ollama keeps a model in memory after the last request ("15m", "0" to unload at once).
    ollama_keep_alive: str = "15m"
    openai_model: str = "gpt-4o-mini"
    gemini_model: str = "gemini-1.5-flash"
    llm_temperature: float = 0.7
    llm_max_tokens: int = 512
    #: How the agent calls its tools: "native" uses the backend's own tool calling (Ollama ``tools``),
    #: "text" the Thought/Action text loop, "auto" native where the backend has it, else text.
    agent_tools: Literal["auto", "native", "text"] = "auto"

    # ---- Serving ------------------------------------------------------
    #: Origins allowed to call the API from a browser, comma-separated ("*" = any, without credentials).
    cors_origins: str = "*"
    #: Largest upload accepted (photos, board pictures), in megabytes.
    max_upload_mb: int = 15

    # ---- Secrets (loaded from .env; may be empty in dev) --------------
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    hf_token: str = Field(default="", alias="HF_TOKEN")
    wandb_api_key: str = Field(default="", alias="WANDB_API_KEY")
    redis_url: str = Field(default="redis://localhost:6379/0", alias="REDIS_URL")

    # ---- Embeddings ---------------------------------------------------
    #: Default fashion image/text embedder (SOTA on fashion retrieval).
    fashion_embed_model: str = "Marqo/marqo-fashionSigLIP"
    #: Garment segmentation model (segments an outfit photo into pieces).
    seg_model: str = "sayeed99/segformer_b3_clothes"
    #: Filename (under embeddings_dir) of the built product visual index.
    visual_index_name: str = "products_fashionsiglip.npz"
    #: Filename of the runway visual index (designer/collection-labeled looks).
    runway_index_name: str = "runway_fashionsiglip.npz"
    #: Filename of the fabric-texture visual index (fabric-labeled swatches).
    texture_index_name: str = "fabric_textures.npz"
    #: Text embedder for RAG / metadata re-ranking.
    text_embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    #: Device for text embedding: "auto" (mps→cuda→cpu), or force "mps"/"cpu".
    embed_device: str = "auto"

    # ---- RAG ----------------------------------------------------------
    chroma_collection: str = "fashion_knowledge"
    rag_chunk_size: int = 512
    rag_chunk_overlap: int = 64
    rag_top_k: int = 5


#: Import this singleton everywhere.
settings = Settings()
