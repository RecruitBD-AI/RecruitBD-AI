import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

DelimitedStrings = Annotated[tuple[str, ...], NoDecode]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        populate_by_name=True,
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    parser_provider: Literal["local", "hybrid", "gemini", "ollama"] = Field(
        default="local", validation_alias=AliasChoices("CV_PARSER_PROVIDER", "PARSER_PROVIDER")
    )
    advisor_provider: Literal["local", "gemini", "ollama"] = Field(default="local", validation_alias="ADVISOR_PROVIDER")
    parser_model_dir: Path | None = Path("backend/models/parser")
    hybrid_confidence_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    enable_local_ocr: bool = True
    google_api_key: SecretStr = Field(default=SecretStr(""), repr=False)
    gemini_model: str = Field(default="gemini-2.5-flash", min_length=1)
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = Field(default="gemma3", min_length=1)
    provider_timeout_seconds: int = Field(default=35, ge=5, le=120, validation_alias="PROVIDER_TIMEOUT_SECONDS")
    model_dir: Path = Path("backend/models/embedding")
    index_dir: Path = Path("backend/index")
    snapshot_pointer_url: str = ""
    snapshot_hosts: DelimitedStrings = Field(
        default=(
            "raw.githubusercontent.com",
            "github.com",
            "release-assets.githubusercontent.com",
            "objects.githubusercontent.com",
        ),
        validation_alias="SNAPSHOT_ALLOWED_HOSTS",
    )
    refresh_seconds: int = Field(default=3600, ge=60, le=86400, validation_alias="INDEX_REFRESH_SECONDS")
    max_index_age_hours: int = Field(default=48, ge=0, le=168)
    cors_origins: DelimitedStrings = ("http://localhost:5173",)
    max_upload_bytes: Literal[10_485_760] = 10 * 1024 * 1024
    max_text_chars: int = Field(default=30_000, ge=1000, le=30_000)
    max_document_pages: int = Field(default=20, ge=1, le=20)
    extraction_timeout_seconds: int = Field(default=15, ge=1, le=30)
    rate_per_minute: int = Field(default=20, ge=1, le=100)
    trusted_proxies: DelimitedStrings = Field(default=(), validation_alias="TRUSTED_PROXIES")
    embedding_threads: int = Field(default=2, ge=1, le=2)
    supabase_url: str = Field(default="", validation_alias="SUPABASE_URL")
    supabase_publishable_key: SecretStr = Field(
        default=SecretStr(""),
        repr=False,
        validation_alias=AliasChoices("SUPABASE_PUBLISHABLE_KEY", "SUPABASE_ANON_KEY"),
    )

    @field_validator("parser_provider", "advisor_provider", mode="before")
    @classmethod
    def normalize_provider(cls, value):
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("cors_origins", "snapshot_hosts", "trusted_proxies", mode="before")
    @classmethod
    def parse_string_sequence(cls, value):
        if isinstance(value, str):
            if value.lstrip().startswith("["):
                return json.loads(value)
            return tuple(item.strip() for item in value.split(",") if item.strip())
        return value
