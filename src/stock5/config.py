"""Configuration: secrets from .env (pydantic-settings) + YAML config files."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


class Settings(BaseSettings):
    """Secrets and connection info, loaded from .env / environment."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    db_host: str = "localhost"
    db_port: int = 5433
    db_name: str = "stock"
    db_user: str = "stock"
    db_password: str = ""

    smtp_server: str = ""
    smtp_port: int = 465
    smtp_user: str = ""
    smtp_password: str = ""

    wandb_api_key: str = ""
    wandb_project: str = "stock_prediction"

    @property
    def pg_uri(self) -> str:
        return (
            f"postgresql://{self.db_user}:{self.db_password}"
            f"@{self.db_host}:{self.db_port}/{self.db_name}"
        )

    @property
    def pg_conninfo(self) -> str:
        return (
            f"host={self.db_host} port={self.db_port} dbname={self.db_name} "
            f"user={self.db_user} password={self.db_password}"
        )


class PathsConfig(BaseModel):
    lake: Path = PROJECT_ROOT / "data" / "lake"
    factors: Path = PROJECT_ROOT / "data" / "factors"
    labels: Path = PROJECT_ROOT / "data" / "labels"
    models: Path = PROJECT_ROOT / "artifacts" / "models"
    runs: Path = PROJECT_ROOT / "artifacts" / "runs"
    reports: Path = PROJECT_ROOT / "artifacts" / "reports"


class UniverseConfig(BaseModel):
    include_chinext: bool = True          # requires ChiNext trading permission
    exclude_st: bool = True
    min_list_days: int = 60               # trading days since listing
    min_amount_20d: float = 30_000_000.0  # 20d median daily amount in CNY
    # boards always excluded: STAR (688*), BSE (.BJ) — 500k CNY permission threshold


class CostConfig(BaseModel):
    commission_rate: float = 0.00025
    commission_min: float = 5.0
    stamp_duty_before: float = 0.001      # sell-only, until 2023-08-27
    stamp_duty_after: float = 0.0005      # sell-only, from 2023-08-28
    stamp_duty_switch: str = "2023-08-28"
    transfer_fee: float = 0.00001
    slippage: float = 0.001               # adverse, each way


class BaseConfig(BaseModel):
    paths: PathsConfig = PathsConfig()
    universe: UniverseConfig = UniverseConfig()
    costs: CostConfig = CostConfig()
    primary_start: str = "2020-01-01"     # primary backtest window start (survivorship)
    calendar_index: str = "000001.SH"
    benchmarks: list[str] = Field(default=["000300.SH", "000905.SH"])


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def load_yaml(name: str) -> dict[str, Any]:
    path = CONFIG_DIR / f"{name}.yaml"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@lru_cache(maxsize=1)
def get_base_config() -> BaseConfig:
    return BaseConfig(**load_yaml("base"))


def config_hash(obj: Any) -> str:
    """Stable hash of a config object for reproducible run tracking."""
    if isinstance(obj, BaseModel):
        obj = obj.model_dump(mode="json")
    canonical = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()[:12]
