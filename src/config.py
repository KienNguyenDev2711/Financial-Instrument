"""
Configuration loader for the Financial Instruments Analysis Platform.
Loads settings from YAML config and environment variables.
"""

import os
import yaml
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"


def load_config() -> dict:
    """Load configuration from settings.yaml."""
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def get_openai_api_key() -> str:
    key = os.getenv("OPENAI_API_KEY", "")
    if not key:
        raise EnvironmentError(
            "OPENAI_API_KEY not set. Copy .env.example to .env and fill in your key."
        )
    return key


def get_sec_user_agent() -> str:
    agent = os.getenv("SEC_EDGAR_USER_AGENT", "")
    if not agent:
        raise EnvironmentError(
            "SEC_EDGAR_USER_AGENT not set. SEC requires a User-Agent with your name and email."
        )
    return agent


def get_openai_model() -> str:
    return os.getenv("OPENAI_MODEL", load_config()["llm"]["model"])


def ensure_directories(cfg: dict):
    """Create all necessary output and data directories."""
    dirs = [
        PROJECT_ROOT / cfg["output"]["sankey_dir"],
        PROJECT_ROOT / cfg["output"]["reports_dir"],
        PROJECT_ROOT / cfg["output"]["backtest_dir"],
        PROJECT_ROOT / cfg["output"]["data_dir"] / "filings",
        PROJECT_ROOT / cfg["output"]["data_dir"] / "financials",
        PROJECT_ROOT / cfg["output"]["data_dir"] / "scores",
        PROJECT_ROOT / cfg["output"]["data_dir"] / "prices",
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


# Singleton config
_config = None


def get_config() -> dict:
    global _config
    if _config is None:
        _config = load_config()
        ensure_directories(_config)
    return _config
