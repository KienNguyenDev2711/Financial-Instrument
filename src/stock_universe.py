"""
Stock Universe Manager.
Loads the 98-stock universe from a local Excel file or fetches it from jvinvest.ai.
"""

import pandas as pd
from pathlib import Path
from src.config import PROJECT_ROOT
import logging

logger = logging.getLogger(__name__)

UNIVERSE_FILE = PROJECT_ROOT / "data" / "stock_universe.xlsx"
UNIVERSE_CSV = PROJECT_ROOT / "data" / "stock_universe.csv"


def load_stock_universe(filepath: str = None) -> pd.DataFrame:
    """
    Load the stock universe from an Excel or CSV file.

    Expected columns (at minimum): Ticker, Company, Country/Exchange
    Returns a DataFrame with at least a 'Ticker' column.
    """
    if filepath:
        p = Path(filepath)
    elif UNIVERSE_CSV.exists():
        p = UNIVERSE_CSV
    elif UNIVERSE_FILE.exists():
        p = UNIVERSE_FILE
    else:
        raise FileNotFoundError(
            f"Stock universe file not found. Please download the Excel file from "
            f"https://www.jvinvest.ai/valuation and save it as {UNIVERSE_FILE} "
            f"or {UNIVERSE_CSV}"
        )

    logger.info(f"Loading stock universe from {p}")

    if p.suffix in (".xlsx", ".xls"):
        df = pd.read_excel(p)
    else:
        df = pd.read_csv(p)

    # Normalize column names
    df.columns = df.columns.str.strip()

    # Try to find the ticker column
    ticker_col = None
    for col in df.columns:
        if col.lower() in ("ticker", "symbol", "stock", "tickers"):
            ticker_col = col
            break

    if ticker_col is None:
        # Assume first column is tickers
        ticker_col = df.columns[0]
        logger.warning(f"No 'Ticker' column found; using first column: '{ticker_col}'")

    df = df.rename(columns={ticker_col: "Ticker"})
    df["Ticker"] = df["Ticker"].astype(str).str.strip().str.upper()
    df = df.dropna(subset=["Ticker"])
    df = df[df["Ticker"] != ""]

    logger.info(f"Loaded {len(df)} stocks from universe file.")
    return df


def get_ticker_list(filepath: str = None) -> list[str]:
    """Return a plain list of ticker strings."""
    df = load_stock_universe(filepath)
    return df["Ticker"].tolist()


def is_us_stock(ticker: str) -> bool:
    """
    Heuristic to determine if a stock is US-listed.
    International tickers on Yahoo typically contain a dot (e.g., 'SAP.DE', '7203.T').
    """
    return "." not in ticker
