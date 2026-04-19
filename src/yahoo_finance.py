"""
Yahoo Finance Data Fetcher.
Handles stock prices, financial data, and international stock reports.
"""

import json
import logging
from pathlib import Path
from datetime import datetime, timedelta

import pandas as pd
import yfinance as yf

from src.config import get_config, PROJECT_ROOT

logger = logging.getLogger(__name__)


class YahooFinanceFetcher:
    """Fetches financial data and stock prices from Yahoo Finance."""

    def __init__(self):
        cfg = get_config()
        self.years_back = cfg["sec_edgar"]["years_back"]
        self.trading_days = cfg["yahoo_finance"]["trading_days_after_report"]
        self.cache_dir_financials = PROJECT_ROOT / cfg["output"]["data_dir"] / "financials"
        self.cache_dir_prices = PROJECT_ROOT / cfg["output"]["data_dir"] / "prices"
        self.cache_dir_financials.mkdir(parents=True, exist_ok=True)
        self.cache_dir_prices.mkdir(parents=True, exist_ok=True)

    def get_stock_info(self, ticker: str) -> dict:
        """Get basic stock information."""
        cache_file = self.cache_dir_financials / f"{ticker}_info.json"
        if cache_file.exists():
            with open(cache_file, "r") as f:
                return json.load(f)

        stock = yf.Ticker(ticker)
        info = stock.info or {}

        # Cache it
        serializable = {k: v for k, v in info.items() if isinstance(v, (str, int, float, bool, type(None)))}
        with open(cache_file, "w") as f:
            json.dump(serializable, f, indent=2)

        return info

    def get_income_statement(self, ticker: str, quarterly: bool = False) -> pd.DataFrame:
        """Fetch income statement (annual or quarterly)."""
        suffix = "quarterly" if quarterly else "annual"
        cache_file = self.cache_dir_financials / f"{ticker}_income_{suffix}.csv"

        if cache_file.exists():
            return pd.read_csv(cache_file, index_col=0, parse_dates=True)

        stock = yf.Ticker(ticker)
        if quarterly:
            df = stock.quarterly_income_stmt
        else:
            df = stock.income_stmt

        if df is not None and not df.empty:
            df.to_csv(cache_file)
        return df if df is not None else pd.DataFrame()

    def get_balance_sheet(self, ticker: str, quarterly: bool = False) -> pd.DataFrame:
        """Fetch balance sheet."""
        suffix = "quarterly" if quarterly else "annual"
        cache_file = self.cache_dir_financials / f"{ticker}_balance_{suffix}.csv"

        if cache_file.exists():
            return pd.read_csv(cache_file, index_col=0, parse_dates=True)

        stock = yf.Ticker(ticker)
        if quarterly:
            df = stock.quarterly_balance_sheet
        else:
            df = stock.balance_sheet

        if df is not None and not df.empty:
            df.to_csv(cache_file)
        return df if df is not None else pd.DataFrame()

    def get_cash_flow(self, ticker: str, quarterly: bool = False) -> pd.DataFrame:
        """Fetch cash flow statement."""
        suffix = "quarterly" if quarterly else "annual"
        cache_file = self.cache_dir_financials / f"{ticker}_cashflow_{suffix}.csv"

        if cache_file.exists():
            return pd.read_csv(cache_file, index_col=0, parse_dates=True)

        stock = yf.Ticker(ticker)
        if quarterly:
            df = stock.quarterly_cashflow
        else:
            df = stock.cashflow

        if df is not None and not df.empty:
            df.to_csv(cache_file)
        return df if df is not None else pd.DataFrame()

    def get_stock_prices(self, ticker: str, start_date: str = None, end_date: str = None) -> pd.DataFrame:
        """
        Fetch historical stock prices.
        Returns DataFrame with columns: Open, High, Low, Close, Volume, Adj Close
        """
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=365 * (self.years_back + 2))).strftime("%Y-%m-%d")
        if end_date is None:
            end_date = datetime.now().strftime("%Y-%m-%d")

        cache_file = self.cache_dir_prices / f"{ticker}_prices.csv"

        if cache_file.exists():
            df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
            # Check if we need to update
            if len(df) > 0:
                last_date = pd.to_datetime(df.index[-1])
                if (datetime.now() - last_date).days < 2:
                    return df

        stock = yf.Ticker(ticker)
        df = stock.history(start=start_date, end=end_date, auto_adjust=True)

        if df is not None and not df.empty:
            df.to_csv(cache_file)

        return df if df is not None else pd.DataFrame()

    def compute_sharpe_ratio(
        self, ticker: str, start_date: str, trading_days: int = None
    ) -> float:
        """
        Compute the Sharpe Ratio for a stock over N trading days after a given date.
        Uses annualized excess returns.
        """
        if trading_days is None:
            trading_days = self.trading_days

        cfg = get_config()
        risk_free_rate = cfg["backtest"]["risk_free_rate"]

        prices = self.get_stock_prices(ticker)
        if prices.empty:
            return float("nan")

        # Filter to start_date onward
        mask = prices.index >= pd.to_datetime(start_date)
        prices_window = prices.loc[mask].head(trading_days + 1)

        if len(prices_window) < 10:
            return float("nan")

        # Daily returns
        returns = prices_window["Close"].pct_change().dropna()

        if returns.std() == 0 or len(returns) == 0:
            return float("nan")

        # Annualized Sharpe
        daily_rf = risk_free_rate / 252
        excess_returns = returns - daily_rf
        sharpe = (excess_returns.mean() / excess_returns.std()) * (252 ** 0.5)

        return round(sharpe, 4)

    def get_financial_summary(self, ticker: str) -> dict:
        """
        Build a financial summary dict for a stock using Yahoo Finance data.
        Useful for international stocks where SEC filings aren't available.
        """
        income_annual = self.get_income_statement(ticker, quarterly=False)
        income_quarterly = self.get_income_statement(ticker, quarterly=True)

        summary = {
            "ticker": ticker,
            "annual_reports": [],
            "quarterly_reports": [],
        }

        # Process annual income statements
        if not income_annual.empty:
            for col in income_annual.columns:
                period_data = income_annual[col].dropna().to_dict()
                summary["annual_reports"].append({
                    "period": str(col),
                    "type": "annual",
                    "data": {k: float(v) if pd.notna(v) else None for k, v in period_data.items()},
                })

        # Process quarterly income statements
        if not income_quarterly.empty:
            for col in income_quarterly.columns:
                period_data = income_quarterly[col].dropna().to_dict()
                summary["quarterly_reports"].append({
                    "period": str(col),
                    "type": "quarterly",
                    "data": {k: float(v) if pd.notna(v) else None for k, v in period_data.items()},
                })

        return summary
