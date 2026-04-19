"""
Data Agent (Task 2).
Extracts competitive advantage scores from financial reports using LLMs,
computes score deltas, and fetches post-report Sharpe ratios.
Produces the feature matrix for the Model Agent.
"""

import json
import logging
from pathlib import Path
from datetime import datetime, timedelta

import pandas as pd
import numpy as np
from tqdm import tqdm

from src.config import get_config, PROJECT_ROOT
from src.stock_universe import load_stock_universe, is_us_stock
from src.sec_edgar import SECEdgarFetcher
from src.yahoo_finance import YahooFinanceFetcher
from src.llm_engine import LLMEngine

logger = logging.getLogger(__name__)


class DataAgent:
    """
    Extracts competitive advantage signals from financial reports.
    Produces a feature matrix: [ticker, period, score_1, ..., score_6, delta_1, ..., delta_6, sharpe_63d]
    """

    SCORE_DIMENSIONS = [
        "pricing_power",
        "innovation_ip",
        "customer_stickiness",
        "margin_resilience",
        "market_leadership",
        "brand_strength",
    ]

    def __init__(self):
        self.cfg = get_config()
        self.sec_fetcher = SECEdgarFetcher()
        self.yf_fetcher = YahooFinanceFetcher()
        self.llm = LLMEngine()
        self.data_dir = PROJECT_ROOT / self.cfg["output"]["data_dir"]
        self.scores_dir = self.data_dir / "scores"
        self.scores_dir.mkdir(parents=True, exist_ok=True)
        self.publication_lag = self.cfg["backtest"]["publication_lag_days"]

    def score_single_stock(self, ticker: str) -> list[dict]:
        """
        Score a single stock across all its available reports.

        Returns list of dicts:
        [
            {
                "ticker": "MSFT",
                "period": "2024-Q2",
                "filing_date": "2024-01-25",
                "signal_date": "2024-02-24",  # filing_date + publication_lag
                "scores": {"pricing_power": 8, ...},
                "reasoning": {...}
            },
            ...
        ]
        """
        cache_file = self.scores_dir / f"{ticker}_scores.json"
        if cache_file.exists():
            with open(cache_file, "r") as f:
                return json.load(f)

        logger.info(f"Scoring competitive advantages for {ticker}")
        reports = self._fetch_reports(ticker)

        if not reports:
            logger.warning(f"No reports for {ticker}")
            return []

        scored = []
        for report in reports:
            try:
                score_data = self._score_report(ticker, report)
                if score_data:
                    scored.append(score_data)
            except Exception as e:
                logger.error(f"Scoring failed for {ticker} ({report.get('period', '?')}): {e}")

        # Sort chronologically
        scored.sort(key=lambda x: x.get("filing_date", ""))

        # Cache results
        with open(cache_file, "w") as f:
            json.dump(scored, f, indent=2, default=str)

        return scored

    def _fetch_reports(self, ticker: str) -> list[dict]:
        """Fetch all reports for scoring. Reuses Task 1 data layer."""
        reports = []

        if is_us_stock(ticker):
            try:
                annual = self.sec_fetcher.fetch_annual_reports(ticker)
                quarterly = self.sec_fetcher.fetch_quarterly_reports(ticker)
                for r in annual:
                    r["period"] = f"FY {r['report_date'][:4]}"
                for r in quarterly:
                    rd = datetime.strptime(r["report_date"], "%Y-%m-%d")
                    q = (rd.month - 1) // 3 + 1
                    r["period"] = f"{rd.year}-Q{q}"
                reports = annual + quarterly
            except Exception as e:
                logger.error(f"SEC fetch failed for {ticker}: {e}")
                reports = self._fetch_yahoo_reports(ticker)
        else:
            reports = self._fetch_yahoo_reports(ticker)

        reports.sort(key=lambda x: x.get("filing_date", x.get("period", "")))
        return reports

    def _fetch_yahoo_reports(self, ticker: str) -> list[dict]:
        """Fallback: build report-like structures from Yahoo Finance data."""
        reports = []
        summary = self.yf_fetcher.get_financial_summary(ticker)

        for rpt in summary.get("annual_reports", []) + summary.get("quarterly_reports", []):
            reports.append({
                "ticker": ticker,
                "type": rpt.get("type", "annual"),
                "period": rpt["period"][:10],
                "filing_date": rpt["period"][:10],
                "content": json.dumps(rpt["data"], indent=2),
                "source": "yahoo",
            })
        return reports

    def _score_report(self, ticker: str, report: dict) -> dict:
        """Score a single report."""
        content = report.get("content", "")
        period = report.get("period", "unknown")
        filing_date = report.get("filing_date", "")
        source = report.get("source", "sec")

        if source == "yahoo":
            financial_data = json.loads(content) if isinstance(content, str) else content
            raw = self.llm.score_from_yahoo_data(ticker, {"period": period, "data": financial_data}, period)
        else:
            raw = self.llm.extract_competitive_scores(ticker, content, period)

        # Compute signal date (filing date + publication lag)
        signal_date = filing_date
        if filing_date:
            try:
                fd = datetime.strptime(filing_date[:10], "%Y-%m-%d")
                sd = fd + timedelta(days=self.publication_lag)
                signal_date = sd.strftime("%Y-%m-%d")
            except ValueError:
                pass

        return {
            "ticker": ticker,
            "period": period,
            "filing_date": filing_date,
            "signal_date": signal_date,
            "scores": raw.get("scores", {}),
            "reasoning": raw.get("reasoning", {}),
        }

    def build_feature_matrix(self, tickers: list[str] = None, universe_file: str = None) -> pd.DataFrame:
        """
        Build the complete feature matrix for all stocks.

        Columns:
            ticker, period, filing_date, signal_date,
            pricing_power, innovation_ip, ..., brand_strength,
            delta_pricing_power, delta_innovation_ip, ..., delta_brand_strength,
            avg_score, delta_avg_score,
            sharpe_63d
        """
        if tickers is None:
            df_uni = load_stock_universe(universe_file)
            tickers = df_uni["Ticker"].tolist()

        all_rows = []

        for ticker in tqdm(tickers, desc="Data Agent — Scoring"):
            scored = self.score_single_stock(ticker)
            if not scored:
                continue

            # Compute deltas
            prev_scores = None
            for entry in scored:
                scores = entry.get("scores", {})
                row = {
                    "ticker": ticker,
                    "period": entry["period"],
                    "filing_date": entry["filing_date"],
                    "signal_date": entry["signal_date"],
                }

                # Add raw scores
                for dim in self.SCORE_DIMENSIONS:
                    row[dim] = scores.get(dim, 5)

                # Compute average score
                score_vals = [scores.get(dim, 5) for dim in self.SCORE_DIMENSIONS]
                row["avg_score"] = np.mean(score_vals)

                # Compute deltas
                if prev_scores is not None:
                    for dim in self.SCORE_DIMENSIONS:
                        row[f"delta_{dim}"] = scores.get(dim, 5) - prev_scores.get(dim, 5)
                    prev_avg = np.mean([prev_scores.get(dim, 5) for dim in self.SCORE_DIMENSIONS])
                    row["delta_avg_score"] = row["avg_score"] - prev_avg
                else:
                    for dim in self.SCORE_DIMENSIONS:
                        row[f"delta_{dim}"] = 0.0
                    row["delta_avg_score"] = 0.0

                prev_scores = scores

                # Fetch Sharpe Ratio (63 trading days after signal date)
                if entry.get("signal_date"):
                    try:
                        sharpe = self.yf_fetcher.compute_sharpe_ratio(ticker, entry["signal_date"])
                        row["sharpe_63d"] = sharpe
                    except Exception as e:
                        logger.warning(f"Sharpe computation failed for {ticker} {entry['period']}: {e}")
                        row["sharpe_63d"] = np.nan
                else:
                    row["sharpe_63d"] = np.nan

                all_rows.append(row)

        df = pd.DataFrame(all_rows)

        # Save feature matrix
        output_path = self.data_dir / "feature_matrix.csv"
        df.to_csv(output_path, index=False)
        logger.info(f"Feature matrix saved: {output_path} ({len(df)} rows)")

        return df
