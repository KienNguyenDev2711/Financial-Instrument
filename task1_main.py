"""
TASK 1 Orchestrator.
Automates the full pipeline: fetch filings → extract segments → generate Sankey charts
→ produce business model summaries for a universe of stocks.
"""

import json
import logging
from pathlib import Path
from datetime import datetime

from tqdm import tqdm

from src.config import get_config, PROJECT_ROOT
from src.stock_universe import load_stock_universe, is_us_stock
from src.sec_edgar import SECEdgarFetcher
from src.yahoo_finance import YahooFinanceFetcher
from src.llm_engine import LLMEngine
from src.sankey_generator import SankeyGenerator
from src.business_summary import BusinessSummaryGenerator

logger = logging.getLogger(__name__)


class Task1Pipeline:
    """Full pipeline for Task 1: Sankey Charts & Business Model Analysis."""

    def __init__(self):
        self.cfg = get_config()
        self.sec_fetcher = SECEdgarFetcher()
        self.yf_fetcher = YahooFinanceFetcher()
        self.llm = LLMEngine()
        self.sankey_gen = SankeyGenerator()
        self.summary_gen = BusinessSummaryGenerator(self.llm)

        self.data_dir = PROJECT_ROOT / self.cfg["output"]["data_dir"]
        self.scores_dir = self.data_dir / "scores"
        self.scores_dir.mkdir(parents=True, exist_ok=True)

    def process_single_stock(self, ticker: str) -> dict:
        """
        Process a single stock through the full Task 1 pipeline.

        Returns:
            dict with keys: ticker, segments_data, sankey_figures, summary
        """
        logger.info(f"{'='*60}")
        logger.info(f"Processing {ticker} for Task 1")
        logger.info(f"{'='*60}")

        result = {
            "ticker": ticker,
            "segments_data": [],
            "sankey_figures": [],
            "summary": "",
            "errors": [],
        }

        try:
            # Step 1: Fetch reports
            reports = self._fetch_reports(ticker)

            if not reports:
                msg = f"No reports found for {ticker}"
                logger.warning(msg)
                result["errors"].append(msg)
                return result

            logger.info(f"Fetched {len(reports)} reports for {ticker}")

            # Step 2: Extract segment data using LLM
            all_segments = []
            for report in reports:
                try:
                    segments = self._extract_segment_data(ticker, report)
                    if segments and segments.get("total_revenue", 0) > 0:
                        all_segments.append(segments)
                except Exception as e:
                    logger.error(f"Segment extraction failed for {ticker} ({report.get('period', '?')}): {e}")
                    result["errors"].append(str(e))

            result["segments_data"] = all_segments

            # Step 3: Generate Sankey charts
            if all_segments:
                figures = self.sankey_gen.create_multi_period_sankey(all_segments, ticker)
                result["sankey_figures"] = figures
                logger.info(f"Generated {len(figures)} Sankey charts for {ticker}")

            # Step 4: Generate business model summary
            if all_segments:
                summary = self.summary_gen.generate_summary(ticker, all_segments)
                self.summary_gen.generate_html_report(ticker, summary, all_segments)
                result["summary"] = summary

            # Save intermediate data
            cache_path = self.scores_dir / f"{ticker}_task1_data.json"
            with open(cache_path, "w") as f:
                json.dump(all_segments, f, indent=2, default=str)

        except Exception as e:
            logger.error(f"Failed to process {ticker}: {e}")
            result["errors"].append(str(e))

        return result

    def _fetch_reports(self, ticker: str) -> list[dict]:
        """Fetch all reports for a ticker (SEC for US, Yahoo for international)."""
        reports = []

        if is_us_stock(ticker):
            # US stock: fetch from SEC EDGAR
            try:
                annual = self.sec_fetcher.fetch_annual_reports(ticker)
                quarterly = self.sec_fetcher.fetch_quarterly_reports(ticker)
                for r in annual:
                    r["period"] = f"FY {r['report_date'][:4]}"
                for r in quarterly:
                    # Determine quarter from report date
                    rd = datetime.strptime(r["report_date"], "%Y-%m-%d")
                    q = (rd.month - 1) // 3 + 1
                    r["period"] = f"{rd.year}-Q{q}"
                reports = annual + quarterly
            except Exception as e:
                logger.error(f"SEC EDGAR fetch failed for {ticker}: {e}")
                # Fallback to Yahoo Finance
                reports = self._fetch_yahoo_reports(ticker)
        else:
            # International stock: use Yahoo Finance
            reports = self._fetch_yahoo_reports(ticker)

        reports.sort(key=lambda x: x.get("filing_date", x.get("period", "")), reverse=True)
        return reports

    def _fetch_yahoo_reports(self, ticker: str) -> list[dict]:
        """Fetch financial data from Yahoo Finance and structure as reports."""
        reports = []
        summary = self.yf_fetcher.get_financial_summary(ticker)

        for report_data in summary.get("annual_reports", []):
            reports.append({
                "ticker": ticker,
                "type": "annual",
                "period": f"FY {report_data['period'][:4]}",
                "filing_date": report_data["period"],
                "report_date": report_data["period"],
                "content": json.dumps(report_data["data"], indent=2),
                "source": "yahoo",
            })

        for report_data in summary.get("quarterly_reports", []):
            reports.append({
                "ticker": ticker,
                "type": "quarterly",
                "period": report_data["period"][:10],
                "filing_date": report_data["period"],
                "report_date": report_data["period"],
                "content": json.dumps(report_data["data"], indent=2),
                "source": "yahoo",
            })

        return reports

    def _extract_segment_data(self, ticker: str, report: dict) -> dict:
        """Extract segment data from a report using LLM."""
        content = report.get("content", "")
        report_type = report.get("type", "annual")
        period = report.get("period", "unknown")
        source = report.get("source", "sec")

        if source == "yahoo":
            # Use Yahoo-specific extraction
            financial_data = json.loads(content) if isinstance(content, str) else content
            return self.llm.extract_segments_from_yahoo(ticker, {"period": period, "data": financial_data})
        else:
            # Use SEC filing extraction
            return self.llm.extract_segments(ticker, content, report_type, period)

    def run(self, tickers: list[str] = None, universe_file: str = None) -> dict:
        """
        Run the full Task 1 pipeline for all stocks.

        Args:
            tickers: Optional list of tickers. If None, loads from universe file.
            universe_file: Path to stock universe Excel/CSV.

        Returns:
            dict mapping ticker → result dict
        """
        if tickers is None:
            df = load_stock_universe(universe_file)
            tickers = df["Ticker"].tolist()

        logger.info(f"Starting Task 1 pipeline for {len(tickers)} stocks")
        results = {}

        for ticker in tqdm(tickers, desc="Task 1 Progress"):
            results[ticker] = self.process_single_stock(ticker)

        # Generate summary report
        self._generate_pipeline_report(results)

        return results

    def _generate_pipeline_report(self, results: dict):
        """Generate an overall pipeline execution report."""
        total = len(results)
        success = sum(1 for r in results.values() if r["segments_data"])
        failed = total - success

        report_lines = [
            "# Task 1 Pipeline Report",
            f"\n**Run Date**: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            f"**Total Stocks**: {total}",
            f"**Successful**: {success}",
            f"**Failed/No Data**: {failed}",
            "\n## Results by Stock\n",
            "| Ticker | Reports | Sankey Charts | Status |",
            "|--------|---------|---------------|--------|",
        ]

        for ticker, result in sorted(results.items()):
            n_segments = len(result["segments_data"])
            n_charts = len(result["sankey_figures"])
            status = "✅" if n_segments > 0 else "❌"
            errors = "; ".join(result["errors"][:2]) if result["errors"] else ""
            if errors:
                status = f"⚠️ {errors[:50]}"
            report_lines.append(f"| {ticker} | {n_segments} | {n_charts} | {status} |")

        report_path = PROJECT_ROOT / self.cfg["output"]["reports_dir"] / "task1_pipeline_report.md"
        report_path.write_text("\n".join(report_lines), encoding="utf-8")
        logger.info(f"Pipeline report saved: {report_path}")
