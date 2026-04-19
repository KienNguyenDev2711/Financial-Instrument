"""
SEC EDGAR Filing Fetcher.
Downloads 10-K (annual) and 10-Q (quarterly) filings for US stocks.
Respects SEC rate limits and caching.
"""

import json
import time
import re
import requests
import logging
from pathlib import Path
from datetime import datetime, timedelta
from bs4 import BeautifulSoup

from src.config import get_config, get_sec_user_agent, PROJECT_ROOT

logger = logging.getLogger(__name__)


class SECEdgarFetcher:
    """Fetches and caches SEC EDGAR filings (10-K, 10-Q)."""

    def __init__(self):
        cfg = get_config()
        self.user_agent = get_sec_user_agent()
        self.headers = {
            "User-Agent": self.user_agent,
            "Accept-Encoding": "gzip, deflate",
        }
        self.rate_limit = 1.0 / cfg["sec_edgar"]["rate_limit_per_second"]
        self.years_back = cfg["sec_edgar"]["years_back"]
        self.cache_dir = PROJECT_ROOT / cfg["output"]["data_dir"] / "filings"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._last_request_time = 0.0

    def _throttle(self):
        """Enforce SEC rate limit."""
        elapsed = time.time() - self._last_request_time
        if elapsed < self.rate_limit:
            time.sleep(self.rate_limit - elapsed)
        self._last_request_time = time.time()

    def _get(self, url: str) -> requests.Response:
        """Make a throttled GET request to SEC."""
        self._throttle()
        resp = requests.get(url, headers=self.headers, timeout=30)
        resp.raise_for_status()
        return resp

    def get_cik(self, ticker: str) -> str:
        """Look up the CIK number for a ticker via SEC company tickers JSON."""
        cache_file = self.cache_dir / "cik_mapping.json"

        if cache_file.exists():
            with open(cache_file, "r") as f:
                mapping = json.load(f)
            if ticker.upper() in mapping:
                return mapping[ticker.upper()]

        # Fetch the SEC company tickers JSON
        url = "https://www.sec.gov/files/company_tickers.json"
        resp = self._get(url)
        data = resp.json()

        mapping = {}
        for entry in data.values():
            t = entry.get("ticker", "").upper()
            cik = str(entry.get("cik_str", ""))
            if t and cik:
                mapping[t] = cik.zfill(10)

        # Cache the mapping
        with open(cache_file, "w") as f:
            json.dump(mapping, f)

        if ticker.upper() not in mapping:
            raise ValueError(f"CIK not found for ticker: {ticker}")

        return mapping[ticker.upper()]

    def get_filings_index(self, cik: str, filing_type: str, count: int = 20) -> list[dict]:
        """
        Get filing index from SEC EDGAR EFTS API.
        Returns list of dicts with keys: accessionNumber, filingDate, primaryDocument, etc.
        """
        url = (
            f"https://efts.sec.gov/LATEST/search-index"
            f"?q=%22{filing_type}%22&dateRange=custom"
            f"&startdt={(datetime.now() - timedelta(days=365 * (self.years_back + 1))).strftime('%Y-%m-%d')}"
            f"&enddt={datetime.now().strftime('%Y-%m-%d')}"
            f"&forms={filing_type}"
        )

        # Use the submissions API instead (more reliable)
        submissions_url = f"https://data.sec.gov/submissions/CIK{cik}.json"
        resp = self._get(submissions_url)
        data = resp.json()

        filings = []
        recent = data.get("filings", {}).get("recent", {})
        if not recent:
            return filings

        forms = recent.get("form", [])
        dates = recent.get("filingDate", [])
        accessions = recent.get("accessionNumber", [])
        primary_docs = recent.get("primaryDocument", [])
        report_dates = recent.get("reportDate", [])

        cutoff_date = (datetime.now() - timedelta(days=365 * (self.years_back + 1))).strftime("%Y-%m-%d")

        for i, form in enumerate(forms):
            if form == filing_type and dates[i] >= cutoff_date:
                filings.append({
                    "form": form,
                    "filingDate": dates[i],
                    "accessionNumber": accessions[i],
                    "primaryDocument": primary_docs[i] if i < len(primary_docs) else "",
                    "reportDate": report_dates[i] if i < len(report_dates) else dates[i],
                })

        # Sort by date descending, limit
        filings.sort(key=lambda x: x["filingDate"], reverse=True)
        return filings[:count]

    def download_filing(self, cik: str, accession_number: str, primary_document: str) -> str:
        """
        Download a specific filing document. Returns the text content.
        Caches locally.
        """
        # Clean accession number for URL
        acc_clean = accession_number.replace("-", "")
        cache_file = self.cache_dir / f"{cik}_{accession_number}_{primary_document}".replace("/", "_")

        if cache_file.exists():
            logger.debug(f"Cache hit: {cache_file.name}")
            return cache_file.read_text(encoding="utf-8", errors="replace")

        url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc_clean}/{primary_document}"
        logger.info(f"Downloading filing: {url}")
        resp = self._get(url)

        content = resp.text
        # Extract text from HTML if needed
        if primary_document.endswith(".htm") or primary_document.endswith(".html"):
            content = self._extract_text_from_html(content)

        cache_file.write_text(content, encoding="utf-8")
        return content

    def _extract_text_from_html(self, html: str) -> str:
        """Extract readable text from HTML filing."""
        soup = BeautifulSoup(html, "lxml")

        # Remove script and style elements
        for tag in soup(["script", "style", "meta", "link"]):
            tag.decompose()

        text = soup.get_text(separator="\n")
        # Clean up whitespace
        lines = [line.strip() for line in text.splitlines()]
        text = "\n".join(line for line in lines if line)

        return text

    def fetch_annual_reports(self, ticker: str) -> list[dict]:
        """
        Fetch 10-K annual reports for a US stock.
        Returns list of dicts: {filing_date, report_date, content, accession}
        """
        cik = self.get_cik(ticker)
        filings_meta = self.get_filings_index(cik, "10-K", count=self.years_back + 1)

        results = []
        for meta in filings_meta[:self.years_back]:
            try:
                content = self.download_filing(
                    cik, meta["accessionNumber"], meta["primaryDocument"]
                )
                results.append({
                    "ticker": ticker,
                    "type": "10-K",
                    "filing_date": meta["filingDate"],
                    "report_date": meta["reportDate"],
                    "accession": meta["accessionNumber"],
                    "content": content,
                })
            except Exception as e:
                logger.error(f"Error downloading 10-K for {ticker}: {e}")

        logger.info(f"Fetched {len(results)} annual reports for {ticker}")
        return results

    def fetch_quarterly_reports(self, ticker: str) -> list[dict]:
        """
        Fetch 10-Q quarterly reports for a US stock.
        Returns list of dicts: {filing_date, report_date, content, accession}
        """
        cik = self.get_cik(ticker)
        filings_meta = self.get_filings_index(cik, "10-Q", count=self.years_back * 4 + 2)

        results = []
        for meta in filings_meta[:self.years_back * 4]:
            try:
                content = self.download_filing(
                    cik, meta["accessionNumber"], meta["primaryDocument"]
                )
                results.append({
                    "ticker": ticker,
                    "type": "10-Q",
                    "filing_date": meta["filingDate"],
                    "report_date": meta["reportDate"],
                    "accession": meta["accessionNumber"],
                    "content": content,
                })
            except Exception as e:
                logger.error(f"Error downloading 10-Q for {ticker}: {e}")

        logger.info(f"Fetched {len(results)} quarterly reports for {ticker}")
        return results

    def fetch_all_reports(self, ticker: str) -> list[dict]:
        """Fetch both annual and quarterly reports for a ticker."""
        annual = self.fetch_annual_reports(ticker)
        quarterly = self.fetch_quarterly_reports(ticker)
        all_reports = annual + quarterly
        all_reports.sort(key=lambda x: x["filing_date"], reverse=True)
        return all_reports
