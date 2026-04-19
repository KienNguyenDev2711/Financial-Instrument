"""
LLM Analysis Engine.
Uses OpenAI GPT-4o to extract structured financial data from SEC filings
and Yahoo Finance data. Supports both segment extraction (Task 1) and
competitive advantage scoring (Task 2).
"""

import json
import time
import logging
from openai import OpenAI

from src.config import get_openai_api_key, get_openai_model, get_config

logger = logging.getLogger(__name__)


class LLMEngine:
    """OpenAI GPT-based analysis engine for financial reports."""

    def __init__(self):
        cfg = get_config()["llm"]
        self.client = OpenAI(api_key=get_openai_api_key())
        self.model = get_openai_model()
        self.temperature = cfg["temperature"]
        self.max_tokens = cfg["max_tokens"]
        self.retry_attempts = cfg["retry_attempts"]
        self.retry_delay = cfg["retry_delay_seconds"]

    def _call_llm(self, system_prompt: str, user_prompt: str) -> str:
        """Make a robust LLM call with retries."""
        for attempt in range(self.retry_attempts):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                return response.choices[0].message.content.strip()
            except Exception as e:
                logger.warning(f"LLM call attempt {attempt + 1} failed: {e}")
                if attempt < self.retry_attempts - 1:
                    time.sleep(self.retry_delay * (attempt + 1))
                else:
                    raise

    def _parse_json_response(self, text: str) -> dict:
        """Extract JSON from LLM response (handles markdown code blocks)."""
        # Try to find JSON in code blocks
        if "```json" in text:
            start = text.index("```json") + 7
            end = text.index("```", start)
            text = text[start:end].strip()
        elif "```" in text:
            start = text.index("```") + 3
            end = text.index("```", start)
            text = text[start:end].strip()

        return json.loads(text)

    # ================================================================
    #  TASK 1: Segment Extraction for Sankey Charts
    # ================================================================

    def extract_segments(self, ticker: str, report_content: str, report_type: str, period: str) -> dict:
        """
        Extract revenue and earnings by business segment from a filing.

        Returns:
        {
            "ticker": "MSFT",
            "period": "2024-Q4",
            "total_revenue": 62020,
            "segments": [
                {
                    "name": "Intelligent Cloud",
                    "revenue": 28520,
                    "operating_income": 12500
                },
                ...
            ],
            "cost_breakdown": {
                "cost_of_revenue": 19500,
                "research_and_development": 7500,
                "selling_general_admin": 5800,
                "other_expenses": 500
            },
            "operating_income": 28720,
            "net_income": 22000,
            "taxes": 4200,
            "interest_expense": 520,
            "interest_income": 2100
        }
        """
        # Truncate very long reports to fit context window
        max_chars = 80000
        content_truncated = report_content[:max_chars] if len(report_content) > max_chars else report_content

        system_prompt = """You are a senior financial analyst. Extract structured segment-level financial data from the provided filing.

You MUST return ONLY valid JSON with this exact structure:
{
    "ticker": "<TICKER>",
    "period": "<PERIOD>",
    "total_revenue": <number in millions>,
    "segments": [
        {
            "name": "<segment name>",
            "revenue": <number in millions>,
            "operating_income": <number in millions or null if not available>
        }
    ],
    "cost_breakdown": {
        "cost_of_revenue": <number in millions>,
        "research_and_development": <number in millions or 0>,
        "selling_general_admin": <number in millions>,
        "other_expenses": <number in millions or 0>
    },
    "operating_income": <number in millions>,
    "net_income": <number in millions>,
    "taxes": <number in millions>,
    "interest_expense": <number in millions or 0>,
    "interest_income": <number in millions or 0>
}

Rules:
- All monetary values in MILLIONS (USD or local currency).
- Include ALL business segments reported. Do NOT aggregate or skip segments.
- If segment operating income is not explicitly reported, set it to null.
- For quarterly reports (10-Q), extract the CURRENT QUARTER data, not year-to-date.
- If you cannot find segment data, create a single segment called "Total" with the overall revenue.
- Be precise with the numbers. Extract exact figures from the filing.
"""

        user_prompt = f"""Ticker: {ticker}
Report Type: {report_type}
Period: {period}

Filing Content:
{content_truncated}
"""

        raw = self._call_llm(system_prompt, user_prompt)
        try:
            return self._parse_json_response(raw)
        except json.JSONDecodeError:
            logger.error(f"Failed to parse segment JSON for {ticker} {period}. Raw: {raw[:500]}")
            return {
                "ticker": ticker,
                "period": period,
                "total_revenue": 0,
                "segments": [],
                "cost_breakdown": {},
                "operating_income": 0,
                "net_income": 0,
                "taxes": 0,
                "interest_expense": 0,
                "interest_income": 0,
                "parse_error": True,
            }

    def generate_business_summary(self, ticker: str, all_segments_data: list[dict]) -> str:
        """
        Generate a detailed business model summary based on extracted segment data.
        """
        system_prompt = """You are a senior equity research analyst. Write a clear, detailed summary of the company's business model based on the provided segment-level financial data across multiple periods.

Your summary MUST include:
1. **Business Overview**: What the company does and its core business model.
2. **Revenue Segments**: Detailed description of each business segment, what it includes, and its revenue contribution.
3. **Revenue Trends**: How segment revenues have changed over time (growth rates, shifts in mix).
4. **Profitability Analysis**: Operating margins by segment (if available), cost structure.
5. **Key Observations**: Notable trends, risks, or opportunities visible in the data.

Format as clean Markdown. Use tables where appropriate. Be specific with numbers and percentages."""

        user_prompt = f"""Ticker: {ticker}

Segment data across periods:
{json.dumps(all_segments_data, indent=2, default=str)}
"""

        return self._call_llm(system_prompt, user_prompt)

    # ================================================================
    #  TASK 2: Competitive Advantage Scoring
    # ================================================================

    def extract_competitive_scores(self, ticker: str, report_content: str, period: str) -> dict:
        """
        Extract competitive advantage scores from a filing.

        Returns:
        {
            "ticker": "MSFT",
            "period": "2024-Q4",
            "scores": {
                "pricing_power": 8,
                "innovation_ip": 9,
                "customer_stickiness": 9,
                "margin_resilience": 8,
                "market_leadership": 9,
                "brand_strength": 9
            },
            "reasoning": {
                "pricing_power": "Strong cloud pricing power with ...",
                ...
            }
        }
        """
        max_chars = 80000
        content_truncated = report_content[:max_chars] if len(report_content) > max_chars else report_content

        system_prompt = """You are a systematic equity investor analyzing competitive advantages from financial reports.

Score the company on each dimension from 1 (very weak) to 10 (exceptionally strong).

Return ONLY valid JSON:
{
    "ticker": "<TICKER>",
    "period": "<PERIOD>",
    "scores": {
        "pricing_power": <1-10>,
        "innovation_ip": <1-10>,
        "customer_stickiness": <1-10>,
        "margin_resilience": <1-10>,
        "market_leadership": <1-10>,
        "brand_strength": <1-10>
    },
    "reasoning": {
        "pricing_power": "<1-2 sentence justification>",
        "innovation_ip": "<1-2 sentence justification>",
        "customer_stickiness": "<1-2 sentence justification>",
        "margin_resilience": "<1-2 sentence justification>",
        "market_leadership": "<1-2 sentence justification>",
        "brand_strength": "<1-2 sentence justification>"
    }
}

Scoring guidelines:
- **Pricing Power** (1-10): Can the company raise prices without losing demand? Look for evidence of price increases, premium positioning, inelastic demand.
- **Innovation / IP** (1-10): R&D strength, patents, technological differentiation, new product pipeline.
- **Customer Stickiness** (1-10): Switching costs, retention rates, recurring revenue, long-term contracts.
- **Margin Resilience** (1-10): Stability of margins despite cost pressure, operating leverage, scale advantages.
- **Market Leadership** (1-10): Market share position, competitive dynamics, barriers to entry.
- **Brand Strength** (1-10): Brand recognition, loyalty, premium positioning, reputation moat.

Be rigorous and data-driven. Base scores on evidence in the filing, not general knowledge."""

        user_prompt = f"""Ticker: {ticker}
Period: {period}

Filing Content:
{content_truncated}
"""

        raw = self._call_llm(system_prompt, user_prompt)
        try:
            return self._parse_json_response(raw)
        except json.JSONDecodeError:
            logger.error(f"Failed to parse scoring JSON for {ticker} {period}. Raw: {raw[:500]}")
            return {
                "ticker": ticker,
                "period": period,
                "scores": {
                    "pricing_power": 5,
                    "innovation_ip": 5,
                    "customer_stickiness": 5,
                    "margin_resilience": 5,
                    "market_leadership": 5,
                    "brand_strength": 5,
                },
                "reasoning": {},
                "parse_error": True,
            }

    def extract_segments_from_yahoo(self, ticker: str, financial_data: dict) -> dict:
        """
        Use LLM to structure Yahoo Finance data into segment format for international stocks.
        """
        system_prompt = """You are a financial analyst. The following financial data comes from Yahoo Finance for an international stock.
Structure it into the same JSON format as a segment analysis.

Return ONLY valid JSON:
{
    "ticker": "<TICKER>",
    "period": "<PERIOD>",
    "total_revenue": <number in millions>,
    "segments": [
        {
            "name": "<segment or line item name>",
            "revenue": <number in millions>,
            "operating_income": <number in millions or null>
        }
    ],
    "cost_breakdown": {
        "cost_of_revenue": <number in millions>,
        "research_and_development": <number in millions or 0>,
        "selling_general_admin": <number in millions>,
        "other_expenses": <number in millions or 0>
    },
    "operating_income": <number in millions>,
    "net_income": <number in millions>,
    "taxes": <number in millions>,
    "interest_expense": <number in millions or 0>,
    "interest_income": <number in millions or 0>
}

Note: Yahoo Finance may not provide segment breakdowns. If segment data is not available,
create a single segment named "Total Operations" with the overall revenue.
All values should be in millions."""

        user_prompt = f"""Ticker: {ticker}

Financial Data:
{json.dumps(financial_data, indent=2, default=str)}
"""

        raw = self._call_llm(system_prompt, user_prompt)
        try:
            return self._parse_json_response(raw)
        except json.JSONDecodeError:
            logger.error(f"Failed to parse Yahoo segment JSON for {ticker}")
            return {
                "ticker": ticker,
                "period": "unknown",
                "total_revenue": 0,
                "segments": [],
                "cost_breakdown": {},
                "operating_income": 0,
                "net_income": 0,
                "taxes": 0,
                "interest_expense": 0,
                "interest_income": 0,
                "parse_error": True,
            }

    def score_from_yahoo_data(self, ticker: str, financial_data: dict, period: str) -> dict:
        """
        Extract competitive advantage scores from Yahoo Finance data (for international stocks).
        """
        system_prompt = """You are a systematic equity investor. Based on the financial data provided (from Yahoo Finance),
score the company's competitive advantages. You have less textual information than from an SEC filing,
so base your scores primarily on financial metrics (margins, growth, consistency).

Return ONLY valid JSON:
{
    "ticker": "<TICKER>",
    "period": "<PERIOD>",
    "scores": {
        "pricing_power": <1-10>,
        "innovation_ip": <1-10>,
        "customer_stickiness": <1-10>,
        "margin_resilience": <1-10>,
        "market_leadership": <1-10>,
        "brand_strength": <1-10>
    },
    "reasoning": {
        "pricing_power": "<1-2 sentence justification>",
        "innovation_ip": "<1-2 sentence justification>",
        "customer_stickiness": "<1-2 sentence justification>",
        "margin_resilience": "<1-2 sentence justification>",
        "market_leadership": "<1-2 sentence justification>",
        "brand_strength": "<1-2 sentence justification>"
    }
}"""

        user_prompt = f"""Ticker: {ticker}
Period: {period}

Financial Data:
{json.dumps(financial_data, indent=2, default=str)}
"""

        raw = self._call_llm(system_prompt, user_prompt)
        try:
            return self._parse_json_response(raw)
        except json.JSONDecodeError:
            logger.error(f"Failed to parse Yahoo scoring JSON for {ticker}")
            return {
                "ticker": ticker,
                "period": period,
                "scores": {dim: 5 for dim in get_config()["scoring"]["dimensions"]},
                "reasoning": {},
                "parse_error": True,
            }
