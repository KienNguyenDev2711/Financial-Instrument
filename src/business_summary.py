"""
Business Model Summary Generator.
Creates detailed Markdown reports for each company's business model
using LLM analysis of segment data.
"""

import json
import logging
from pathlib import Path

from src.config import get_config, PROJECT_ROOT
from src.llm_engine import LLMEngine

logger = logging.getLogger(__name__)


class BusinessSummaryGenerator:
    """Generates business model summary reports."""

    def __init__(self, llm_engine: LLMEngine = None):
        cfg = get_config()
        self.output_dir = PROJECT_ROOT / cfg["output"]["reports_dir"]
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.llm = llm_engine or LLMEngine()

    def generate_summary(self, ticker: str, all_segments_data: list[dict]) -> str:
        """
        Generate a comprehensive business model summary.

        Args:
            ticker: Stock ticker
            all_segments_data: List of segment extraction dicts across periods

        Returns:
            Markdown-formatted summary string
        """
        # Filter out empty or error entries
        valid_data = [d for d in all_segments_data if d.get("total_revenue", 0) > 0]

        if not valid_data:
            logger.warning(f"No valid segment data for {ticker}")
            return f"# {ticker}\n\nInsufficient data to generate business model summary."

        summary = self.llm.generate_business_summary(ticker, valid_data)

        # Save to file
        filepath = self.output_dir / f"{ticker}_business_summary.md"
        filepath.write_text(summary, encoding="utf-8")
        logger.info(f"Business summary saved: {filepath}")

        # Also save the raw data
        data_path = self.output_dir / f"{ticker}_segment_data.json"
        with open(data_path, "w", encoding="utf-8") as f:
            json.dump(valid_data, f, indent=2, default=str)

        return summary

    def generate_html_report(self, ticker: str, summary_md: str, all_segments_data: list[dict]) -> str:
        """Generate a nice HTML report combining summary and data."""
        # Simple Markdown-to-HTML (basic)
        html_body = self._md_to_html(summary_md)

        html = f"""<!DOCTYPE html>
<html>
<head>
    <title>{ticker} — Business Model Analysis</title>
    <style>
        body {{
            font-family: 'Segoe UI', Arial, sans-serif;
            max-width: 900px;
            margin: 0 auto;
            padding: 40px 20px;
            background: #fafafa;
            color: #333;
            line-height: 1.6;
        }}
        h1 {{ color: #1a1a2e; border-bottom: 3px solid #16213e; padding-bottom: 10px; }}
        h2 {{ color: #16213e; margin-top: 30px; }}
        h3 {{ color: #0f3460; }}
        table {{
            border-collapse: collapse;
            width: 100%;
            margin: 15px 0;
        }}
        th, td {{
            border: 1px solid #ddd;
            padding: 10px 12px;
            text-align: left;
        }}
        th {{ background: #16213e; color: white; }}
        tr:nth-child(even) {{ background: #f2f2f2; }}
        .meta {{
            color: #666;
            font-size: 0.9em;
            margin-bottom: 30px;
        }}
        .segment-data {{
            background: #fff;
            border: 1px solid #e0e0e0;
            border-radius: 8px;
            padding: 20px;
            margin: 20px 0;
        }}
    </style>
</head>
<body>
    <h1>{ticker} — Business Model Analysis</h1>
    <p class="meta">Generated from {len(all_segments_data)} financial reports</p>
    {html_body}

    <div class="segment-data">
        <h2>Raw Segment Data</h2>
        <pre style="overflow-x: auto; font-size: 0.85em;">
{json.dumps(all_segments_data, indent=2, default=str)}
        </pre>
    </div>
</body>
</html>"""

        filepath = self.output_dir / f"{ticker}_business_report.html"
        filepath.write_text(html, encoding="utf-8")
        logger.info(f"HTML report saved: {filepath}")
        return html

    @staticmethod
    def _md_to_html(md: str) -> str:
        """Basic Markdown to HTML conversion."""
        import re
        html = md

        # Headers
        html = re.sub(r"^### (.+)$", r"<h3>\1</h3>", html, flags=re.MULTILINE)
        html = re.sub(r"^## (.+)$", r"<h2>\1</h2>", html, flags=re.MULTILINE)
        html = re.sub(r"^# (.+)$", r"<h1>\1</h1>", html, flags=re.MULTILINE)

        # Bold and italic
        html = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", html)
        html = re.sub(r"\*(.+?)\*", r"<em>\1</em>", html)

        # Simple table detection (pipe tables)
        lines = html.split("\n")
        in_table = False
        new_lines = []
        for line in lines:
            stripped = line.strip()
            if "|" in stripped and stripped.startswith("|"):
                if not in_table:
                    new_lines.append("<table>")
                    in_table = True
                # Skip separator lines
                if re.match(r"^\|[\s\-:|]+\|$", stripped):
                    continue
                cells = [c.strip() for c in stripped.split("|")[1:-1]]
                tag = "th" if not any("<td>" in l for l in new_lines[-3:] if "<t" in l) else "td"
                # After first row, use td
                if new_lines and "<th>" in "\n".join(new_lines[-5:]):
                    tag = "td"
                row = "<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>"
                new_lines.append(row)
            else:
                if in_table:
                    new_lines.append("</table>")
                    in_table = False
                if stripped:
                    if not stripped.startswith("<h") and not stripped.startswith("<"):
                        new_lines.append(f"<p>{stripped}</p>")
                    else:
                        new_lines.append(stripped)

        if in_table:
            new_lines.append("</table>")

        return "\n".join(new_lines)
