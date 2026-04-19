"""
Sankey Chart Generator.
Creates interactive, zoomable Sankey diagrams showing revenue flow
from segments through costs to net income, using Plotly.
"""

import json
import logging
from pathlib import Path

import plotly.graph_objects as go

from src.config import get_config, PROJECT_ROOT

logger = logging.getLogger(__name__)


class SankeyGenerator:
    """Generates interactive Sankey charts from segment financial data."""

    # Color palette for segments and cost items
    SEGMENT_COLORS = [
        "rgba(31, 119, 180, 0.8)",   # blue
        "rgba(255, 127, 14, 0.8)",   # orange
        "rgba(44, 160, 44, 0.8)",    # green
        "rgba(214, 39, 40, 0.8)",    # red
        "rgba(148, 103, 189, 0.8)",  # purple
        "rgba(140, 86, 75, 0.8)",    # brown
        "rgba(227, 119, 194, 0.8)",  # pink
        "rgba(127, 127, 127, 0.8)",  # gray
        "rgba(188, 189, 34, 0.8)",   # olive
        "rgba(23, 190, 207, 0.8)",   # teal
    ]

    COST_COLORS = {
        "cost_of_revenue": "rgba(255, 99, 71, 0.6)",
        "research_and_development": "rgba(65, 105, 225, 0.6)",
        "selling_general_admin": "rgba(255, 165, 0, 0.6)",
        "other_expenses": "rgba(169, 169, 169, 0.6)",
    }

    INCOME_COLOR = "rgba(34, 139, 34, 0.7)"
    TAX_COLOR = "rgba(220, 20, 60, 0.6)"
    INTEREST_COLOR = "rgba(255, 215, 0, 0.6)"

    def __init__(self):
        cfg = get_config()
        self.output_dir = PROJECT_ROOT / cfg["output"]["sankey_dir"]
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def create_sankey(self, data: dict, save_html: bool = True) -> go.Figure:
        """
        Create an interactive Sankey chart from segment data.

        Args:
            data: Dict from LLM extraction with segments, costs, income, etc.
            save_html: Whether to save as HTML file.

        Returns:
            plotly Figure object.
        """
        ticker = data.get("ticker", "UNKNOWN")
        period = data.get("period", "")
        segments = data.get("segments", [])
        costs = data.get("cost_breakdown", {})
        total_revenue = data.get("total_revenue", 0)
        operating_income = data.get("operating_income", 0)
        net_income = data.get("net_income", 0)
        taxes = data.get("taxes", 0)
        interest_expense = data.get("interest_expense", 0)
        interest_income = data.get("interest_income", 0)

        if not segments and total_revenue > 0:
            segments = [{"name": "Total Revenue", "revenue": total_revenue, "operating_income": operating_income}]

        # ============================================================
        # Build node labels and link arrays
        # ============================================================
        nodes = []
        node_colors = []
        sources = []
        targets = []
        values = []
        link_colors = []

        # --- Layer 0: Individual Segments ---
        segment_indices = []
        for i, seg in enumerate(segments):
            nodes.append(f"{seg['name']}")
            color = self.SEGMENT_COLORS[i % len(self.SEGMENT_COLORS)]
            node_colors.append(color)
            segment_indices.append(len(nodes) - 1)

        # --- Layer 1: Total Revenue ---
        total_rev_idx = len(nodes)
        nodes.append(f"Total Revenue\n${total_revenue:,.0f}M")
        node_colors.append("rgba(70, 130, 180, 0.9)")

        # Links: Segments → Total Revenue
        for i, seg in enumerate(segments):
            rev = seg.get("revenue", 0) or 0
            if rev > 0:
                sources.append(segment_indices[i])
                targets.append(total_rev_idx)
                values.append(abs(rev))
                link_colors.append(self.SEGMENT_COLORS[i % len(self.SEGMENT_COLORS)].replace("0.8", "0.4"))

        # --- Layer 2: Cost Items ---
        cost_labels = {
            "cost_of_revenue": "Cost of Revenue",
            "research_and_development": "R&D",
            "selling_general_admin": "SG&A",
            "other_expenses": "Other Expenses",
        }

        total_costs = 0
        for key, label in cost_labels.items():
            val = costs.get(key, 0) or 0
            if val > 0:
                cost_idx = len(nodes)
                nodes.append(f"{label}\n${val:,.0f}M")
                node_colors.append(self.COST_COLORS.get(key, "rgba(169, 169, 169, 0.6)"))

                sources.append(total_rev_idx)
                targets.append(cost_idx)
                values.append(abs(val))
                link_colors.append(self.COST_COLORS.get(key, "rgba(169, 169, 169, 0.3)").replace("0.6", "0.3"))
                total_costs += val

        # --- Layer 2 → Layer 3: Operating Income ---
        oi_idx = len(nodes)
        nodes.append(f"Operating Income\n${operating_income:,.0f}M")
        node_colors.append(self.INCOME_COLOR)

        oi_value = abs(operating_income) if operating_income != 0 else max(total_revenue - total_costs, 0)
        if oi_value > 0:
            sources.append(total_rev_idx)
            targets.append(oi_idx)
            values.append(oi_value)
            link_colors.append("rgba(34, 139, 34, 0.3)")

        # --- Layer 3 → Layer 4: Taxes, Interest, Net Income ---
        if taxes and abs(taxes) > 0:
            tax_idx = len(nodes)
            nodes.append(f"Taxes\n${abs(taxes):,.0f}M")
            node_colors.append(self.TAX_COLOR)
            sources.append(oi_idx)
            targets.append(tax_idx)
            values.append(abs(taxes))
            link_colors.append("rgba(220, 20, 60, 0.3)")

        if interest_expense and abs(interest_expense) > 0:
            int_exp_idx = len(nodes)
            nodes.append(f"Interest Expense\n${abs(interest_expense):,.0f}M")
            node_colors.append(self.INTEREST_COLOR)
            sources.append(oi_idx)
            targets.append(int_exp_idx)
            values.append(abs(interest_expense))
            link_colors.append("rgba(255, 215, 0, 0.3)")

        if interest_income and abs(interest_income) > 0:
            int_inc_idx = len(nodes)
            nodes.append(f"Interest Income\n${abs(interest_income):,.0f}M")
            node_colors.append("rgba(0, 128, 0, 0.6)")
            # Interest income flows INTO operating income area
            sources.append(int_inc_idx)
            targets.append(oi_idx)
            values.append(abs(interest_income))
            link_colors.append("rgba(0, 128, 0, 0.3)")

        ni_idx = len(nodes)
        nodes.append(f"Net Income\n${net_income:,.0f}M")
        node_colors.append("rgba(0, 100, 0, 0.9)")

        if abs(net_income) > 0:
            sources.append(oi_idx)
            targets.append(ni_idx)
            values.append(abs(net_income))
            link_colors.append("rgba(0, 100, 0, 0.3)")

        # ============================================================
        # Create the Plotly Sankey figure
        # ============================================================
        fig = go.Figure(data=[go.Sankey(
            arrangement="snap",
            node=dict(
                pad=20,
                thickness=25,
                line=dict(color="rgba(0,0,0,0.3)", width=1),
                label=nodes,
                color=node_colors,
                hovertemplate="%{label}<extra></extra>",
            ),
            link=dict(
                source=sources,
                target=targets,
                value=values,
                color=link_colors,
                hovertemplate="<b>%{source.label}</b> → <b>%{target.label}</b><br>"
                              "Value: $%{value:,.0f}M<extra></extra>",
            ),
        )])

        fig.update_layout(
            title=dict(
                text=f"<b>{ticker}</b> — Financial Flow ({period})",
                font=dict(size=20),
            ),
            font=dict(size=12, family="Arial"),
            height=700,
            width=1200,
            paper_bgcolor="white",
            plot_bgcolor="white",
            margin=dict(l=30, r=30, t=60, b=30),
        )

        if save_html:
            filename = f"{ticker}_{period.replace(' ', '_').replace('/', '-')}_sankey.html"
            filepath = self.output_dir / filename
            fig.write_html(
                str(filepath),
                include_plotlyjs=True,
                full_html=True,
                config={
                    "displayModeBar": True,
                    "scrollZoom": True,
                    "responsive": True,
                },
            )
            logger.info(f"Sankey chart saved: {filepath}")

        return fig

    def create_multi_period_sankey(self, all_data: list[dict], ticker: str) -> list[go.Figure]:
        """
        Create Sankey charts for multiple periods for a single stock.
        Returns list of figures.
        """
        figures = []
        for data in all_data:
            if data.get("total_revenue", 0) > 0:
                fig = self.create_sankey(data)
                figures.append(fig)

        # Also create a combined HTML page with all periods
        if figures:
            self._create_combined_html(figures, ticker, all_data)

        return figures

    def _create_combined_html(self, figures: list[go.Figure], ticker: str, all_data: list[dict]):
        """Create a single HTML page with all Sankey charts for a stock."""
        html_parts = [
            "<!DOCTYPE html>",
            "<html><head>",
            f"<title>{ticker} — Financial Sankey Charts</title>",
            '<script src="https://cdn.plot.ly/plotly-latest.min.js"></script>',
            "<style>",
            "body { font-family: Arial, sans-serif; margin: 20px; background: #f5f5f5; }",
            "h1 { color: #333; text-align: center; }",
            ".chart-container { background: white; margin: 20px auto; padding: 20px; "
            "border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); max-width: 1300px; }",
            "h2 { color: #555; }",
            "</style>",
            "</head><body>",
            f"<h1>{ticker} — Revenue Flow Analysis</h1>",
        ]

        for i, (fig, data) in enumerate(zip(figures, all_data)):
            period = data.get("period", f"Period {i+1}")
            div_id = f"chart_{i}"
            html_parts.append(f'<div class="chart-container">')
            html_parts.append(f"<h2>{period}</h2>")
            html_parts.append(f'<div id="{div_id}"></div>')

            # Get the plotly JSON data
            fig_json = fig.to_json()
            html_parts.append(f"<script>")
            html_parts.append(f"var data_{i} = {fig_json};")
            html_parts.append(
                f'Plotly.newPlot("{div_id}", data_{i}.data, data_{i}.layout, '
                f'{{responsive: true, scrollZoom: true, displayModeBar: true}});'
            )
            html_parts.append(f"</script>")
            html_parts.append("</div>")

        html_parts.append("</body></html>")

        filepath = self.output_dir / f"{ticker}_all_periods_sankey.html"
        filepath.write_text("\n".join(html_parts), encoding="utf-8")
        logger.info(f"Combined Sankey page saved: {filepath}")
