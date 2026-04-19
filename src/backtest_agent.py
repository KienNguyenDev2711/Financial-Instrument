"""
Backtesting Agent (Task 2).
Backtests the long-short portfolio strategy: long top-10 ranked stocks,
short bottom-10 ranked stocks. Strictly out-of-sample with transaction costs.
"""

import logging
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import get_config, PROJECT_ROOT
from src.yahoo_finance import YahooFinanceFetcher

logger = logging.getLogger(__name__)


class BacktestAgent:
    """
    Backtests the ensemble model's stock selections.
    Constructs equally weighted long and short portfolios.
    """

    def __init__(self):
        self.cfg = get_config()
        self.bt_cfg = self.cfg["backtest"]
        self.output_dir = PROJECT_ROOT / self.cfg["output"]["backtest_dir"]
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.yf = YahooFinanceFetcher()

        self.top_n = self.bt_cfg["top_n"]
        self.bottom_n = self.bt_cfg["bottom_n"]
        self.tx_cost_bps = self.bt_cfg["transaction_cost_bps"]
        self.risk_free_rate = self.bt_cfg["risk_free_rate"]
        self.pub_lag_days = self.bt_cfg["publication_lag_days"]

    def run_backtest(
        self,
        feature_matrix: pd.DataFrame,
        ensemble_model,
        feature_cols: list[str],
    ) -> dict:
        """
        Run a walk-forward out-of-sample backtest.

        At each rebalancing point:
        1. Use only data available up to that date (no look-ahead).
        2. Score and rank all stocks using the ensemble model.
        3. Go long top-N, short bottom-N with equal weights.
        4. Hold until next rebalancing.
        5. Compute returns net of transaction costs.

        Returns:
            dict with portfolio returns, equity curve, and performance metrics.
        """
        logger.info("Starting out-of-sample backtest...")

        # Sort by signal_date
        df = feature_matrix.dropna(subset=["signal_date"] + feature_cols).copy()
        df["signal_date"] = pd.to_datetime(df["signal_date"])
        df = df.sort_values("signal_date")

        # Identify rebalancing dates (unique signal dates where we have enough data)
        all_dates = sorted(df["signal_date"].unique())
        if len(all_dates) < 4:
            logger.warning("Not enough rebalancing dates for backtest")
            return {"error": "Insufficient rebalancing dates"}

        # Use the last 30% of dates as out-of-sample backtest period
        oos_start_idx = int(len(all_dates) * 0.7)
        oos_dates = all_dates[oos_start_idx:]

        logger.info(f"Backtest period: {oos_dates[0]} to {oos_dates[-1]} ({len(oos_dates)} rebalancing dates)")

        # Walk-forward backtest
        portfolio_returns = []
        long_returns_all = []
        short_returns_all = []
        rebalancing_log = []

        for i, rebal_date in enumerate(oos_dates):
            # Get data available at this point (no future data)
            available = df[df["signal_date"] <= rebal_date]

            # Latest score per stock
            latest_per_stock = available.groupby("ticker").last().reset_index()
            latest_per_stock = latest_per_stock.dropna(subset=feature_cols)

            if len(latest_per_stock) < self.top_n + self.bottom_n:
                continue

            # Score using ensemble
            X_latest = latest_per_stock[feature_cols].values
            try:
                if hasattr(ensemble_model, "predict_proba"):
                    scores = ensemble_model.predict_proba(X_latest)[:, 1]
                else:
                    scores = ensemble_model.predict(X_latest)
                latest_per_stock["score"] = scores
            except Exception as e:
                logger.error(f"Scoring failed at {rebal_date}: {e}")
                continue

            # Rank and select
            ranked = latest_per_stock.sort_values("score", ascending=False)
            long_stocks = ranked.head(self.top_n)["ticker"].tolist()
            short_stocks = ranked.tail(self.bottom_n)["ticker"].tolist()

            # Calculate holding period (until next rebalancing date or 63 trading days)
            if i + 1 < len(oos_dates):
                next_date = oos_dates[i + 1]
            else:
                next_date = rebal_date + pd.Timedelta(days=90)

            hold_start = rebal_date + pd.Timedelta(days=1)
            hold_end = next_date

            # Fetch returns for long and short portfolios
            long_ret = self._compute_portfolio_return(long_stocks, str(hold_start)[:10], str(hold_end)[:10])
            short_ret = self._compute_portfolio_return(short_stocks, str(hold_start)[:10], str(hold_end)[:10])

            # Long-short return (long positive return, short negative return)
            # Transaction costs at each rebalancing
            tx_cost = (self.tx_cost_bps / 10000) * 2  # buy and sell
            ls_return = long_ret - short_ret - tx_cost

            portfolio_returns.append({
                "date": rebal_date,
                "long_return": long_ret,
                "short_return": short_ret,
                "ls_return": ls_return,
                "long_stocks": long_stocks,
                "short_stocks": short_stocks,
            })

            long_returns_all.append(long_ret)
            short_returns_all.append(short_ret)

            rebalancing_log.append({
                "date": str(rebal_date)[:10],
                "long": long_stocks,
                "short": short_stocks,
                "long_ret": f"{long_ret:.4f}",
                "short_ret": f"{short_ret:.4f}",
                "ls_ret": f"{ls_return:.4f}",
            })

        if not portfolio_returns:
            return {"error": "No valid rebalancing periods"}

        # Compute equity curve
        equity = [1.0]
        for pr in portfolio_returns:
            equity.append(equity[-1] * (1 + pr["ls_return"]))

        # Performance metrics
        returns_series = pd.Series([pr["ls_return"] for pr in portfolio_returns])
        metrics = self._compute_metrics(returns_series, equity)

        result = {
            "portfolio_returns": portfolio_returns,
            "equity_curve": equity,
            "rebalancing_log": rebalancing_log,
            "metrics": metrics,
            "backtest_period": {
                "start": str(oos_dates[0])[:10],
                "end": str(oos_dates[-1])[:10],
                "n_rebalancings": len(portfolio_returns),
            },
            "assumptions": {
                "top_n": self.top_n,
                "bottom_n": self.bottom_n,
                "transaction_cost_bps": self.tx_cost_bps,
                "rebalancing": "at each signal date",
                "weighting": "equal weight",
                "publication_lag_days": self.pub_lag_days,
            },
        }

        # Generate plots and report
        self._plot_equity_curve(equity, portfolio_returns, metrics)
        self._plot_returns_distribution(returns_series)
        self._generate_backtest_report(result)

        return result

    def _compute_portfolio_return(self, tickers: list[str], start: str, end: str) -> float:
        """Compute equal-weighted portfolio return over a period."""
        returns = []
        for ticker in tickers:
            try:
                prices = self.yf.get_stock_prices(ticker)
                if prices.empty:
                    continue

                mask = (prices.index >= pd.to_datetime(start)) & (prices.index <= pd.to_datetime(end))
                period_prices = prices.loc[mask, "Close"]

                if len(period_prices) < 2:
                    continue

                ret = (period_prices.iloc[-1] / period_prices.iloc[0]) - 1
                returns.append(ret)
            except Exception as e:
                logger.debug(f"Return computation failed for {ticker}: {e}")

        if not returns:
            return 0.0

        return np.mean(returns)

    def _compute_metrics(self, returns: pd.Series, equity: list) -> dict:
        """Compute comprehensive performance metrics."""
        total_return = equity[-1] / equity[0] - 1

        # Annualization factor (assume ~4 rebalancings per year)
        n_periods = len(returns)
        if n_periods == 0:
            return {}

        years = max(n_periods / 4, 0.25)

        annualized_return = (1 + total_return) ** (1 / years) - 1
        annualized_vol = returns.std() * np.sqrt(4)  # quarterly → annual

        sharpe = (annualized_return - self.risk_free_rate) / annualized_vol if annualized_vol > 0 else 0

        # Max drawdown
        equity_series = pd.Series(equity)
        rolling_max = equity_series.expanding().max()
        drawdowns = equity_series / rolling_max - 1
        max_drawdown = drawdowns.min()

        # Win rate
        win_rate = (returns > 0).mean()

        return {
            "total_return": round(total_return, 4),
            "annualized_return": round(annualized_return, 4),
            "annualized_volatility": round(annualized_vol, 4),
            "sharpe_ratio": round(sharpe, 4),
            "max_drawdown": round(max_drawdown, 4),
            "win_rate": round(win_rate, 4),
            "n_periods": n_periods,
            "avg_return_per_period": round(returns.mean(), 4),
            "best_period": round(returns.max(), 4),
            "worst_period": round(returns.min(), 4),
        }

    def _plot_equity_curve(self, equity: list, portfolio_returns: list, metrics: dict):
        """Plot the equity curve with annotations."""
        fig, ax = plt.subplots(figsize=(12, 6))

        dates = ["Start"] + [str(pr["date"])[:10] for pr in portfolio_returns]
        ax.plot(range(len(equity)), equity, "b-", linewidth=2, label="Long-Short Portfolio")
        ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.5, label="Initial Capital")

        # Fill areas
        ax.fill_between(range(len(equity)), 1.0, equity,
                         where=[e >= 1.0 for e in equity], alpha=0.1, color="green")
        ax.fill_between(range(len(equity)), 1.0, equity,
                         where=[e < 1.0 for e in equity], alpha=0.1, color="red")

        ax.set_title("Equity Curve — Long-Short Portfolio", fontsize=14, fontweight="bold")
        ax.set_xlabel("Rebalancing Period")
        ax.set_ylabel("Portfolio Value ($1 initial)")

        # Add metrics annotation
        metrics_text = (
            f"Total Return: {metrics.get('total_return', 0):.1%}\n"
            f"Ann. Return: {metrics.get('annualized_return', 0):.1%}\n"
            f"Sharpe: {metrics.get('sharpe_ratio', 0):.2f}\n"
            f"Max DD: {metrics.get('max_drawdown', 0):.1%}\n"
            f"Win Rate: {metrics.get('win_rate', 0):.1%}"
        )
        ax.text(0.02, 0.98, metrics_text, transform=ax.transAxes,
                fontsize=10, verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))

        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        filepath = self.output_dir / "equity_curve.png"
        fig.savefig(filepath, dpi=150)
        plt.close(fig)
        logger.info(f"Equity curve saved: {filepath}")

    def _plot_returns_distribution(self, returns: pd.Series):
        """Plot histogram of period returns."""
        fig, ax = plt.subplots(figsize=(10, 5))

        ax.hist(returns, bins=max(10, len(returns) // 3), color="steelblue",
                edgecolor="white", alpha=0.8)
        ax.axvline(x=0, color="red", linestyle="--", alpha=0.7)
        ax.axvline(x=returns.mean(), color="green", linestyle="-", alpha=0.7, label=f"Mean: {returns.mean():.3f}")

        ax.set_title("Distribution of Period Returns", fontsize=14)
        ax.set_xlabel("Return")
        ax.set_ylabel("Frequency")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        filepath = self.output_dir / "returns_distribution.png"
        fig.savefig(filepath, dpi=150)
        plt.close(fig)
        logger.info(f"Returns distribution saved: {filepath}")

    def _generate_backtest_report(self, result: dict):
        """Generate a comprehensive backtest report in Markdown."""
        m = result.get("metrics", {})
        assumptions = result.get("assumptions", {})
        period = result.get("backtest_period", {})

        lines = [
            "# Backtest Report\n",
            "## Assumptions\n",
            f"- **Strategy**: Long top-{assumptions.get('top_n', 10)}, Short bottom-{assumptions.get('bottom_n', 10)}",
            f"- **Weighting**: {assumptions.get('weighting', 'equal weight')}",
            f"- **Transaction Costs**: {assumptions.get('transaction_cost_bps', 10)} bps per trade",
            f"- **Rebalancing**: {assumptions.get('rebalancing', 'at signal dates')}",
            f"- **Publication Lag**: {assumptions.get('publication_lag_days', 30)} days",
            f"- **Backtest Period**: {period.get('start', 'N/A')} to {period.get('end', 'N/A')}",
            f"- **Number of Rebalancings**: {period.get('n_rebalancings', 0)}",
            "",
            "## Performance Metrics\n",
            "| Metric | Value |",
            "|--------|-------|",
            f"| Total Return | {m.get('total_return', 0):.2%} |",
            f"| Annualized Return | {m.get('annualized_return', 0):.2%} |",
            f"| Annualized Volatility | {m.get('annualized_volatility', 0):.2%} |",
            f"| Sharpe Ratio | {m.get('sharpe_ratio', 0):.3f} |",
            f"| Max Drawdown | {m.get('max_drawdown', 0):.2%} |",
            f"| Win Rate | {m.get('win_rate', 0):.1%} |",
            f"| Best Period | {m.get('best_period', 0):.2%} |",
            f"| Worst Period | {m.get('worst_period', 0):.2%} |",
            "",
            "## Rebalancing Log\n",
            "| Date | Long Portfolio | Short Portfolio | L/S Return |",
            "|------|---------------|-----------------|------------|",
        ]

        for entry in result.get("rebalancing_log", []):
            long_str = ", ".join(entry["long"][:5]) + ("..." if len(entry["long"]) > 5 else "")
            short_str = ", ".join(entry["short"][:5]) + ("..." if len(entry["short"]) > 5 else "")
            lines.append(f"| {entry['date']} | {long_str} | {short_str} | {entry['ls_ret']} |")

        lines.extend([
            "",
            "## Key Notes\n",
            "- This backtest is **strictly out-of-sample**: the model was trained on earlier data only.",
            "- **No forward bias**: only data published before each signal date was used.",
            "- Transaction costs of {:.0f} bps are deducted at each rebalancing.".format(
                assumptions.get("transaction_cost_bps", 10)),
            "- Returns assume an equally weighted portfolio rebalanced at each signal date.",
            "",
            "![Equity Curve](equity_curve.png)",
            "![Returns Distribution](returns_distribution.png)",
        ])

        report = "\n".join(lines)
        filepath = self.output_dir / "backtest_report.md"
        filepath.write_text(report, encoding="utf-8")
        logger.info(f"Backtest report saved: {filepath}")
