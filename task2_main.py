"""
TASK 2 Orchestrator.
Full pipeline: Data Agent → Model Agent → Ensemble Agent → Backtest Agent.
"""

import json
import logging
from pathlib import Path
from datetime import datetime

import pandas as pd

from src.config import get_config, PROJECT_ROOT
from src.stock_universe import load_stock_universe
from src.data_agent import DataAgent
from src.model_agent import ModelAgent
from src.ensemble_agent import EnsembleAgent
from src.backtest_agent import BacktestAgent

logger = logging.getLogger(__name__)


class Task2Pipeline:
    """Full pipeline for Task 2: Stock Selection Model."""

    def __init__(self):
        self.cfg = get_config()
        self.data_agent = DataAgent()
        self.model_agent = ModelAgent()
        self.ensemble_agent = EnsembleAgent()
        self.backtest_agent = BacktestAgent()

        self.output_dir = PROJECT_ROOT / self.cfg["output"]["backtest_dir"]
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run(self, tickers: list[str] = None, universe_file: str = None) -> dict:
        """
        Run the full Task 2 pipeline.

        Pipeline stages:
        1. Data Agent: Score all stocks, build feature matrix
        2. Model Agent: Train RF, XGBoost, SVM
        3. Ensemble Agent: Combine models, rank stocks
        4. Backtest Agent: Out-of-sample backtest

        Args:
            tickers: Optional list of tickers
            universe_file: Path to universe file

        Returns:
            dict with all results
        """
        results = {}

        # ============================================================
        # STAGE 1: DATA AGENT
        # ============================================================
        logger.info("=" * 60)
        logger.info("STAGE 1: DATA AGENT — Building feature matrix")
        logger.info("=" * 60)

        feature_matrix = self._run_data_agent(tickers, universe_file)
        results["feature_matrix_shape"] = feature_matrix.shape
        results["n_stocks"] = feature_matrix["ticker"].nunique()

        if len(feature_matrix) < 30:
            logger.error(f"Insufficient data: only {len(feature_matrix)} rows in feature matrix")
            results["error"] = "Insufficient data for modeling"
            return results

        # ============================================================
        # STAGE 2: MODEL AGENT
        # ============================================================
        logger.info("=" * 60)
        logger.info("STAGE 2: MODEL AGENT — Training individual models")
        logger.info("=" * 60)

        model_results = self._run_model_agent(feature_matrix)
        results["model_results"] = {
            k: {kk: vv for kk, vv in v.items() if kk not in ("model", "predictions", "probabilities", "X_test", "X_test_scaled", "y_test", "df_test")}
            for k, v in model_results.items() if not k.startswith("_")
        }

        # ============================================================
        # STAGE 3: ENSEMBLE AGENT
        # ============================================================
        logger.info("=" * 60)
        logger.info("STAGE 3: ENSEMBLE AGENT — Combining models")
        logger.info("=" * 60)

        ensemble_results = self._run_ensemble_agent(feature_matrix, model_results)
        results["ensemble_accuracy"] = ensemble_results.get("cls", {}).get("accuracy")
        results["ensemble_auc"] = ensemble_results.get("cls", {}).get("auc")

        # Rank stocks
        ranked = self.ensemble_agent.rank_stocks(
            feature_matrix, ModelAgent.FEATURE_COLS
        )
        top_stocks, bottom_stocks = self.ensemble_agent.get_top_bottom(
            ranked, self.cfg["backtest"]["top_n"], self.cfg["backtest"]["bottom_n"]
        )

        results["top_stocks"] = top_stocks[["ticker", "ensemble_score", "rank"]].to_dict("records")
        results["bottom_stocks"] = bottom_stocks[["ticker", "ensemble_score", "rank"]].to_dict("records")

        # ============================================================
        # STAGE 4: BACKTEST AGENT
        # ============================================================
        logger.info("=" * 60)
        logger.info("STAGE 4: BACKTEST AGENT — Out-of-sample backtesting")
        logger.info("=" * 60)

        ensemble_model = self.ensemble_agent.ensemble_model_cls or self.ensemble_agent.ensemble_model_reg
        if ensemble_model is not None:
            backtest_results = self.backtest_agent.run_backtest(
                feature_matrix, ensemble_model, ModelAgent.FEATURE_COLS
            )
            results["backtest_metrics"] = backtest_results.get("metrics", {})
            results["backtest_assumptions"] = backtest_results.get("assumptions", {})
        else:
            logger.warning("No ensemble model available for backtesting")
            results["backtest_error"] = "No ensemble model trained"

        # ============================================================
        # GENERATE FINAL REPORT
        # ============================================================
        self._generate_final_report(results)

        return results

    def _run_data_agent(self, tickers: list[str] = None, universe_file: str = None) -> pd.DataFrame:
        """Run the Data Agent to build the feature matrix."""
        # Check for cached feature matrix
        cache_path = PROJECT_ROOT / self.cfg["output"]["data_dir"] / "feature_matrix.csv"
        if cache_path.exists():
            logger.info(f"Loading cached feature matrix from {cache_path}")
            df = pd.read_csv(cache_path)
            if len(df) > 0:
                return df

        return self.data_agent.build_feature_matrix(tickers, universe_file)

    def _run_model_agent(self, feature_matrix: pd.DataFrame) -> dict:
        """Run the Model Agent to train individual models."""
        data = self.model_agent.prepare_data(feature_matrix)

        # Train all models
        results = self.model_agent.train_all_models(data)

        # Generate plots
        self.model_agent.plot_feature_importance(results)
        self.model_agent.plot_learning_curves(data)

        # Generate evaluation report
        self.model_agent.generate_evaluation_report(results)

        return results

    def _run_ensemble_agent(self, feature_matrix: pd.DataFrame, model_results: dict) -> dict:
        """Run the Ensemble Agent."""
        data = self.model_agent.prepare_data(feature_matrix)
        results = {}

        # Classification ensemble
        try:
            cls_result = self.ensemble_agent.build_ensemble_classifier(data)
            results["cls"] = cls_result
            logger.info(f"Ensemble classifier accuracy: {cls_result['accuracy']:.4f}")
        except Exception as e:
            logger.error(f"Ensemble classifier failed: {e}")

        # Regression ensemble
        try:
            reg_result = self.ensemble_agent.build_ensemble_regressor(data)
            results["reg"] = reg_result
            logger.info(f"Ensemble regressor R²: {reg_result['r2']:.4f}")
        except Exception as e:
            logger.error(f"Ensemble regressor failed: {e}")

        # Model comparison plot
        self.ensemble_agent.plot_model_comparison(
            model_results,
            results.get("cls"),
            results.get("reg"),
        )

        return results

    def _generate_final_report(self, results: dict):
        """Generate the final comprehensive Task 2 report."""
        lines = [
            "# Task 2 — Stock Selection Model: Final Report\n",
            f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n",
            f"## Data Summary\n",
            f"- Feature matrix: {results.get('feature_matrix_shape', 'N/A')} (rows, columns)",
            f"- Stocks analyzed: {results.get('n_stocks', 'N/A')}",
            "",
            "## Top Stocks (BUY — Long)\n",
            "| Rank | Ticker | Ensemble Score |",
            "|------|--------|---------------|",
        ]

        for entry in results.get("top_stocks", []):
            lines.append(f"| {entry['rank']} | {entry['ticker']} | {entry['ensemble_score']:.4f} |")

        lines.extend([
            "",
            "## Bottom Stocks (SHORT — Sell)\n",
            "| Rank | Ticker | Ensemble Score |",
            "|------|--------|---------------|",
        ])

        for entry in results.get("bottom_stocks", []):
            lines.append(f"| {entry['rank']} | {entry['ticker']} | {entry['ensemble_score']:.4f} |")

        # Model performance summary
        lines.extend([
            "",
            "## Model Performance\n",
        ])

        if results.get("ensemble_accuracy"):
            lines.append(f"- **Ensemble Accuracy**: {results['ensemble_accuracy']:.4f}")
        if results.get("ensemble_auc"):
            lines.append(f"- **Ensemble AUC**: {results['ensemble_auc']:.4f}")

        # Backtest summary
        bt = results.get("backtest_metrics", {})
        if bt:
            lines.extend([
                "",
                "## Backtest Results\n",
                "| Metric | Value |",
                "|--------|-------|",
                f"| Total Return | {bt.get('total_return', 0):.2%} |",
                f"| Annualized Return | {bt.get('annualized_return', 0):.2%} |",
                f"| Sharpe Ratio | {bt.get('sharpe_ratio', 0):.3f} |",
                f"| Max Drawdown | {bt.get('max_drawdown', 0):.2%} |",
                f"| Win Rate | {bt.get('win_rate', 0):.1%} |",
            ])

        assumptions = results.get("backtest_assumptions", {})
        if assumptions:
            lines.extend([
                "",
                "## Backtest Assumptions\n",
                f"- Top/Bottom N: {assumptions.get('top_n')}/{assumptions.get('bottom_n')}",
                f"- Transaction Costs: {assumptions.get('transaction_cost_bps')} bps",
                f"- Weighting: {assumptions.get('weighting')}",
                f"- Publication Lag: {assumptions.get('publication_lag_days')} days",
            ])

        lines.extend([
            "",
            "## Methodology\n",
            "### Data Agent",
            "- Extracted 6 competitive advantage scores from each financial report using GPT-4o",
            "- Computed score deltas (changes) between consecutive reports",
            "- Calculated 63-day post-report Sharpe ratios as target variable",
            "",
            "### Model Agent",
            "- **Random Forest**: Non-linear model with built-in feature importance",
            "- **XGBoost**: Gradient boosting for capturing complex patterns",
            "- **SVM**: Kernel-based method for non-linear decision boundaries",
            "- All models trained with strict time-series split (no shuffling, no look-ahead)",
            "",
            "### Ensemble Agent",
            f"- Method: {results.get('backtest_assumptions', {}).get('method', 'stacking')}",
            "- Combines predictions from all three models",
            "- More robust than any individual model",
            "",
            "### Backtest Agent",
            "- Walk-forward out-of-sample evaluation",
            "- Publication lag accounted for (no forward bias)",
            "- Transaction costs deducted at each rebalancing",
            "",
            "## Output Files\n",
            "- `model_evaluation_report.md` — Detailed model metrics",
            "- `feature_importance_*.png` — Feature importance charts",
            "- `learning_curves.png` — Bias-variance analysis",
            "- `model_comparison.png` — Individual vs ensemble comparison",
            "- `equity_curve.png` — Backtest equity curve",
            "- `returns_distribution.png` — Period returns histogram",
            "- `backtest_report.md` — Detailed backtest results",
        ])

        report = "\n".join(lines)
        filepath = self.output_dir / "task2_final_report.md"
        filepath.write_text(report, encoding="utf-8")
        logger.info(f"Final Task 2 report saved: {filepath}")

        # Also save raw results as JSON
        json_results = {
            k: v for k, v in results.items()
            if isinstance(v, (str, int, float, list, dict, tuple, type(None)))
        }
        json_path = self.output_dir / "task2_results.json"
        with open(json_path, "w") as f:
            json.dump(json_results, f, indent=2, default=str)
