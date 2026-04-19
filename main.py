"""
Financial Instruments Analysis Platform — Main Entry Point.
Unified CLI for running Task 1 (Sankey Charts) and Task 2 (Stock Selection Model).

Usage:
    python main.py task1 --tickers AAPL MSFT GOOGL
    python main.py task1 --universe data/stock_universe.xlsx
    python main.py task2 --tickers AAPL MSFT GOOGL
    python main.py task2 --universe data/stock_universe.xlsx
    python main.py both --universe data/stock_universe.xlsx
"""

import argparse
import logging
import sys
import json
from datetime import datetime
from pathlib import Path

# Setup logging before imports
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)-25s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"),
    ],
)
logger = logging.getLogger("main")


def run_task1(tickers: list[str] = None, universe_file: str = None):
    """Run Task 1: Sankey Charts & Business Model Analysis."""
    from task1_main import Task1Pipeline

    logger.info("=" * 70)
    logger.info("  TASK 1: Sankey Charts & Business Model Analysis")
    logger.info("=" * 70)

    pipeline = Task1Pipeline()
    results = pipeline.run(tickers=tickers, universe_file=universe_file)

    # Summary
    total = len(results)
    success = sum(1 for r in results.values() if r.get("segments_data"))
    logger.info(f"\nTask 1 Complete: {success}/{total} stocks processed successfully")

    return results


def run_task2(tickers: list[str] = None, universe_file: str = None):
    """Run Task 2: Stock Selection Model."""
    from task2_main import Task2Pipeline

    logger.info("=" * 70)
    logger.info("  TASK 2: Stock Selection Model")
    logger.info("=" * 70)

    pipeline = Task2Pipeline()
    results = pipeline.run(tickers=tickers, universe_file=universe_file)

    # Summary
    if "error" not in results:
        logger.info("\nTask 2 Complete!")
        if results.get("top_stocks"):
            logger.info("TOP STOCKS (BUY):")
            for s in results["top_stocks"]:
                logger.info(f"  #{s['rank']} {s['ticker']} (score: {s['ensemble_score']:.4f})")
        if results.get("bottom_stocks"):
            logger.info("BOTTOM STOCKS (SHORT):")
            for s in results["bottom_stocks"]:
                logger.info(f"  #{s['rank']} {s['ticker']} (score: {s['ensemble_score']:.4f})")
        if results.get("backtest_metrics"):
            m = results["backtest_metrics"]
            logger.info(f"\nBacktest: Return={m.get('total_return', 0):.2%}, "
                        f"Sharpe={m.get('sharpe_ratio', 0):.3f}, "
                        f"MaxDD={m.get('max_drawdown', 0):.2%}")
    else:
        logger.error(f"Task 2 failed: {results['error']}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Financial Instruments Analysis Platform",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py task1 --tickers AAPL MSFT GOOGL
  python main.py task1 --universe data/stock_universe.xlsx
  python main.py task2 --universe data/stock_universe.xlsx
  python main.py both --universe data/stock_universe.xlsx
        """,
    )

    parser.add_argument(
        "task",
        choices=["task1", "task2", "both"],
        help="Which task to run: task1 (Sankey), task2 (Stock Selection), or both",
    )

    parser.add_argument(
        "--tickers",
        nargs="+",
        help="List of stock tickers to analyze (e.g., AAPL MSFT GOOGL)",
    )

    parser.add_argument(
        "--universe",
        type=str,
        default=None,
        help="Path to stock universe Excel/CSV file",
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Validate inputs
    if not args.tickers and not args.universe:
        # Check for default universe file
        default_paths = [
            Path("data/stock_universe.xlsx"),
            Path("data/stock_universe.csv"),
        ]
        found = False
        for p in default_paths:
            if p.exists():
                args.universe = str(p)
                found = True
                logger.info(f"Using default universe file: {p}")
                break

        if not found:
            logger.warning(
                "No tickers or universe file specified. "
                "Download the stock universe from https://www.jvinvest.ai/valuation "
                "and save it as data/stock_universe.xlsx"
            )
            if args.task != "task1":
                logger.error("Exiting: universe file required for Task 2")
                sys.exit(1)

    tickers = [t.upper() for t in args.tickers] if args.tickers else None

    start_time = datetime.now()
    logger.info(f"Start time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")

    if args.task in ("task1", "both"):
        run_task1(tickers=tickers, universe_file=args.universe)

    if args.task in ("task2", "both"):
        run_task2(tickers=tickers, universe_file=args.universe)

    elapsed = datetime.now() - start_time
    logger.info(f"\nTotal execution time: {elapsed}")
    logger.info("All outputs saved to output/ directory")


if __name__ == "__main__":
    main()
