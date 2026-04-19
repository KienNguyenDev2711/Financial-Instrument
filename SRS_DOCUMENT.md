# Software Requirements Specification (SRS)
# Financial Instruments: Automated Stock Analysis Platform
## Version 1.0 — April 18, 2026

---

## 1. Executive Summary

This document specifies a Python-based platform that automates financial analysis for a universe of 98 stocks. The system has two major subsystems:

- **TASK 1 — Sankey Chart & Business Model Analyzer**: Automatically fetches SEC filings and Yahoo Finance data, uses LLMs to extract segment-level revenue/earnings data, generates interactive Sankey charts, and produces business model summaries.
- **TASK 2 — Systematic Stock Selection Model**: Extracts competitive advantage signals from reports using LLMs, trains ML models (Random Forest, XGBoost, SVM), combines them via ensemble methods, and backtests a long-short portfolio strategy.

---

## 2. System Architecture Overview

```
┌──────────────────────────────────────────────────────────────────────┐
│                         MAIN ORCHESTRATOR                            │
│                    (CLI / Streamlit Dashboard)                        │
├──────────────┬───────────────────────────────────┬───────────────────┤
│   TASK 1     │         SHARED LAYER              │     TASK 2        │
│              │                                   │                   │
│ Sankey Gen   │  ┌─────────────────────────────┐  │ Data Agent        │
│ Biz Model    │  │   SEC Edgar Fetcher         │  │ Model Agent       │
│ Summary      │  │   Yahoo Finance Fetcher     │  │ Ensemble Agent    │
│              │  │   LLM Analysis Engine       │  │ Backtest Agent    │
│              │  │   Config & Stock Universe    │  │                   │
│              │  └─────────────────────────────┘  │                   │
└──────────────┴───────────────────────────────────┴───────────────────┘
```

---

## 3. Data Sources & Constraints

| Source | Usage | Constraint |
|--------|-------|------------|
| SEC EDGAR | 10-K (annual), 10-Q (quarterly) for US stocks | Only source for US filings |
| Yahoo Finance | Financial data, stock prices, international reports | For international stocks & price data |
| LLM (OpenAI GPT-4o) | Extract structured segment data from filings | API key required |
| Stock Universe | 98 stocks from jvinvest.ai/valuation Excel | Fixed universe, no substitutions |

### 3.1 Coverage Requirements
- **Time Span**: Last 3 fiscal years per stock
- **Reports per stock**: 3 annual reports + 12 quarterly reports = 15 reports
- **Total reports**: 98 × 15 = 1,470 reports to process

---

## 4. TASK 1 — Sankey Charts & Business Model Analysis

### 4.1 Pipeline

```
[Stock Universe Excel] 
       │
       ▼
[1. Identify stock type: US vs International]
       │
       ├── US stocks ──► [SEC EDGAR: fetch 10-K & 10-Q filings]
       │                        │
       │                        ▼
       │                 [Parse filing HTML/text]
       │
       └── International ──► [Yahoo Finance: fetch financial data]
       │
       ▼
[2. LLM Extraction Engine]
  - Extract revenue by segment
  - Extract operating income/EBIT by segment
  - Extract cost breakdown (COGS, R&D, SGA, etc.)
  - Extract net income waterfall
       │
       ▼
[3. Data Validation & Normalization]
  - Cross-check totals vs reported totals
  - Handle missing segments
  - Normalize currency
       │
       ▼
[4. Sankey Chart Generation (Plotly)]
  - Revenue sources → Segments → Cost categories → Net Income
  - Interactive: zoomable, draggable nodes
  - HTML output per company per year
       │
       ▼
[5. Business Model Summary (LLM)]
  - How company generates revenue
  - Segment analysis with trends
  - Key takeaways
       │
       ▼
[6. Output: HTML reports + JSON data]
```

### 4.2 Sankey Chart Structure (Nodes & Flows)

```
[Revenue Sources]  →  [Total Revenue]  →  [Cost Breakdown]  →  [Operating Income]
                                        →  [COGS]
                                        →  [R&D]
                                        →  [SGA]
                                        →  [Other Expenses]
                                                              →  [Net Income]
                                                              →  [Taxes]
                                                              →  [Interest]
```

Segments feed into Total Revenue. Total Revenue splits into cost categories. After costs, operating income flows to net income through taxes/interest.

### 4.3 Functional Requirements

| ID | Requirement |
|----|-------------|
| T1-F01 | Accept a list of stock tickers as input |
| T1-F02 | Fetch 10-K and 10-Q filings from SEC EDGAR for US stocks |
| T1-F03 | Fetch financial data from Yahoo Finance for international stocks |
| T1-F04 | Use LLM to extract segment-level revenue and earnings data |
| T1-F05 | Generate interactive Sankey charts (zoomable, draggable nodes) |
| T1-F06 | Generate business model summary per company |
| T1-F07 | Support batch processing of 98+ stocks |
| T1-F08 | Cover 3 years of annual + quarterly data per stock |
| T1-F09 | Output HTML files for Sankey charts |
| T1-F10 | Cache fetched filings to avoid redundant API calls |

---

## 5. TASK 2 — Stock Selection Model

### 5.1 Pipeline

```
[Stock Universe (same 98 stocks)]
       │
       ▼
═══════════════════════════════════
       DATA AGENT
═══════════════════════════════════
[1. Fetch all filings (reuse Task 1 data layer)]
       │
       ▼
[2. LLM Competitive Advantage Scoring]
  For each report, extract scores (1-10):
  - Pricing Power Score
  - Innovation / IP Score
  - Customer Stickiness Score
  - Margin Resilience Score
  - Market Leadership Score
  - Brand Strength Score
       │
       ▼
[3. Compute score deltas (Δ) between consecutive reports]
  Hint: "improvement of a score is more relevant than the level"
       │
       ▼
[4. Fetch stock prices (Yahoo Finance)]
  - 63 trading days after each report publication date
  - Compute Sharpe Ratio for that window
       │
       ▼
═══════════════════════════════════
       MODEL AGENT
═══════════════════════════════════
[5. Feature Engineering]
  Features: scores + score deltas + basic financials
  Target: Sharpe Ratio (regression) or Top/Bottom quintile (classification)
       │
       ▼
[6. Train/Test Split — STRICTLY time-based]
  - No future data leakage
  - Walk-forward or expanding window
       │
       ▼
[7. Train Individual Models]
  - Random Forest
  - XGBoost (Gradient Boosting)
  - Support Vector Machine (SVR/SVC)
       │
       ▼
[8. Model Evaluation]
  - Feature importance (RF, XGBoost)
  - Accuracy, AUC, Confusion Matrix
  - Bias-Variance analysis (learning curves)
       │
       ▼
═══════════════════════════════════
       ENSEMBLE AGENT
═══════════════════════════════════
[9. Combine models via ensemble]
  Methods: Voting, Stacking, or Weighted Average
  - Document which models and how combined
       │
       ▼
[10. Final ranking: Top 10 (long) + Bottom 10 (short)]
       │
       ▼
═══════════════════════════════════
       BACKTESTING AGENT
═══════════════════════════════════
[11. Construct portfolios]
  - Equally weighted top-10 (long)
  - Equally weighted bottom-10 (short)
  - Rebalancing at each signal date
       │
       ▼
[12. Strictly out-of-sample evaluation]
  - Account for publication lag (~1 month after fiscal period end)
  - Transaction costs
  - Performance metrics: returns, Sharpe, max drawdown
       │
       ▼
[13. Reporting]
  - Equity curves
  - Risk/return statistics
  - Model comparison table
  - Feature importance charts
```

### 5.2 Forward Bias Prevention

| Rule | Implementation |
|------|---------------|
| Publication lag | Use filing date (not period end date) + buffer |
| Train/test split | Strictly chronological, no shuffling |
| Feature computation | Only use data available at prediction time |
| Price data | Only use post-publication price windows |

### 5.3 Functional Requirements

| ID | Requirement |
|----|-------------|
| T2-F01 | Extract 6+ competitive advantage scores per report via LLM |
| T2-F02 | Compute score deltas between consecutive reports |
| T2-F03 | Fetch stock prices and compute 63-day post-report Sharpe ratios |
| T2-F04 | Train Random Forest model |
| T2-F05 | Train XGBoost model |
| T2-F06 | Train SVM model |
| T2-F07 | Implement ensemble combination of all models |
| T2-F08 | Generate feature importance analysis |
| T2-F09 | Report accuracy, AUC, confusion matrix |
| T2-F10 | Analyze bias-variance tradeoff (learning curves) |
| T2-F11 | Backtest long-short portfolio (top 10 / bottom 10) |
| T2-F12 | Ensure strictly out-of-sample evaluation |
| T2-F13 | Account for transaction costs in backtest |
| T2-F14 | Generate equity curves and performance reports |

---

## 6. Non-Functional Requirements

| ID | Requirement |
|----|-------------|
| NF01 | Rate-limit SEC EDGAR requests (max 10/sec, with User-Agent header) |
| NF02 | Cache all fetched data locally to enable reruns |
| NF03 | Modular architecture: each agent is an independent module |
| NF04 | Configurable via YAML/environment variables |
| NF05 | Progress logging for batch processing |
| NF06 | Graceful error handling with per-stock error reports |

---

## 7. Technology Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.11+ |
| LLM | OpenAI GPT-4o (via openai SDK) |
| Data fetching | requests, sec-edgar-downloader, yfinance |
| Data processing | pandas, numpy |
| Sankey charts | plotly |
| ML models | scikit-learn, xgboost |
| Backtesting | custom (pandas-based) |
| Visualization | plotly, matplotlib |
| Configuration | python-dotenv, pyyaml |
| CLI | argparse |

---

## 8. Directory Structure

```
SeSO/
├── config/
│   └── settings.yaml          # Configuration
├── data/
│   ├── filings/               # Cached SEC filings
│   ├── financials/            # Cached Yahoo Finance data
│   ├── scores/                # LLM-extracted scores
│   └── prices/                # Stock price data
├── output/
│   ├── sankey/                # Generated Sankey HTML charts
│   ├── reports/               # Business model summaries
│   └── backtest/              # Backtest results
├── src/
│   ├── __init__.py
│   ├── config.py              # Configuration loader
│   ├── stock_universe.py      # Load and manage 98-stock universe
│   ├── sec_edgar.py           # SEC EDGAR filing fetcher
│   ├── yahoo_finance.py       # Yahoo Finance data fetcher
│   ├── llm_engine.py          # LLM analysis engine
│   ├── sankey_generator.py    # Sankey chart builder
│   ├── business_summary.py    # Business model summary generator
│   ├── data_agent.py          # Task 2: competitive advantage scoring
│   ├── model_agent.py         # Task 2: ML models
│   ├── ensemble_agent.py      # Task 2: ensemble methods
│   └── backtest_agent.py      # Task 2: backtesting
├── task1_main.py              # TASK 1 entry point
├── task2_main.py              # TASK 2 entry point
├── main.py                    # Unified CLI
├── requirements.txt
├── .env.example
└── SRS_DOCUMENT.md
```
