"""
Ensemble Agent (Task 2).
Combines Random Forest, XGBoost, and SVM models using ensemble methods
(voting, stacking, weighted average) to produce a more robust stock ranking.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import VotingClassifier, StackingClassifier, VotingRegressor, StackingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.svm import SVC, SVR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, mean_squared_error, r2_score

import xgboost as xgb

from src.config import get_config, PROJECT_ROOT
from src.model_agent import ModelAgent

logger = logging.getLogger(__name__)


class EnsembleAgent:
    """
    Combines individual models into an ensemble for more robust predictions.
    Supports: soft voting, stacking, weighted average.
    """

    def __init__(self):
        self.cfg = get_config()
        self.ensemble_cfg = self.cfg["ensemble"]
        self.model_cfg = self.cfg["model"]
        self.output_dir = PROJECT_ROOT / self.cfg["output"]["backtest_dir"]
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.scaler = StandardScaler()
        self.ensemble_model_cls = None
        self.ensemble_model_reg = None

    def build_ensemble_classifier(self, data: dict) -> dict:
        """
        Build ensemble classifier from individual base models.

        Args:
            data: Output from ModelAgent.prepare_data()

        Returns:
            dict with ensemble model, predictions, and evaluation metrics.
        """
        X = data["X_classification"]
        y = data["y_classification"]

        # Time-based split
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        method = self.ensemble_cfg["method"]
        logger.info(f"Building ensemble classifier with method: {method}")

        # Define base estimators
        rf_cfg = self.model_cfg["random_forest"]
        xgb_cfg = self.model_cfg["xgboost"]
        svm_cfg = self.model_cfg["svm"]

        base_estimators = [
            ("rf", self._make_rf_classifier(rf_cfg)),
            ("xgb", self._make_xgb_classifier(xgb_cfg)),
            ("svm", self._make_svm_pipeline(svm_cfg)),
        ]

        if method == "voting":
            ensemble = VotingClassifier(
                estimators=base_estimators,
                voting="soft",
                n_jobs=-1,
            )
        elif method == "stacking":
            meta_learner = LogisticRegression(random_state=42, max_iter=1000)
            ensemble = StackingClassifier(
                estimators=base_estimators,
                final_estimator=meta_learner,
                cv=3,
                stack_method="predict_proba",
                n_jobs=-1,
            )
        else:
            # Default to voting
            ensemble = VotingClassifier(
                estimators=base_estimators,
                voting="soft",
                n_jobs=-1,
            )

        ensemble.fit(X_train, y_train)
        y_pred = ensemble.predict(X_test)

        y_proba = None
        try:
            y_proba = ensemble.predict_proba(X_test)[:, 1]
        except Exception:
            pass

        self.ensemble_model_cls = ensemble

        result = {
            "model": ensemble,
            "method": method,
            "accuracy": accuracy_score(y_test, y_pred),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
            "auc": roc_auc_score(y_test, y_proba) if y_proba is not None else None,
            "predictions": y_pred,
            "probabilities": y_proba,
            "X_test": X_test,
            "y_test": y_test,
            "df_test": data["df_classification"].iloc[-len(y_test):],
        }

        return result

    def build_ensemble_regressor(self, data: dict) -> dict:
        """Build ensemble regressor for Sharpe ratio prediction."""
        X = data["X_regression"]
        y = data["y_regression"]

        split_idx = int(len(X) * 0.8)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        method = self.ensemble_cfg["method"]
        logger.info(f"Building ensemble regressor with method: {method}")

        rf_cfg = self.model_cfg["random_forest"]
        xgb_cfg = self.model_cfg["xgboost"]

        base_estimators = [
            ("rf", self._make_rf_regressor(rf_cfg)),
            ("xgb", self._make_xgb_regressor(xgb_cfg)),
            ("svr", self._make_svr_pipeline()),
        ]

        if method == "stacking":
            meta_learner = Ridge(alpha=1.0)
            ensemble = StackingRegressor(
                estimators=base_estimators,
                final_estimator=meta_learner,
                cv=3,
                n_jobs=-1,
            )
        else:
            ensemble = VotingRegressor(
                estimators=base_estimators,
                n_jobs=-1,
            )

        ensemble.fit(X_train, y_train)
        y_pred = ensemble.predict(X_test)

        self.ensemble_model_reg = ensemble

        result = {
            "model": ensemble,
            "method": method,
            "mse": mean_squared_error(y_test, y_pred),
            "r2": r2_score(y_test, y_pred),
            "predictions": y_pred,
            "X_test": X_test,
            "y_test": y_test,
            "df_test": data["df_regression"].iloc[-len(y_test):],
        }

        return result

    def rank_stocks(self, df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
        """
        Rank all stocks using the ensemble model.
        Uses the latest available data point for each stock.

        Returns DataFrame with columns: ticker, ensemble_score, rank
        """
        if self.ensemble_model_cls is None and self.ensemble_model_reg is None:
            raise RuntimeError("Ensemble models not trained yet. Call build_ensemble_* first.")

        # Get latest data point per stock
        latest = df.sort_values("signal_date").groupby("ticker").last().reset_index()
        latest = latest.dropna(subset=feature_cols)

        if latest.empty:
            return pd.DataFrame(columns=["ticker", "ensemble_score", "rank"])

        X_latest = latest[feature_cols].values

        # Score using ensemble
        if self.ensemble_model_cls is not None:
            try:
                proba = self.ensemble_model_cls.predict_proba(X_latest)[:, 1]
                latest["ensemble_score"] = proba
            except Exception:
                preds = self.ensemble_model_cls.predict(X_latest)
                latest["ensemble_score"] = preds.astype(float)
        elif self.ensemble_model_reg is not None:
            preds = self.ensemble_model_reg.predict(X_latest)
            latest["ensemble_score"] = preds
        else:
            return pd.DataFrame(columns=["ticker", "ensemble_score", "rank"])

        latest = latest.sort_values("ensemble_score", ascending=False).reset_index(drop=True)
        latest["rank"] = range(1, len(latest) + 1)

        return latest[["ticker", "ensemble_score", "rank"] + feature_cols]

    def get_top_bottom(self, ranked_df: pd.DataFrame, top_n: int = 10, bottom_n: int = 10) -> tuple:
        """
        Get the top (long) and bottom (short) stocks.

        Returns:
            (top_df, bottom_df)
        """
        top = ranked_df.head(top_n).copy()
        bottom = ranked_df.tail(bottom_n).copy()

        logger.info(f"Top {top_n} stocks (LONG): {top['ticker'].tolist()}")
        logger.info(f"Bottom {bottom_n} stocks (SHORT): {bottom['ticker'].tolist()}")

        return top, bottom

    def plot_model_comparison(self, individual_results: dict, ensemble_cls: dict, ensemble_reg: dict):
        """Plot comparison of individual models vs ensemble."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Classification comparison
        cls_models = {}
        for name in ["random_forest_cls", "xgboost_cls", "svm_cls"]:
            if name in individual_results:
                cls_models[name.replace("_cls", "")] = individual_results[name]["accuracy"]
        if ensemble_cls:
            cls_models["ensemble"] = ensemble_cls["accuracy"]

        if cls_models:
            ax = axes[0]
            bars = ax.bar(cls_models.keys(), cls_models.values(), color=["#3498db", "#e74c3c", "#2ecc71", "#9b59b6"])
            ax.set_ylabel("Accuracy")
            ax.set_title("Classification: Model Comparison")
            ax.set_ylim(0, 1)
            for bar, val in zip(bars, cls_models.values()):
                ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                        f"{val:.3f}", ha="center", va="bottom", fontsize=10)

        # Regression comparison
        reg_models = {}
        for name in ["random_forest_reg", "xgboost_reg", "svm_reg"]:
            if name in individual_results:
                reg_models[name.replace("_reg", "")] = individual_results[name]["r2"]
        if ensemble_reg:
            reg_models["ensemble"] = ensemble_reg["r2"]

        if reg_models:
            ax = axes[1]
            bars = ax.bar(reg_models.keys(), reg_models.values(), color=["#3498db", "#e74c3c", "#2ecc71", "#9b59b6"])
            ax.set_ylabel("R² Score")
            ax.set_title("Regression: Model Comparison")
            for bar, val in zip(bars, reg_models.values()):
                ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                        f"{val:.3f}", ha="center", va="bottom", fontsize=10)

        plt.tight_layout()
        filepath = self.output_dir / "model_comparison.png"
        fig.savefig(filepath, dpi=150)
        plt.close(fig)
        logger.info(f"Model comparison plot saved: {filepath}")

    # ============================================================
    # Helper methods to create estimators
    # ============================================================

    def _make_rf_classifier(self, cfg):
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(
            n_estimators=cfg["n_estimators"],
            max_depth=cfg["max_depth"],
            min_samples_leaf=cfg.get("min_samples_leaf", 5),
            random_state=42, n_jobs=-1,
        )

    def _make_xgb_classifier(self, cfg):
        return xgb.XGBClassifier(
            n_estimators=cfg["n_estimators"],
            max_depth=cfg["max_depth"],
            learning_rate=cfg["learning_rate"],
            subsample=cfg.get("subsample", 0.8),
            random_state=42, use_label_encoder=False,
            eval_metric="logloss", n_jobs=-1,
        )

    def _make_svm_pipeline(self, cfg=None):
        from sklearn.pipeline import Pipeline
        if cfg is None:
            cfg = self.model_cfg["svm"]
        return Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC(
                kernel=cfg["kernel"], C=cfg["C"],
                gamma=cfg["gamma"], probability=True, random_state=42,
            )),
        ])

    def _make_rf_regressor(self, cfg):
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(
            n_estimators=cfg["n_estimators"],
            max_depth=cfg["max_depth"],
            random_state=42, n_jobs=-1,
        )

    def _make_xgb_regressor(self, cfg):
        return xgb.XGBRegressor(
            n_estimators=cfg["n_estimators"],
            max_depth=cfg["max_depth"],
            learning_rate=cfg["learning_rate"],
            random_state=42, n_jobs=-1,
        )

    def _make_svr_pipeline(self):
        from sklearn.pipeline import Pipeline
        svm_cfg = self.model_cfg["svm"]
        return Pipeline([
            ("scaler", StandardScaler()),
            ("svr", SVR(kernel=svm_cfg["kernel"], C=svm_cfg["C"], gamma=svm_cfg["gamma"])),
        ])
