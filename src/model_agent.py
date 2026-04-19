"""
Model Agent (Task 2).
Trains Random Forest, XGBoost, and SVM models to learn the relationship
between competitive advantage scores and future stock performance (Sharpe ratios).
Provides feature importance, bias-variance analysis, and evaluation metrics.
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC, SVR
from sklearn.model_selection import learning_curve, cross_val_score, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    mean_squared_error,
    r2_score,
)

import xgboost as xgb

from src.config import get_config, PROJECT_ROOT

logger = logging.getLogger(__name__)


class ModelAgent:
    """
    Trains and evaluates ML models on the feature matrix from the Data Agent.
    Supports both classification (top/bottom quintile) and regression (Sharpe prediction).
    """

    FEATURE_COLS = [
        "pricing_power", "innovation_ip", "customer_stickiness",
        "margin_resilience", "market_leadership", "brand_strength",
        "delta_pricing_power", "delta_innovation_ip", "delta_customer_stickiness",
        "delta_margin_resilience", "delta_market_leadership", "delta_brand_strength",
        "avg_score", "delta_avg_score",
    ]

    def __init__(self):
        self.cfg = get_config()
        self.model_cfg = self.cfg["model"]
        self.output_dir = PROJECT_ROOT / self.cfg["output"]["backtest_dir"]
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.scaler = StandardScaler()

        # Models
        self.models = {}
        self.trained = False

    def prepare_data(self, df: pd.DataFrame) -> tuple:
        """
        Prepare features and target from the feature matrix.

        For classification: target = 1 if sharpe_63d in top quintile, 0 if bottom quintile
        For regression: target = sharpe_63d

        Returns: (X, y, df_clean)
        """
        # Drop rows with missing Sharpe or features
        df_clean = df.dropna(subset=["sharpe_63d"] + self.FEATURE_COLS).copy()

        if len(df_clean) < 20:
            raise ValueError(f"Insufficient data: {len(df_clean)} rows after cleaning")

        # Create classification target: top quintile = 1, bottom quintile = 0
        q_high = df_clean["sharpe_63d"].quantile(0.6)
        q_low = df_clean["sharpe_63d"].quantile(0.4)

        df_clean["target_class"] = np.nan
        df_clean.loc[df_clean["sharpe_63d"] >= q_high, "target_class"] = 1
        df_clean.loc[df_clean["sharpe_63d"] <= q_low, "target_class"] = 0

        # For classification, drop the middle quintile
        df_class = df_clean.dropna(subset=["target_class"]).copy()
        df_class["target_class"] = df_class["target_class"].astype(int)

        # Sort by signal_date for time-series split
        if "signal_date" in df_clean.columns:
            df_clean = df_clean.sort_values("signal_date").reset_index(drop=True)
            df_class = df_class.sort_values("signal_date").reset_index(drop=True)

        X_reg = df_clean[self.FEATURE_COLS].values
        y_reg = df_clean["sharpe_63d"].values

        X_cls = df_class[self.FEATURE_COLS].values
        y_cls = df_class["target_class"].values

        return {
            "X_regression": X_reg,
            "y_regression": y_reg,
            "df_regression": df_clean,
            "X_classification": X_cls,
            "y_classification": y_cls,
            "df_classification": df_class,
        }

    def time_series_split(self, X: np.ndarray, y: np.ndarray, test_ratio: float = 0.2):
        """
        Strictly chronological train/test split. No shuffling.
        Data must already be sorted by time.
        """
        split_idx = int(len(X) * (1 - test_ratio))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        return X_train, X_test, y_train, y_test

    def train_all_models(self, data: dict) -> dict:
        """
        Train all three model types on both classification and regression tasks.

        Returns dict of trained models and their evaluation results.
        """
        results = {}

        # ===================== CLASSIFICATION =====================
        X_cls = data["X_classification"]
        y_cls = data["y_classification"]

        if len(X_cls) > 20:
            X_train, X_test, y_train, y_test = self.time_series_split(X_cls, y_cls)

            # Scale features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)

            # 1. Random Forest Classifier
            rf_cfg = self.model_cfg["random_forest"]
            rf = RandomForestClassifier(
                n_estimators=rf_cfg["n_estimators"],
                max_depth=rf_cfg["max_depth"],
                min_samples_leaf=rf_cfg["min_samples_leaf"],
                random_state=self.model_cfg["random_state"],
                n_jobs=-1,
            )
            rf.fit(X_train, y_train)
            y_pred_rf = rf.predict(X_test)
            y_proba_rf = rf.predict_proba(X_test)[:, 1] if len(rf.classes_) == 2 else None

            results["random_forest_cls"] = {
                "model": rf,
                "accuracy": accuracy_score(y_test, y_pred_rf),
                "confusion_matrix": confusion_matrix(y_test, y_pred_rf).tolist(),
                "classification_report": classification_report(y_test, y_pred_rf, output_dict=True),
                "auc": roc_auc_score(y_test, y_proba_rf) if y_proba_rf is not None else None,
                "feature_importance": dict(zip(self.FEATURE_COLS, rf.feature_importances_.tolist())),
                "predictions": y_pred_rf,
                "probabilities": y_proba_rf,
            }

            # 2. XGBoost Classifier
            xgb_cfg = self.model_cfg["xgboost"]
            xgb_model = xgb.XGBClassifier(
                n_estimators=xgb_cfg["n_estimators"],
                max_depth=xgb_cfg["max_depth"],
                learning_rate=xgb_cfg["learning_rate"],
                subsample=xgb_cfg["subsample"],
                random_state=self.model_cfg["random_state"],
                use_label_encoder=False,
                eval_metric="logloss",
                n_jobs=-1,
            )
            xgb_model.fit(X_train, y_train)
            y_pred_xgb = xgb_model.predict(X_test)
            y_proba_xgb = xgb_model.predict_proba(X_test)[:, 1] if len(xgb_model.classes_) == 2 else None

            results["xgboost_cls"] = {
                "model": xgb_model,
                "accuracy": accuracy_score(y_test, y_pred_xgb),
                "confusion_matrix": confusion_matrix(y_test, y_pred_xgb).tolist(),
                "classification_report": classification_report(y_test, y_pred_xgb, output_dict=True),
                "auc": roc_auc_score(y_test, y_proba_xgb) if y_proba_xgb is not None else None,
                "feature_importance": dict(zip(self.FEATURE_COLS, xgb_model.feature_importances_.tolist())),
                "predictions": y_pred_xgb,
                "probabilities": y_proba_xgb,
            }

            # 3. SVM Classifier
            svm_cfg = self.model_cfg["svm"]
            svm_model = SVC(
                kernel=svm_cfg["kernel"],
                C=svm_cfg["C"],
                gamma=svm_cfg["gamma"],
                probability=True,
                random_state=self.model_cfg["random_state"],
            )
            svm_model.fit(X_train_scaled, y_train)
            y_pred_svm = svm_model.predict(X_test_scaled)
            y_proba_svm = svm_model.predict_proba(X_test_scaled)[:, 1] if hasattr(svm_model, "predict_proba") else None

            results["svm_cls"] = {
                "model": svm_model,
                "accuracy": accuracy_score(y_test, y_pred_svm),
                "confusion_matrix": confusion_matrix(y_test, y_pred_svm).tolist(),
                "classification_report": classification_report(y_test, y_pred_svm, output_dict=True),
                "auc": roc_auc_score(y_test, y_proba_svm) if y_proba_svm is not None else None,
                "feature_importance": None,  # SVM doesn't have native feature importance
                "predictions": y_pred_svm,
                "probabilities": y_proba_svm,
            }

            # Store test data for evaluation
            results["_test_data_cls"] = {
                "X_test": X_test,
                "X_test_scaled": X_test_scaled,
                "y_test": y_test,
                "df_test": data["df_classification"].iloc[-len(y_test):],
            }

        # ===================== REGRESSION =====================
        X_reg = data["X_regression"]
        y_reg = data["y_regression"]

        if len(X_reg) > 20:
            X_train_r, X_test_r, y_train_r, y_test_r = self.time_series_split(X_reg, y_reg)
            X_train_r_scaled = self.scaler.fit_transform(X_train_r)
            X_test_r_scaled = self.scaler.transform(X_test_r)

            # RF Regressor
            rf_reg = RandomForestRegressor(
                n_estimators=self.model_cfg["random_forest"]["n_estimators"],
                max_depth=self.model_cfg["random_forest"]["max_depth"],
                random_state=self.model_cfg["random_state"],
                n_jobs=-1,
            )
            rf_reg.fit(X_train_r, y_train_r)
            y_pred_rf_r = rf_reg.predict(X_test_r)

            results["random_forest_reg"] = {
                "model": rf_reg,
                "mse": mean_squared_error(y_test_r, y_pred_rf_r),
                "r2": r2_score(y_test_r, y_pred_rf_r),
                "feature_importance": dict(zip(self.FEATURE_COLS, rf_reg.feature_importances_.tolist())),
                "predictions": y_pred_rf_r,
            }

            # XGBoost Regressor
            xgb_reg = xgb.XGBRegressor(
                n_estimators=self.model_cfg["xgboost"]["n_estimators"],
                max_depth=self.model_cfg["xgboost"]["max_depth"],
                learning_rate=self.model_cfg["xgboost"]["learning_rate"],
                random_state=self.model_cfg["random_state"],
                n_jobs=-1,
            )
            xgb_reg.fit(X_train_r, y_train_r)
            y_pred_xgb_r = xgb_reg.predict(X_test_r)

            results["xgboost_reg"] = {
                "model": xgb_reg,
                "mse": mean_squared_error(y_test_r, y_pred_xgb_r),
                "r2": r2_score(y_test_r, y_pred_xgb_r),
                "feature_importance": dict(zip(self.FEATURE_COLS, xgb_reg.feature_importances_.tolist())),
                "predictions": y_pred_xgb_r,
            }

            # SVM Regressor
            svr_model = SVR(
                kernel=self.model_cfg["svm"]["kernel"],
                C=self.model_cfg["svm"]["C"],
                gamma=self.model_cfg["svm"]["gamma"],
            )
            svr_model.fit(X_train_r_scaled, y_train_r)
            y_pred_svr = svr_model.predict(X_test_r_scaled)

            results["svm_reg"] = {
                "model": svr_model,
                "mse": mean_squared_error(y_test_r, y_pred_svr),
                "r2": r2_score(y_test_r, y_pred_svr),
                "feature_importance": None,
                "predictions": y_pred_svr,
            }

            results["_test_data_reg"] = {
                "X_test": X_test_r,
                "X_test_scaled": X_test_r_scaled,
                "y_test": y_test_r,
                "df_test": data["df_regression"].iloc[-len(y_test_r):],
            }

        self.models = results
        self.trained = True
        return results

    def plot_feature_importance(self, results: dict):
        """Plot feature importance for Random Forest and XGBoost."""
        for model_name in ["random_forest_cls", "xgboost_cls", "random_forest_reg", "xgboost_reg"]:
            if model_name not in results or results[model_name].get("feature_importance") is None:
                continue

            fi = results[model_name]["feature_importance"]
            sorted_fi = sorted(fi.items(), key=lambda x: abs(x[1]), reverse=True)
            features, importances = zip(*sorted_fi)

            fig, ax = plt.subplots(figsize=(10, 6))
            ax.barh(range(len(features)), importances, color="steelblue")
            ax.set_yticks(range(len(features)))
            ax.set_yticklabels(features)
            ax.set_xlabel("Importance")
            ax.set_title(f"Feature Importance — {model_name}")
            ax.invert_yaxis()
            plt.tight_layout()

            filepath = self.output_dir / f"feature_importance_{model_name}.png"
            fig.savefig(filepath, dpi=150)
            plt.close(fig)
            logger.info(f"Feature importance plot saved: {filepath}")

    def plot_learning_curves(self, data: dict):
        """Plot learning curves to analyze bias-variance tradeoff."""
        X = data["X_classification"]
        y = data["y_classification"]

        if len(X) < 30:
            logger.warning("Insufficient data for learning curves")
            return

        models = {
            "Random Forest": RandomForestClassifier(
                n_estimators=100, max_depth=6, random_state=42
            ),
            "XGBoost": xgb.XGBClassifier(
                n_estimators=100, max_depth=4, random_state=42,
                use_label_encoder=False, eval_metric="logloss"
            ),
            "SVM": SVC(kernel="rbf", random_state=42),
        }

        tscv = TimeSeriesSplit(n_splits=min(5, len(X) // 10))

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        for idx, (name, model) in enumerate(models.items()):
            X_input = self.scaler.fit_transform(X) if name == "SVM" else X

            try:
                train_sizes, train_scores, val_scores = learning_curve(
                    model, X_input, y,
                    cv=tscv,
                    n_jobs=-1,
                    train_sizes=np.linspace(0.2, 1.0, 8),
                    scoring="accuracy",
                )

                train_mean = train_scores.mean(axis=1)
                train_std = train_scores.std(axis=1)
                val_mean = val_scores.mean(axis=1)
                val_std = val_scores.std(axis=1)

                ax = axes[idx]
                ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color="blue")
                ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.1, color="orange")
                ax.plot(train_sizes, train_mean, "o-", color="blue", label="Training score")
                ax.plot(train_sizes, val_mean, "o-", color="orange", label="Validation score")
                ax.set_title(f"{name}\nBias-Variance Analysis")
                ax.set_xlabel("Training Set Size")
                ax.set_ylabel("Accuracy")
                ax.legend(loc="lower right")
                ax.grid(True, alpha=0.3)

                # Annotate bias and variance
                bias = 1 - val_mean[-1]
                variance = train_mean[-1] - val_mean[-1]
                ax.text(0.05, 0.05, f"Bias ≈ {bias:.3f}\nVariance ≈ {variance:.3f}",
                        transform=ax.transAxes, fontsize=9, verticalalignment="bottom",
                        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8))
            except Exception as e:
                logger.warning(f"Learning curve failed for {name}: {e}")
                axes[idx].text(0.5, 0.5, f"Failed: {str(e)[:50]}", ha="center", va="center")

        plt.tight_layout()
        filepath = self.output_dir / "learning_curves.png"
        fig.savefig(filepath, dpi=150)
        plt.close(fig)
        logger.info(f"Learning curves saved: {filepath}")

    def generate_evaluation_report(self, results: dict) -> str:
        """Generate a comprehensive model evaluation report."""
        lines = [
            "# Model Evaluation Report\n",
            "## Classification Models (Top vs Bottom Quintile)\n",
        ]

        for model_name in ["random_forest_cls", "xgboost_cls", "svm_cls"]:
            if model_name not in results:
                continue
            r = results[model_name]
            lines.append(f"### {model_name.replace('_cls', '').replace('_', ' ').title()}\n")
            lines.append(f"- **Accuracy**: {r['accuracy']:.4f}")
            if r.get("auc"):
                lines.append(f"- **AUC**: {r['auc']:.4f}")
            lines.append(f"- **Confusion Matrix**: {r['confusion_matrix']}")
            if r.get("feature_importance"):
                top5 = sorted(r["feature_importance"].items(), key=lambda x: x[1], reverse=True)[:5]
                lines.append("- **Top 5 Features**:")
                for feat, imp in top5:
                    lines.append(f"  - {feat}: {imp:.4f}")
            lines.append("")

        lines.append("## Regression Models (Sharpe Ratio Prediction)\n")

        for model_name in ["random_forest_reg", "xgboost_reg", "svm_reg"]:
            if model_name not in results:
                continue
            r = results[model_name]
            lines.append(f"### {model_name.replace('_reg', '').replace('_', ' ').title()}\n")
            lines.append(f"- **MSE**: {r['mse']:.6f}")
            lines.append(f"- **R²**: {r['r2']:.4f}")
            if r.get("feature_importance"):
                top5 = sorted(r["feature_importance"].items(), key=lambda x: x[1], reverse=True)[:5]
                lines.append("- **Top 5 Features**:")
                for feat, imp in top5:
                    lines.append(f"  - {feat}: {imp:.4f}")
            lines.append("")

        report = "\n".join(lines)
        filepath = self.output_dir / "model_evaluation_report.md"
        filepath.write_text(report, encoding="utf-8")
        logger.info(f"Evaluation report saved: {filepath}")

        return report
