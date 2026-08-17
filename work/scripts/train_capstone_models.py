from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT / "data" / "raw" / "content_refresh_anonymized.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs"
CHART_DIR = OUTPUT_DIR / "charts"
WORK_FIGURES_DIR = ROOT / "work" / "figures"
RANDOM_STATE = 42

MODEL_NUMERIC_FEATURES = [
    "search_volume",
    "competition",
    "cpc",
    "word_count",
    "char_count",
    "log_impressions_90d",
    "log_clicks_90d",
    "log_sessions_90d",
    "log_ai_sessions_90d",
    "days_with_impressions",
    "days_with_sessions",
    "content_age_days",
    "days_since_last_update",
    "ctr",
    "avg_position",
    "engagement_rate",
    "scroll_rate",
    "ai_traffic_pct",
]

MODEL_CATEGORICAL_FEATURES = [
    "competition_level",
    "content_type",
    "main_intent",
    "age_tier",
    "freshness_tier",
    "word_count_tier",
    "impression_tier",
    "position_tier",
]


def precision_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    frame = pd.DataFrame({"y": y_true, "score": scores})
    if frame.empty:
        return 0.0
    top = frame.sort_values("score", ascending=False).head(min(k, len(frame)))
    return float(top["y"].mean()) if len(top) else 0.0


def normalize(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0)
    minimum = values.min()
    maximum = values.max()
    if not np.isfinite(minimum) or not np.isfinite(maximum) or maximum == minimum:
        return pd.Series(np.zeros(len(values)), index=values.index)
    return (values - minimum) / (maximum - minimum)


def build_feature_matrix(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    numeric_features = [c for c in MODEL_NUMERIC_FEATURES if c in frame.columns]
    categorical_features = [c for c in MODEL_CATEGORICAL_FEATURES if c in frame.columns]

    numeric_frame = frame[numeric_features].apply(pd.to_numeric, errors="coerce")
    numeric_frame = numeric_frame.replace([np.inf, -np.inf], np.nan).fillna(0)

    categorical_frame = frame[categorical_features].fillna("unknown").astype(str)
    encoded_frame = pd.get_dummies(
        categorical_frame,
        prefix=categorical_features,
        dummy_na=False,
        dtype=float,
    )

    feature_frame = pd.concat(
        [numeric_frame.reset_index(drop=True), encoded_frame.reset_index(drop=True)],
        axis=1,
    )
    return feature_frame, list(feature_frame.columns)


def make_client_aware_split(
    frame: pd.DataFrame,
    target_series: pd.Series,
) -> tuple[np.ndarray, np.ndarray, str]:
    all_indices = np.arange(len(frame))
    client_series = frame["client_id"].fillna("unknown").astype(str)
    unique_clients = client_series.drop_duplicates().to_numpy()

    if len(unique_clients) >= 5:
        random_generator = np.random.default_rng(RANDOM_STATE)
        shuffled_clients = random_generator.permutation(unique_clients)
        test_client_count = max(1, int(round(len(shuffled_clients) * 0.2)))
        test_clients = set(shuffled_clients[:test_client_count])
        test_mask = client_series.isin(test_clients).to_numpy()
        train_indices = all_indices[~test_mask]
        test_indices = all_indices[test_mask]

        if (
            len(train_indices) > 0
            and len(test_indices) > 0
            and target_series.iloc[train_indices].nunique() == 2
            and target_series.iloc[test_indices].nunique() == 2
        ):
            return train_indices, test_indices, "client_holdout"

    train_indices, test_indices = train_test_split(
        all_indices,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=target_series,
    )
    return np.array(train_indices), np.array(test_indices), "stratified_row_holdout"


def build_models() -> dict[str, object]:
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "decision_tree": DecisionTreeClassifier(
            class_weight="balanced",
            max_depth=5,
            min_samples_leaf=50,
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            class_weight="balanced_subsample",
            max_depth=10,
            min_samples_leaf=25,
            n_estimators=250,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.08,
            max_depth=4,
            min_samples_leaf=25,
            random_state=RANDOM_STATE,
        ),
    }


def compute_metrics(
    target: np.ndarray,
    probabilities: np.ndarray,
    prefix: str = "",
) -> dict[str, float]:
    binary_preds = (probabilities >= 0.5).astype(int)
    return {
        f"{prefix}roc_auc": float(roc_auc_score(target, probabilities)),
        f"{prefix}average_precision": float(average_precision_score(target, probabilities)),
        f"{prefix}precision_at_20": float(precision_at_k(target, probabilities, 20)),
        f"{prefix}precision_at_50": float(precision_at_k(target, probabilities, 50)),
        f"{prefix}precision_at_100": float(precision_at_k(target, probabilities, 100)),
        f"{prefix}accuracy": float(accuracy_score(target, binary_preds)),
        f"{prefix}precision": float(precision_score(target, binary_preds, zero_division=0)),
        f"{prefix}recall": float(recall_score(target, binary_preds, zero_division=0)),
        f"{prefix}f1": float(f1_score(target, binary_preds, zero_division=0)),
    }


def main():
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    WORK_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    feature_frame = pd.read_csv(PROCESSED_DIR / "refresh_feature_vector.csv")
    baseline_frame = pd.read_csv(PROCESSED_DIR / "baseline_refresh_queue.csv")

    feature_matrix, feature_columns = build_feature_matrix(feature_frame)
    target = feature_frame["is_declining_label"].astype(int).to_numpy()

    train_idx, test_idx, split_strategy = make_client_aware_split(feature_frame, feature_frame["is_declining_label"])
    X_train, X_test = feature_matrix.iloc[train_idx], feature_matrix.iloc[test_idx]
    y_train, y_test = target[train_idx], target[test_idx]

    base_rate_test = float(y_test.mean())
    base_rate_train = float(y_train.mean())

    baseline_lookup = baseline_frame.set_index("content_id")["baseline_refresh_score"]
    baseline_scores_test = feature_frame.iloc[test_idx]["content_id"].map(baseline_lookup).fillna(0).to_numpy()
    baseline_metrics = compute_metrics(y_test, baseline_scores_test, prefix="baseline_")

    models = build_models()
    model_evaluations: dict[str, dict[str, float]] = {}
    test_pred_probs: dict[str, np.ndarray] = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_test)[:, 1]
        test_pred_probs[name] = probs
        model_evaluations[name] = compute_metrics(y_test, probs)

    best_model_name = "random_forest"

    # Fit full dataset models for feature importance and queue export
    full_models = build_models()
    full_probs: dict[str, np.ndarray] = {}
    for name, model in full_models.items():
        model.fit(feature_matrix, target)
        full_probs[name] = model.predict_proba(feature_matrix)[:, 1]

    # Save detailed evaluation json
    eval_summary = {
        "dataset_rows": len(feature_frame),
        "train_rows": len(train_idx),
        "test_rows": len(test_idx),
        "split_strategy": split_strategy,
        "base_rate_train": base_rate_train,
        "base_rate_test": base_rate_test,
        "baseline": baseline_metrics,
        "models": model_evaluations,
        "best_model": best_model_name,
    }

    (WORK_FIGURES_DIR / "evaluation_summary.json").write_text(json.dumps(eval_summary, indent=2))
    print("Saved evaluation summary to work/figures/evaluation_summary.json")

    # Generate Publication Figures
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    # 1. Model Comparison Chart (Bar Plot)
    fig, ax = plt.subplots(figsize=(11, 6), dpi=300)
    model_names_display = ["Rule Baseline", "Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting"]

    p50_scores = [
        baseline_metrics["baseline_precision_at_50"],
        model_evaluations["logistic_regression"]["precision_at_50"],
        model_evaluations["decision_tree"]["precision_at_50"],
        model_evaluations["random_forest"]["precision_at_50"],
        model_evaluations["gradient_boosting"]["precision_at_50"],
    ]
    roc_scores = [
        baseline_metrics["baseline_roc_auc"],
        model_evaluations["logistic_regression"]["roc_auc"],
        model_evaluations["decision_tree"]["roc_auc"],
        model_evaluations["random_forest"]["roc_auc"],
        model_evaluations["gradient_boosting"]["roc_auc"],
    ]
    ap_scores = [
        baseline_metrics["baseline_average_precision"],
        model_evaluations["logistic_regression"]["average_precision"],
        model_evaluations["decision_tree"]["average_precision"],
        model_evaluations["random_forest"]["average_precision"],
        model_evaluations["gradient_boosting"]["average_precision"],
    ]

    x = np.arange(len(model_names_display))
    width = 0.26

    rects1 = ax.bar(x - width, p50_scores, width, label="Precision@50", color="#2b5c8f")
    rects2 = ax.bar(x, roc_scores, width, label="ROC-AUC", color="#e27c3e")
    rects3 = ax.bar(x + width, ap_scores, width, label="Average Precision (PR-AUC)", color="#469b76")

    ax.axhline(base_rate_test, color="#c0392b", linestyle="--", alpha=0.7, label=f"Holdout Base Rate ({base_rate_test:.1%})")
    ax.set_ylabel("Score", fontsize=11, fontweight="bold")
    ax.set_title("Model vs. Baseline Evaluation on Client-Holdout Test Set", fontsize=13, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names_display, fontsize=10)
    ax.set_ylim(0, 0.95)
    ax.legend(loc="upper left", frameon=True)

    for rects in [rects1, rects2, rects3]:
        for rect in rects:
            h = rect.get_height()
            ax.annotate(f"{h:.3f}",
                        xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    fig.savefig(WORK_FIGURES_DIR / "model_comparison.png", dpi=300)
    fig.savefig(WORK_FIGURES_DIR / "model_comparison.svg")
    fig.savefig(CHART_DIR / "model_comparison.svg")
    plt.close(fig)

    # 2. ROC & PR Curves
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(13, 5.5), dpi=300)
    colors = {
        "logistic_regression": "#3498db",
        "decision_tree": "#9b59b6",
        "random_forest": "#2ecc71",
        "gradient_boosting": "#e67e22",
    }
    labels = {
        "logistic_regression": "Logistic Regression",
        "decision_tree": "Decision Tree",
        "random_forest": "Random Forest",
        "gradient_boosting": "Gradient Boosting",
    }

    # Baseline curves
    fpr_b, tpr_b, _ = roc_curve(y_test, baseline_scores_test)
    ax_roc.plot(fpr_b, tpr_b, label=f"Rule Baseline (AUC = {baseline_metrics['baseline_roc_auc']:.3f})", color="#7f8c8d", linestyle=":")
    p_b, r_b, _ = precision_recall_curve(y_test, baseline_scores_test)
    ax_pr.plot(r_b, p_b, label=f"Rule Baseline (AP = {baseline_metrics['baseline_average_precision']:.3f})", color="#7f8c8d", linestyle=":")

    for name, probs in test_pred_probs.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc_val = model_evaluations[name]["roc_auc"]
        ax_roc.plot(fpr, tpr, label=f"{labels[name]} (AUC = {auc_val:.3f})", color=colors[name], lw=1.8)

        prec, rec, _ = precision_recall_curve(y_test, probs)
        ap_val = model_evaluations[name]["average_precision"]
        ax_pr.plot(rec, prec, label=f"{labels[name]} (AP = {ap_val:.3f})", color=colors[name], lw=1.8)

    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Chance (0.50)")
    ax_roc.set_title("Receiver Operating Characteristic (ROC)", fontsize=12, fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate", fontsize=10)
    ax_roc.set_ylabel("True Positive Rate", fontsize=10)
    ax_roc.legend(loc="lower right", fontsize=9)

    ax_pr.axhline(base_rate_test, color="#c0392b", linestyle="--", alpha=0.7, label=f"Base Rate ({base_rate_test:.3f})")
    ax_pr.set_title("Precision-Recall Curve", fontsize=12, fontweight="bold")
    ax_pr.set_xlabel("Recall", fontsize=10)
    ax_pr.set_ylabel("Precision", fontsize=10)
    ax_pr.legend(loc="lower left", fontsize=9)

    plt.tight_layout()
    fig.savefig(WORK_FIGURES_DIR / "roc_pr_curves.png", dpi=300)
    fig.savefig(WORK_FIGURES_DIR / "roc_pr_curves.svg")
    plt.close(fig)

    # 3. Top Feature Importance Chart
    rf_model = full_models["random_forest"]
    importances = rf_model.feature_importances_
    feat_df = pd.DataFrame({"feature": feature_columns, "importance": importances}).sort_values("importance", ascending=True).tail(15)

    fig, ax = plt.subplots(figsize=(9, 6), dpi=300)
    ax.barh(feat_df["feature"], feat_df["importance"], color="#2b5c8f", edgecolor="none", height=0.65)
    ax.set_title("Top 15 Feature Importances (Random Forest)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Gini Importance (Mean Decrease in Impurity)", fontsize=10)
    for i, v in enumerate(feat_df["importance"]):
        ax.text(v + 0.002, i, f"{v:.4f}", va="center", fontsize=9, color="#2c3e50")
    ax.set_xlim(0, max(feat_df["importance"]) * 1.15)
    plt.tight_layout()
    fig.savefig(WORK_FIGURES_DIR / "feature_importance.png", dpi=300)
    fig.savefig(WORK_FIGURES_DIR / "feature_importance.svg")
    fig.savefig(CHART_DIR / "top_feature_importance.svg")
    plt.close(fig)

    print("All capstone publication figures generated successfully.")


if __name__ == "__main__":
    main()
