"""
Stage 2: Model A - TF-IDF + Logistic Regression Baseline
Trains a classical NLP pipeline for customer support ticket intent classification.
Evaluates on validation and held-out test sets, generates metrics and confusion matrices.
"""

import json
import time
import sys
from pathlib import Path
from typing import Dict, Any, Tuple

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    brier_score_loss,
)

from src.config import (
    BASELINE_MODEL_DIR,
    FIGURES_DIR,
    METRICS_DIR,
    RANDOM_SEED,
    TEXT_COL,
    PRIMARY_TARGET,
    INTENT_TO_CATEGORY,
)
from src.data_loader import get_data_splits


def build_baseline_pipeline() -> Pipeline:
    """
    Construct the TF-IDF + Logistic Regression pipeline.
    Uses unigrams and bigrams, sublinear term-frequency scaling, and multinomial L2 logistic regression.
    """
    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=15000,
                    sublinear_tf=True,
                    strip_accents="unicode",
                    lowercase=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=2.0,
                    max_iter=1000,
                    random_state=RANDOM_SEED,
                    solver="lbfgs",
                ),
            ),
        ]
    )
    return pipeline


def train_baseline(
    train_df: pd.DataFrame,
    save_model: bool = True,
) -> Tuple[Pipeline, float]:
    """
    Train the baseline pipeline strictly on the training split.
    Measures and returns training duration in seconds.
    """
    X_train = train_df[TEXT_COL].values
    y_train = train_df[PRIMARY_TARGET].values

    print(f"[Baseline] Training TF-IDF + Logistic Regression on {len(X_train)} samples...")
    start_time = time.time()
    
    pipeline = build_baseline_pipeline()
    pipeline.fit(X_train, y_train)
    
    train_duration = time.time() - start_time
    print(f"[Baseline] Training completed in {train_duration:.2f} seconds.")

    if save_model:
        BASELINE_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model_path = BASELINE_MODEL_DIR / "tfidf_logreg_pipeline.joblib"
        classes_path = BASELINE_MODEL_DIR / "classes.json"
        
        joblib.dump(pipeline, model_path)
        classes_list = list(pipeline.classes_)
        with open(classes_path, "w", encoding="utf-8") as f:
            json.dump(classes_list, f, indent=4)
            
        print(f"[Baseline] Model saved to: {model_path}")
        print(f"[Baseline] Classes saved to: {classes_path} ({len(classes_list)} classes)")

    return pipeline, train_duration


def evaluate_baseline(
    pipeline: Pipeline,
    df: pd.DataFrame,
    split_name: str = "test",
) -> Dict[str, Any]:
    """
    Evaluate the baseline pipeline on a specific dataset split.
    Computes accuracy, macro/weighted precision, recall, F1, latency, and calibration metrics.
    """
    X = df[TEXT_COL].values
    y_true = df[PRIMARY_TARGET].values

    # Measure batch inference latency
    start_inference = time.time()
    y_pred = pipeline.predict(X)
    probs = pipeline.predict_proba(X)
    total_infer_time = time.time() - start_inference
    avg_latency_ms = (total_infer_time / len(X)) * 1000.0

    # Max probability (raw confidence)
    confidences = np.max(probs, axis=1)

    # Core classification metrics
    acc = accuracy_score(y_true, y_pred)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    # Per-class metrics
    class_names = list(pipeline.classes_)
    class_p, class_r, class_f1, class_supp = precision_recall_fscore_support(
        y_true, y_pred, labels=class_names, average=None, zero_division=0
    )
    per_class_metrics = {
        name: {
            "precision": float(p),
            "recall": float(r),
            "f1": float(f),
            "support": int(s),
        }
        for name, p, r, f, s in zip(class_names, class_p, class_r, class_f1, class_supp)
    }

    # Brier score loss (multiclass calibration assessment)
    # One-hot encode y_true for Brier score calculation
    y_true_indices = [class_names.index(label) for label in y_true]
    one_hot_y = np.zeros_like(probs)
    for i, idx in enumerate(y_true_indices):
        one_hot_y[i, idx] = 1.0
    multiclass_brier = float(np.mean(np.sum((probs - one_hot_y) ** 2, axis=1)))

    # Secondary target evaluation: map predicted intents to parent categories
    y_pred_category = [INTENT_TO_CATEGORY.get(intent, "UNKNOWN") for intent in y_pred]
    y_true_category = df["category"].values
    cat_accuracy = float(accuracy_score(y_true_category, y_pred_category))

    results = {
        "split": split_name,
        "sample_count": int(len(X)),
        "accuracy": float(acc),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "category_level_accuracy": cat_accuracy,
        "multiclass_brier_score": multiclass_brier,
        "avg_confidence": float(np.mean(confidences)),
        "median_confidence": float(np.median(confidences)),
        "avg_latency_ms": float(avg_latency_ms),
        "per_class": per_class_metrics,
    }

    return results, y_pred, probs, confidences


def plot_baseline_results(
    pipeline: Pipeline,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidences: np.ndarray,
) -> None:
    """Generate confusion matrix and confidence distribution charts."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    class_names = list(pipeline.classes_)

    # 1. Normalized Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=class_names, normalize="true")
    plt.figure(figsize=(16, 14))
    sns.heatmap(
        cm,
        annot=False,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Normalized Accuracy"},
    )
    plt.title(
        "TF-IDF + Logistic Regression: Normalized Confusion Matrix (Test Set)",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    plt.xlabel("Predicted Intent", fontsize=11)
    plt.ylabel("True Intent", fontsize=11)
    plt.xticks(rotation=90, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    cm_path = FIGURES_DIR / "05_baseline_confusion_matrix.png"
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"[Baseline] Saved confusion matrix to: {cm_path}")

    # 2. Confidence Distribution: Correct vs Incorrect Predictions
    correct_mask = (y_true == y_pred)
    plt.figure(figsize=(10, 5))
    sns.histplot(
        confidences[correct_mask],
        bins=25,
        color="#2b5c8f",
        label=f"Correct ({np.sum(correct_mask):,})",
        stat="density",
        common_norm=False,
        kde=True,
    )
    sns.histplot(
        confidences[~correct_mask],
        bins=25,
        color="#e76f51",
        label=f"Incorrect ({np.sum(~correct_mask):,})",
        stat="density",
        common_norm=False,
        kde=True,
    )
    plt.title(
        "Baseline Confidence Distribution (Correct vs. Incorrect Predictions)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    plt.xlabel("Predicted Softmax Probability (Raw Confidence)", fontsize=11)
    plt.ylabel("Density", fontsize=11)
    plt.legend()
    plt.tight_layout()
    conf_path = FIGURES_DIR / "06_baseline_confidence_distribution.png"
    plt.savefig(conf_path, dpi=300)
    plt.close()
    print(f"[Baseline] Saved confidence distribution plot to: {conf_path}")


def get_top_features_per_class(pipeline: Pipeline, top_n: int = 5) -> Dict[str, list]:
    """Extract top positive n-grams per class from the Logistic Regression weights."""
    vectorizer = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    feature_names = np.array(vectorizer.get_feature_names_out())
    top_features = {}

    for i, class_label in enumerate(clf.classes_):
        top_indices = np.argsort(clf.coef_[i])[-top_n:][::-1]
        top_features[class_label] = feature_names[top_indices].tolist()

    return top_features


def run_baseline_experiment() -> Dict[str, Any]:
    """Complete execution pipeline for Stage 2 baseline model."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    
    # 1. Load data splits
    train_df, val_df, test_df = get_data_splits()

    # 2. Train baseline
    pipeline, train_time = train_baseline(train_df, save_model=True)

    # 3. Evaluate on Validation set
    val_results, _, _, _ = evaluate_baseline(pipeline, val_df, split_name="validation")

    # 4. Evaluate on Test set
    test_results, y_pred_test, probs_test, confidences_test = evaluate_baseline(
        pipeline, test_df, split_name="test"
    )

    # 5. Extract top predictive n-grams
    top_features = get_top_features_per_class(pipeline, top_n=5)

    # 6. Generate plots
    plot_baseline_results(pipeline, test_df[PRIMARY_TARGET].values, y_pred_test, confidences_test)

    # 7. Aggregate and export metrics
    full_baseline_metrics = {
        "model_name": "TF-IDF + Logistic Regression",
        "training_time_seconds": round(train_time, 2),
        "validation_metrics": val_results,
        "test_metrics": test_results,
        "sample_top_features": {k: top_features[k] for k in list(top_features.keys())[:5]},
    }

    metrics_file = METRICS_DIR / "baseline_metrics.json"
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(full_baseline_metrics, f, indent=4)
    print(f"[Baseline] Metrics exported to: {metrics_file}")

    return full_baseline_metrics


if __name__ == "__main__":
    print("=" * 60)
    print("STAGE 2: TRAINING & EVALUATING BASELINE (TF-IDF + LOGISTIC REGRESSION)")
    print("=" * 60)
    results = run_baseline_experiment()
    
    t = results["test_metrics"]
    print("\n" + "=" * 60)
    print("BASELINE TEST SET RESULTS SUMMARY")
    print("=" * 60)
    print(f"Accuracy:                 {t['accuracy']*100:.2f}%")
    print(f"Macro F1-Score:           {t['macro_f1']*100:.2f}%")
    print(f"Macro Precision:          {t['macro_precision']*100:.2f}%")
    print(f"Macro Recall:             {t['macro_recall']*100:.2f}%")
    print(f"Weighted F1-Score:        {t['weighted_f1']*100:.2f}%")
    print(f"Category-Level Accuracy:  {t['category_level_accuracy']*100:.2f}%")
    print(f"Average Confidence:       {t['avg_confidence']*100:.2f}%")
    print(f"Multiclass Brier Score:   {t['multiclass_brier_score']:.4f}")
    print(f"Inference Latency:        {t['avg_latency_ms']:.3f} ms / sample")
    print("=" * 60)
