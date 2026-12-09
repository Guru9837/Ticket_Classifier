"""
Stage 4: Confidence-Aware Ticket Routing and Decision System.
Novelty: Evaluates prediction confidence, calibrates probabilities, selects threshold
on validation set only, and routes high-confidence tickets to departments while escalating
uncertain queries to human triage.
"""

import json
import sys
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional

# Ensure project root in path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import (
    BASELINE_MODEL_DIR,
    TRANSFORMER_MODEL_DIR,
    FIGURES_DIR,
    METRICS_DIR,
    TEXT_COL,
    PRIMARY_TARGET,
    SECONDARY_TARGET,
    INTENT_TO_CATEGORY,
    CATEGORY_TO_DEPARTMENT,
    FALLBACK_DEPARTMENT,
    DEFAULT_CONFIDENCE_THRESHOLD,
)
from src.data_loader import get_data_splits


class ConfidenceAwareRouter:
    """
    Enterprise Decision System for automated ticket classification and routing.
    Enforces confidence gating to safeguard against automated misrouting.
    """

    def __init__(
        self,
        model_pipeline=None,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        fallback_department: str = FALLBACK_DEPARTMENT,
        model_type: str = "transformer",
    ):
        self.confidence_threshold = confidence_threshold
        self.fallback_department = fallback_department
        self.model_type = model_type

        if model_pipeline is not None:
            self.pipeline = model_pipeline
        elif model_type == "transformer" and (TRANSFORMER_MODEL_DIR / "config.json").exists():
            from src.transformer_model import DistilBertClassifier

            self.pipeline = DistilBertClassifier(model_dir=TRANSFORMER_MODEL_DIR)
        else:
            # Fallback to trained baseline pipeline
            self.model_type = "baseline"
            model_path = BASELINE_MODEL_DIR / "tfidf_logreg_pipeline.joblib"
            if not model_path.exists():
                raise FileNotFoundError(f"Model file not found at: {model_path}. Run Stage 2 first.")
            self.pipeline = joblib.load(model_path)

        self.classes_ = list(self.pipeline.classes_)

    def predict_ticket(self, text: str) -> Dict[str, Any]:
        """
        Process a single ticket text:
        Predicts intent, calculates confidence, infers category, and issues routing recommendation.
        """
        cleaned_text = str(text).strip()
        if not cleaned_text:
            return {
                "ticket_text": text,
                "predicted_intent": "UNKNOWN",
                "predicted_category": "UNKNOWN",
                "confidence": 0.0,
                "confidence_percent": "0.0%",
                "status": "HUMAN_REVIEW_REQUIRED",
                "routing_decision": "ESCALATE",
                "recommended_department": self.fallback_department,
                "reason": "Empty input text.",
            }

        # Predict probability distribution
        probs = self.pipeline.predict_proba([cleaned_text])[0]
        max_idx = int(np.argmax(probs))
        confidence = float(probs[max_idx])
        predicted_intent = self.classes_[max_idx]

        # Map to Parent Category and Department
        predicted_category = INTENT_TO_CATEGORY.get(predicted_intent, "UNKNOWN")
        target_department = CATEGORY_TO_DEPARTMENT.get(predicted_category, "General Triage Desk")

        # Routing decision based on threshold
        if confidence >= self.confidence_threshold:
            status = "AUTOMATICALLY_ROUTED"
            routing_decision = "AUTO_ASSIGN"
            recommended_department = target_department
            reason = f"Confidence ({confidence*100:.1f}%) meets threshold ({self.confidence_threshold*100:.1f}%)."
        else:
            status = "HUMAN_REVIEW_REQUIRED"
            routing_decision = "ESCALATE"
            recommended_department = self.fallback_department
            reason = (
                f"Confidence ({confidence*100:.1f}%) is below threshold ({self.confidence_threshold*100:.1f}%). "
                f"Ticket queued for human specialist validation."
            )

        # Top 3 alternative predictions for human review assistance
        top3_indices = np.argsort(probs)[-3:][::-1]
        top3_intents = [
            {"intent": self.classes_[idx], "confidence": round(float(probs[idx]) * 100, 2)}
            for idx in top3_indices
        ]

        return {
            "ticket_text": text,
            "predicted_intent": predicted_intent,
            "predicted_category": predicted_category,
            "confidence": round(confidence, 4),
            "confidence_percent": f"{confidence*100:.2f}%",
            "threshold_applied": self.confidence_threshold,
            "status": status,
            "routing_decision": routing_decision,
            "recommended_department": recommended_department,
            "suggested_target_department": target_department,
            "top3_candidates": top3_intents,
            "reason": reason,
        }

    def route_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """Process a batch of tickets."""
        return [self.predict_ticket(t) for t in texts]


def sweep_confidence_thresholds(
    y_true: np.ndarray,
    probs: np.ndarray,
    class_names: List[str],
    thresholds: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """
    Simulate decision routing across varying confidence thresholds (e.g. 0.50 to 0.99).
    Calculates Coverage, Routed Accuracy, Routed Error Rate, and Human Escalation Rate.
    """
    if thresholds is None:
        thresholds = np.linspace(0.50, 0.99, 50)

    pred_indices = np.argmax(probs, axis=1)
    y_pred = np.array([class_names[idx] for idx in pred_indices])
    confidences = np.max(probs, axis=1)

    results = []
    total_samples = len(y_true)

    for tau in thresholds:
        routed_mask = confidences >= tau
        routed_count = int(np.sum(routed_mask))
        escalated_count = total_samples - routed_count
        coverage = routed_count / total_samples

        if routed_count > 0:
            correct_routed = int(np.sum(y_true[routed_mask] == y_pred[routed_mask]))
            routed_accuracy = correct_routed / routed_count
            routed_error_rate = 1.0 - routed_accuracy
        else:
            routed_accuracy = 1.0
            routed_error_rate = 0.0

        results.append(
            {
                "threshold": float(tau),
                "total_samples": total_samples,
                "routed_count": routed_count,
                "escalated_count": escalated_count,
                "coverage": float(coverage),
                "human_review_rate": float(1.0 - coverage),
                "routed_accuracy": float(routed_accuracy),
                "routed_error_rate": float(routed_error_rate),
            }
        )

    return pd.DataFrame(results)


def select_optimal_threshold(
    sweep_df: pd.DataFrame,
    max_acceptable_error: float = 0.005,  # 0.5% max error on automated tickets
) -> float:
    """
    Select optimal confidence threshold strictly on validation data.
    Finds the lowest threshold (maximum coverage) that satisfies the max acceptable error constraint.
    """
    eligible = sweep_df[sweep_df["routed_error_rate"] <= max_acceptable_error]
    if len(eligible) > 0:
        # Choose the one with highest coverage (lowest threshold among eligible)
        optimal_row = eligible.sort_values(by=["coverage", "threshold"], ascending=[False, True]).iloc[0]
        optimal_tau = optimal_row["threshold"]
    else:
        # Fallback to threshold with lowest error
        optimal_row = sweep_df.sort_values(by="routed_error_rate").iloc[0]
        optimal_tau = optimal_row["threshold"]

    return float(optimal_tau)


def compute_calibration_curve(
    y_true: np.ndarray,
    probs: np.ndarray,
    class_names: List[str],
    n_bins: int = 10,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Compute reliability diagram bins and Expected Calibration Error (ECE).
    ECE = sum(|acc(bin) - conf(bin)| * (|bin| / N))
    """
    pred_indices = np.argmax(probs, axis=1)
    y_pred = np.array([class_names[idx] for idx in pred_indices])
    confidences = np.max(probs, axis=1)
    accuracies = (y_true == y_pred).astype(float)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    bin_confs, bin_accs = [], []
    ece = 0.0
    n = len(y_true)

    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]

        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        bin_size = np.sum(in_bin)

        if bin_size > 0:
            avg_conf = float(np.mean(confidences[in_bin]))
            avg_acc = float(np.mean(accuracies[in_bin]))
            bin_confs.append(avg_conf)
            bin_accs.append(avg_acc)
            ece += (bin_size / n) * abs(avg_acc - avg_conf)

    return np.array(bin_confs), np.array(bin_accs), float(ece)


def plot_routing_and_calibration_curves(
    sweep_df: pd.DataFrame,
    optimal_tau: float,
    bin_confs: np.ndarray,
    bin_accs: np.ndarray,
    ece: float,
) -> None:
    """Generate publication-ready routing trade-off and calibration plots."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------
    # 1. Routing Coverage vs. Error Rate Trade-Off Curve
    # -------------------------------------------------------------
    fig, ax1 = plt.subplots(figsize=(9, 5.5))

    color_cov = "#1f77b4"
    ax1.set_xlabel("Confidence Threshold ($\\tau$)", fontsize=11)
    ax1.set_ylabel("Automated Routing Coverage (%)", color=color_cov, fontsize=11)
    line1 = ax1.plot(
        sweep_df["threshold"],
        sweep_df["coverage"] * 100,
        color=color_cov,
        linewidth=2.5,
        label="Coverage (%)",
    )
    ax1.tick_params(axis="y", labelcolor=color_cov)
    ax1.set_ylim(0, 105)

    ax2 = ax1.twinx()
    color_err = "#d95f02"
    ax2.set_ylabel("Error Rate on Routed Tickets (%)", color=color_err, fontsize=11)
    line2 = ax2.plot(
        sweep_df["threshold"],
        sweep_df["routed_error_rate"] * 100,
        color=color_err,
        linewidth=2.5,
        linestyle="--",
        label="Routing Error Rate (%)",
    )
    ax2.tick_params(axis="y", labelcolor=color_err)
    ax2.set_ylim(0, max(5.0, sweep_df["routed_error_rate"].max() * 100 * 1.2))

    # Mark optimal threshold
    opt_row = sweep_df[np.isclose(sweep_df["threshold"], optimal_tau, atol=1e-3)].iloc[0]
    ax1.axvline(optimal_tau, color="black", linestyle=":", label=f"Selected $\\tau^* = {optimal_tau:.2f}$")

    plt.title(
        "Confidence-Aware Routing: Coverage vs. Error Rate Trade-off",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )

    lines = line1 + line2 + [ax1.get_lines()[-1]]
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="center left")

    plt.tight_layout()
    curve_path = FIGURES_DIR / "09_routing_coverage_vs_error.png"
    plt.savefig(curve_path, dpi=300)
    plt.close()
    print(f"[Routing] Saved coverage vs error curve to: {curve_path}")

    # -------------------------------------------------------------
    # 2. Confidence Calibration Reliability Diagram
    # -------------------------------------------------------------
    plt.figure(figsize=(7, 6))
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect Calibration (Ideal)")
    plt.plot(
        bin_confs,
        bin_accs,
        marker="o",
        linewidth=2,
        color="#2a9d8f",
        label=f"Model Reliability (ECE = {ece:.4f})",
    )
    plt.fill_between(bin_confs, bin_accs, bin_confs, color="#2a9d8f", alpha=0.15, label="Calibration Gap")

    plt.xlabel("Mean Predicted Confidence", fontsize=11)
    plt.ylabel("Observed Empirical Accuracy", fontsize=11)
    plt.title("Reliability Diagram (Confidence Calibration)", fontsize=13, fontweight="bold", pad=12)
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.legend(loc="upper left")
    plt.tight_layout()

    calib_path = FIGURES_DIR / "10_confidence_calibration_curve.png"
    plt.savefig(calib_path, dpi=300)
    plt.close()
    print(f"[Routing] Saved calibration curve to: {calib_path}")


def run_routing_experiment(model_type: str = "transformer") -> Dict[str, Any]:
    """
    Full Stage 4 Workflow:
    1. Tune threshold on Validation Set
    2. Evaluate routing performance on Held-Out Test Set
    3. Export metrics and plots
    """
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load splits
    train_df, val_df, test_df = get_data_splits()

    # 2. Load model
    router = ConfidenceAwareRouter(model_type=model_type)
    pipeline = router.pipeline
    class_names = router.classes_
    print(f"[Routing] Active model type: {router.model_type}")

    # 3. Evaluate on Validation Set to pick optimal threshold
    X_val = val_df[TEXT_COL].values
    y_val = val_df[PRIMARY_TARGET].values
    val_probs = pipeline.predict_proba(X_val)

    val_sweep = sweep_confidence_thresholds(y_val, val_probs, class_names)
    optimal_tau = select_optimal_threshold(val_sweep, max_acceptable_error=0.005)
    print(f"[Routing] Tuned Optimal Threshold on Validation Set: tau* = {optimal_tau:.4f}")

    # 4. Evaluate optimal threshold on Held-Out Test Set
    X_test = test_df[TEXT_COL].values
    y_test = test_df[PRIMARY_TARGET].values
    test_probs = pipeline.predict_proba(X_test)

    test_sweep = sweep_confidence_thresholds(y_test, test_probs, class_names)
    test_eval_at_opt = test_sweep[np.isclose(test_sweep["threshold"], optimal_tau, atol=1e-3)].iloc[0]

    # Compute calibration metrics on test set
    bin_confs, bin_accs, test_ece = compute_calibration_curve(y_test, test_probs, class_names, n_bins=10)

    # 5. Generate plots
    plot_routing_and_calibration_curves(test_sweep, optimal_tau, bin_confs, bin_accs, test_ece)

    # 6. Test on representative tickets
    test_samples = [
        "I would like to cancel my order 84930 right away",
        "Could you please explain why my invoice total has an extra tax charge?",
        "Where is my package? The tracking number says delivered but it is not here",
        "hello i am quite confused about everything and i feel bad today",  # ambiguous / low confidence query
    ]
    sample_decisions = [router.predict_ticket(text) for text in test_samples]

    routing_metrics = {
        "validation_tuning": {
            "optimal_threshold": float(optimal_tau),
            "selection_criterion": "Lowest threshold with validation error rate <= 0.5%",
            "validation_samples": len(val_df),
        },
        "held_out_test_results": {
            "threshold_applied": float(optimal_tau),
            "total_test_tickets": int(test_eval_at_opt["total_samples"]),
            "automatically_routed_tickets": int(test_eval_at_opt["routed_count"]),
            "human_review_tickets": int(test_eval_at_opt["escalated_count"]),
            "coverage_percentage": float(test_eval_at_opt["coverage"] * 100),
            "human_escalation_percentage": float(test_eval_at_opt["human_review_rate"] * 100),
            "accuracy_on_routed_tickets": float(test_eval_at_opt["routed_accuracy"] * 100),
            "error_rate_on_routed_tickets": float(test_eval_at_opt["routed_error_rate"] * 100),
            "expected_calibration_error_ece": float(test_ece),
        },
        "sample_demonstrations": sample_decisions,
    }

    metrics_file = METRICS_DIR / "routing_metrics.json"
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(routing_metrics, f, indent=4)
    print(f"[Routing] Saved routing metrics to: {metrics_file}")

    return routing_metrics


if __name__ == "__main__":
    print("=" * 60)
    print("STAGE 4: CONFIDENCE-AWARE ROUTING EXPERIMENT")
    print("=" * 60)
    results = run_routing_experiment()
    
    t = results["held_out_test_results"]
    print("\n" + "=" * 60)
    print("CONFIDENCE-AWARE ROUTING TEST EVALUATION")
    print("=" * 60)
    print(f"Selected Confidence Threshold (tau*):  {t['threshold_applied']*100:.1f}%")
    print(f"Total Test Tickets:                    {t['total_test_tickets']:,}")
    print(f"Automatically Routed Tickets:          {t['automatically_routed_tickets']:,} ({t['coverage_percentage']:.2f}%)")
    print(f"Tickets Escalated to Human Review:     {t['human_review_tickets']:,} ({t['human_escalation_percentage']:.2f}%)")
    print(f"Accuracy on Automatically Routed:      {t['accuracy_on_routed_tickets']:.2f}%")
    print(f"Error Rate on Automatically Routed:    {t['error_rate_on_routed_tickets']:.2f}%")
    print(f"Expected Calibration Error (ECE):      {t['expected_calibration_error_ece']:.4f}")
    print("=" * 60)
