"""
Stage 5: Explainable AI (XAI) using LIME (Local Interpretable Model-agnostic Explanations).
Generates word-level feature attributions for customer support ticket predictions.
Documents theoretical foundations, interpretations, and critical limitations.
"""

import json
import sys
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from lime.lime_text import LimeTextExplainer

from src.config import (
    BASELINE_MODEL_DIR,
    TRANSFORMER_MODEL_DIR,
    FIGURES_DIR,
    METRICS_DIR,
    RANDOM_SEED,
    INTENT_TO_CATEGORY,
    CATEGORY_TO_DEPARTMENT,
)


class TicketExplainer:
    """
    Local feature attribution explainer for customer support ticket classifiers.
    Uses LIME to explain black-box predictions by perturbing input tokens and fitting
    a locally weighted linear surrogate model.
    """

    def __init__(
        self,
        model_pipeline=None,
        random_seed: int = RANDOM_SEED,
        model_type: str = "transformer",
    ):
        self.random_seed = random_seed
        if model_pipeline is not None:
            self.pipeline = model_pipeline
        elif model_type == "transformer" and (TRANSFORMER_MODEL_DIR / "config.json").exists():
            from src.transformer_model import DistilBertClassifier

            self.pipeline = DistilBertClassifier(model_dir=TRANSFORMER_MODEL_DIR)
        else:
            model_path = BASELINE_MODEL_DIR / "tfidf_logreg_pipeline.joblib"
            if not model_path.exists():
                raise FileNotFoundError(f"Model not found at {model_path}. Train Stage 2 first.")
            self.pipeline = joblib.load(model_path)

        self.class_names = list(self.pipeline.classes_)
        self.explainer = LimeTextExplainer(
            class_names=self.class_names,
            random_state=self.random_seed,
        )

    def explain_ticket(
        self,
        ticket_text: str,
        num_features: int = 6,
        num_samples: int = 500,
    ) -> Dict[str, Any]:
        """
        Generate local explanation for a given ticket text.
        Returns:
            predicted_intent, confidence, top positive & negative words, and HTML representation.
        """
        cleaned_text = str(ticket_text).strip()
        if not cleaned_text:
            return {"error": "Input text is empty."}

        # Model prediction and probability distribution
        probs = self.pipeline.predict_proba([cleaned_text])[0]
        pred_idx = int(np.argmax(probs))
        predicted_intent = self.class_names[pred_idx]
        confidence = float(probs[pred_idx])

        # Generate LIME explanation for the top predicted class
        exp = self.explainer.explain_instance(
            cleaned_text,
            self.pipeline.predict_proba,
            labels=[pred_idx],
            num_features=num_features,
            num_samples=num_samples,
        )

        # Extract (word, weight) pairs
        word_weights = exp.as_list(label=pred_idx)
        positive_features = [
            {"word": word, "weight": round(float(weight), 4)}
            for word, weight in word_weights
            if weight > 0
        ]
        negative_features = [
            {"word": word, "weight": round(float(weight), 4)}
            for word, weight in word_weights
            if weight < 0
        ]

        # Generate HTML snippet for visualization
        html_repr = exp.as_html(labels=[pred_idx])

        return {
            "ticket_text": ticket_text,
            "predicted_intent": predicted_intent,
            "predicted_category": INTENT_TO_CATEGORY.get(predicted_intent, "UNKNOWN"),
            "target_department": CATEGORY_TO_DEPARTMENT.get(
                INTENT_TO_CATEGORY.get(predicted_intent, "UNKNOWN"), "General Help Desk"
            ),
            "confidence": round(confidence, 4),
            "confidence_percent": f"{confidence*100:.2f}%",
            "features": [{"word": w, "weight": round(float(wt), 4)} for w, wt in word_weights],
            "positive_features": positive_features,
            "negative_features": negative_features,
            "html": html_repr,
            "academic_limitations": (
                "LIME provides local surrogate feature attributions based on random perturbations. "
                "Highlighted words show statistical correlation with the predicted intent within a local "
                "neighborhood; they do NOT prove causal reasoning or internal model cognition."
            ),
        }


def plot_lime_explanation(
    explanation_result: Dict[str, Any],
    save_path: Optional[Path] = None,
) -> Path:
    """Generate a clean horizontal bar chart visualizing positive and negative token weights."""
    if save_path is None:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        save_path = FIGURES_DIR / "11_lime_explanation_sample.png"

    features = explanation_result["features"]
    if not features:
        return save_path

    words = [f["word"] for f in features][::-1]
    weights = [f["weight"] for f in features][::-1]
    colors = ["#2a9d8f" if w > 0 else "#e76f51" for w in weights]

    plt.figure(figsize=(8, 4.5))
    bars = plt.barh(words, weights, color=colors, edgecolor="black", alpha=0.85)
    plt.axvline(0, color="black", linestyle="-", linewidth=0.8)

    intent = explanation_result["predicted_intent"]
    conf = explanation_result["confidence_percent"]
    plt.title(
        f"LIME Feature Attribution: Prediction = '{intent}' ({conf})",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    plt.xlabel("Surrogate Feature Weight (Contribution to Prediction)", fontsize=10)
    plt.ylabel("Token / Phrase", fontsize=10)

    # Value annotations on bars
    for bar in bars:
        width = bar.get_width()
        offset = 0.005 if width >= 0 else -0.015
        plt.annotate(
            f"{width:+.3f}",
            (width + offset, bar.get_y() + bar.get_height() / 2.0),
            va="center",
            fontsize=8,
        )

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[XAI] Saved LIME explanation plot to: {save_path}")
    return save_path


def run_explainability_demo() -> List[Dict[str, Any]]:
    """Run LIME on representative customer support queries and export JSON results."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    explainer = TicketExplainer()

    sample_queries = [
        "I need to cancel my order 49210 immediately please",
        "Could you send me an itemized invoice for my last purchase?",
        "I would like to return the damaged shoes and get a refund to my credit card",
        "My password is forgotten and I cannot login to my account",
    ]

    results = []
    print(f"[XAI] Generating LIME explanations for {len(sample_queries)} sample tickets...")
    for idx, query in enumerate(sample_queries):
        res = explainer.explain_ticket(query, num_features=6, num_samples=300)
        # Exclude massive HTML string from JSON summary file for readability
        json_copy = {k: v for k, v in res.items() if k != "html"}
        results.append(json_copy)
        print(f"  [{idx+1}] '{query}' -> {res['predicted_intent']} ({res['confidence_percent']})")

    # Plot the first explanation as an example figure
    first_exp = explainer.explain_ticket(sample_queries[0], num_features=6, num_samples=400)
    plot_lime_explanation(first_exp)

    out_file = METRICS_DIR / "sample_explanations.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
    print(f"[XAI] Exported sample explanations to: {out_file}")

    return results


if __name__ == "__main__":
    print("=" * 60)
    print("STAGE 5: EXPLAINABLE AI (LIME FEATURE ATTRIBUTION)")
    print("=" * 60)
    demos = run_explainability_demo()
    
    print("\n--- Example Feature Attribution ---")
    ex = demos[0]
    print(f"Ticket Text:       '{ex['ticket_text']}'")
    print(f"Predicted Intent:  {ex['predicted_intent']} (Category: {ex['predicted_category']})")
    print(f"Confidence:        {ex['confidence_percent']}")
    print(f"Department:        {ex['target_department']}")
    print("Word Attributions:")
    for f in ex["features"]:
        sign = "(Supports)" if f["weight"] > 0 else "(Opposes)"
        print(f"  {f['word']:<15} : {f['weight']:+.4f} {sign}")
    print("\nAcademic Limitation Note:")
    print(f"  {ex['academic_limitations']}")
    print("=" * 60)
