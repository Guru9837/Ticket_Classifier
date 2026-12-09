"""
Streamlit Web Application for Customer Support Ticket Classification and Confidence-Aware Routing.
Title: AI-Based Classification of Customer Support Tickets Using Confidence-Aware Routing and Explainable AI
"""

import io
import json
import time
import sys
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    FIGURES_DIR,
    METRICS_DIR,
    INTENT_TO_CATEGORY,
    CATEGORY_TO_DEPARTMENT,
    FALLBACK_DEPARTMENT,
    DEFAULT_CONFIDENCE_THRESHOLD,
)
from src.routing import ConfidenceAwareRouter
from src.explainability import TicketExplainer, plot_lime_explanation

# Streamlit Page Configuration
st.set_page_config(
    page_title="AI Support Ticket Routing & XAI",
    page_icon="🎫",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for rich aesthetics
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1e3a8a;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #4b5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #f8fafc;
        border-radius: 10px;
        padding: 1.2rem;
        border-left: 5px solid #2563eb;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        margin-bottom: 1rem;
    }
    .decision-badge-auto {
        background-color: #dcfce7;
        color: #166534;
        font-weight: 700;
        padding: 0.4rem 0.8rem;
        border-radius: 6px;
        display: inline-block;
        font-size: 0.95rem;
    }
    .decision-badge-escalate {
        background-color: #fef3c7;
        color: #92400e;
        font-weight: 700;
        padding: 0.4rem 0.8rem;
        border-radius: 6px;
        display: inline-block;
        font-size: 0.95rem;
    }
    .disclaimer-box {
        background-color: #eff6ff;
        border: 1px solid #bfdbfe;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        font-size: 0.9rem;
        color: #1e40af;
        margin-top: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_router_and_explainer(model_type: str = "transformer"):
    """Cache models in memory for fast interactive inference."""
    router = ConfidenceAwareRouter(model_type=model_type)
    explainer = TicketExplainer(model_pipeline=router.pipeline, model_type=router.model_type)
    return router, explainer


@st.cache_data
def load_saved_metrics():
    """Load pre-computed metrics and EDA results."""
    metrics = {}
    eda_file = METRICS_DIR / "eda_summary.json"
    baseline_file = METRICS_DIR / "baseline_metrics.json"
    transformer_file = METRICS_DIR / "transformer_metrics.json"
    comp_file = METRICS_DIR / "model_comparison.json"
    routing_file = METRICS_DIR / "routing_metrics.json"

    if eda_file.exists():
        with open(eda_file, "r", encoding="utf-8") as f:
            metrics["eda"] = json.load(f)
    if baseline_file.exists():
        with open(baseline_file, "r", encoding="utf-8") as f:
            metrics["baseline"] = json.load(f)
    if transformer_file.exists():
        with open(transformer_file, "r", encoding="utf-8") as f:
            metrics["transformer"] = json.load(f)
    if comp_file.exists():
        with open(comp_file, "r", encoding="utf-8") as f:
            metrics["comparison"] = json.load(f)
    if routing_file.exists():
        with open(routing_file, "r", encoding="utf-8") as f:
            metrics["routing"] = json.load(f)

    return metrics


saved_metrics = load_saved_metrics()

# Sidebar Navigation & Model Selection (100% offline & local)
st.sidebar.markdown("## 🎫 Support AI System")
st.sidebar.markdown("**Confidence-Aware Routing & XAI**")

model_choice = st.sidebar.selectbox(
    "Active Classification Model",
    [
        "Model B: Fine-Tuned DistilBERT",
        "Model A: TF-IDF + LogReg (Baseline)",
    ],
    index=0,
    help="Select the underlying NLP model for live triage, batch CSV classification, and LIME explanations.",
)
selected_model_type = "transformer" if "DistilBERT" in model_choice else "baseline"

# Load assets for selected model
try:
    router, explainer = load_router_and_explainer(selected_model_type)
except Exception as e:
    st.error(f"Error loading model artifacts: {e}. Please ensure models are available.")
    st.stop()

if router.model_type == "transformer":
    st.sidebar.success("Active Engine: **Fine-Tuned DistilBERT**")
else:
    st.sidebar.info("Active Engine: **TF-IDF + Logistic Regression**")

page = st.sidebar.radio(
    "Navigation",
    [
        "🎫 Ticket Triage & Routing",
        "📊 Model Performance Dashboard",
        "📂 Batch CSV Classification",
        "ℹ️ Project Overview & Methodology",
    ],
)

st.sidebar.markdown("---")
st.sidebar.markdown("### ⚙️ Routing Controls")
confidence_threshold = st.sidebar.slider(
    "Confidence Gate Threshold ($\\tau$)",
    min_value=0.40,
    max_value=0.95,
    value=float(DEFAULT_CONFIDENCE_THRESHOLD),
    step=0.05,
    help="Tickets with confidence below this threshold are sent to human review.",
)
router.confidence_threshold = confidence_threshold

st.sidebar.info(
    f"Current Threshold: **{confidence_threshold*100:.0f}%**\n\n"
    f"Routing Policy: Tickets with confidence &ge; {confidence_threshold*100:.0f}% are automatically assigned. "
    f"All others escalate to Tier-1 Human Triage."
)


# ==============================================================================
# PAGE 1: TICKET TRIAGE & ROUTING
# ==============================================================================
if page == "🎫 Ticket Triage & Routing":
    st.markdown("<div class='main-header'>Customer Support Ticket Triage</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='sub-header'>Automatic Intent Detection, Confidence Gating, and Explainable Routing</div>",
        unsafe_allow_html=True,
    )

    col_input, col_presets = st.columns([2, 1])

    with col_presets:
        st.markdown("**Quick Preset Queries (Click to Test):**")
        presets = [
            "I need to cancel order 93821 right away please",
            "Can you send an itemized invoice for my company account?",
            "Where is my package? The tracking link says delayed",
            "I forgot my password and cannot sign into my account",
            "hello i have a weird feeling and i do not know what to say",
        ]
        preset_choice = st.selectbox("Select a demo message:", ["(Custom input)"] + presets)

    with col_input:
        default_val = preset_choice if preset_choice != "(Custom input)" else "I would like to cancel my order 93821"
        user_text = st.text_area(
            "Enter Customer Support Message / Ticket:",
            value=default_val,
            height=110,
            placeholder="Type ticket content here...",
        )
        triage_button = st.button("🚀 Analyze & Route Ticket", type="primary", use_container_width=True)

    if triage_button or user_text:
        with st.spinner("Analyzing message semantics and evaluating confidence..."):
            decision = router.predict_ticket(user_text)

        st.markdown("---")
        st.markdown("### 📋 Triage & Routing Assessment")

        # Top Metric Cards
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Predicted Intent", decision["predicted_intent"])
        with m2:
            st.metric("Parent Category", decision["predicted_category"])
        with m3:
            st.metric("Model Confidence", decision["confidence_percent"])
        with m4:
            if decision["status"] == "AUTOMATICALLY_ROUTED":
                st.markdown(
                    "<div style='margin-top:15px;'><span class='decision-badge-auto'>🟢 AUTO ASSIGNED</span></div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    "<div style='margin-top:15px;'><span class='decision-badge-escalate'>🟠 HUMAN REVIEW</span></div>",
                    unsafe_allow_html=True,
                )

        # Routing Destination & Confidence Bar
        res_col1, res_col2 = st.columns([1, 1])

        with res_col1:
            st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
            st.markdown(f"#### 🏢 Assigned Destination: **{decision['recommended_department']}**")
            st.write(f"**Decision Reason:** {decision['reason']}")

            conf_val = decision["confidence"]
            st.progress(conf_val)
            if conf_val >= confidence_threshold:
                st.success(f"Confidence ({conf_val*100:.1f}%) exceeds safety threshold ({confidence_threshold*100:.1f}%).")
            else:
                st.warning(f"Confidence ({conf_val*100:.1f}%) is below safety threshold ({confidence_threshold*100:.1f}%). Escalated to human triage queue.")
            st.markdown("</div>", unsafe_allow_html=True)

        with res_col2:
            st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
            st.markdown("#### 🔍 Candidate Probability Distribution (Top 3)")
            top_candidates = decision.get("top3_candidates", [])
            for cand in top_candidates:
                st.write(f"• **`{cand['intent']}`**: {cand['confidence']}%")
            st.markdown("</div>", unsafe_allow_html=True)

        # Explainability Section (LIME)
        st.markdown("---")
        st.markdown("### 🔬 Explainable AI (LIME Token-Level Attribution)")
        lime_samples = 150 if router.model_type == "transformer" else 300
        with st.spinner("Generating local feature attribution..."):
            explanation = explainer.explain_ticket(user_text, num_features=6, num_samples=lime_samples)

        xai_col1, xai_col2 = st.columns([1, 1])

        with xai_col1:
            st.markdown("#### Influential Words (Bar Chart)")
            features = explanation.get("features", [])
            if features:
                words = [f["word"] for f in features][::-1]
                weights = [f["weight"] for f in features][::-1]
                colors = ["#10b981" if w > 0 else "#ef4444" for w in weights]

                fig, ax = plt.subplots(figsize=(6, 3.5))
                ax.barh(words, weights, color=colors)
                ax.axvline(0, color="black", linestyle="-", linewidth=0.8)
                ax.set_xlabel("Feature Contribution Weight")
                ax.set_title(f"Tokens Influencing '{decision['predicted_intent']}'")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

        with xai_col2:
            st.markdown("#### Token Attribution Details")
            st.write("Words highlighted in **green** support the predicted intent; **red** oppose it:")
            for f in features:
                direction = "🟢 Supporting" if f["weight"] > 0 else "🔴 Opposing"
                st.write(f"• **`{f['word']}`**: `{f['weight']:+.4f}` ({direction})")

            st.caption(
                "⚠️ **Scientific Limitation**: Feature attributions reflect surrogate linear correlations "
                "within perturbed local token neighborhoods. They do not prove human-like cognitive reasoning."
            )

        st.markdown(
            """
            <div class='disclaimer-box'>
            <b>Academic Disclaimer:</b> This is an interactive academic demonstration. Tickets are not actually
            transmitted to any third-party corporate helpdesk system.
            </div>
            """,
            unsafe_allow_html=True,
        )


# ==============================================================================
# PAGE 2: PERFORMANCE DASHBOARD
# ==============================================================================
elif page == "📊 Model Performance Dashboard":
    st.markdown("<div class='main-header'>Model Evaluation & Benchmarks</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='sub-header'>Comparative Metrics, Confusion Matrices, and Confidence Calibration</div>",
        unsafe_allow_html=True,
    )

    t1, t2, t3 = st.tabs(["📈 Comparative Overview", "🎯 Confidence-Aware Routing", "🧩 Confusion Matrices"])

    with t1:
        st.markdown("### Model A (TF-IDF + LogReg) vs. Model B (Fine-Tuned DistilBERT)")

        comp = saved_metrics.get("comparison", {})
        b_metrics = comp.get("baseline") or saved_metrics.get("baseline", {}).get("test_metrics", {})
        t_metrics = comp.get("transformer") or saved_metrics.get("transformer", {})

        if t_metrics and b_metrics:
            acc_t, acc_b = t_metrics["accuracy"] * 100, b_metrics["accuracy"] * 100
            f1_t, f1_b = t_metrics["macro_f1"] * 100, b_metrics["macro_f1"] * 100
            cat_t, cat_b = t_metrics["category_level_accuracy"] * 100, b_metrics["category_level_accuracy"] * 100
            conf_t, conf_b = t_metrics["avg_confidence"] * 100, b_metrics["avg_confidence"] * 100

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("DistilBERT Test Accuracy", f"{acc_t:.2f}%", f"{acc_t - acc_b:+.2f}% vs Baseline")
            c2.metric("DistilBERT Macro F1", f"{f1_t:.2f}%", f"{f1_t - f1_b:+.2f}% vs Baseline")
            c3.metric("DistilBERT Category Accuracy", f"{cat_t:.2f}%", f"{cat_t - cat_b:+.2f}% vs Baseline")
            c4.metric("DistilBERT Avg Confidence", f"{conf_t:.2f}%", f"{conf_t - conf_b:+.2f}% vs Baseline")

            st.markdown("#### Side-by-Side Benchmark Table (Held-Out Test Split)")
            table_rows = [
                {
                    "Metric": "Test Accuracy",
                    "Model A (TF-IDF + LogReg)": f"{acc_b:.2f}%",
                    "Model B (Fine-Tuned DistilBERT)": f"{acc_t:.2f}%",
                },
                {
                    "Metric": "Macro F1-Score",
                    "Model A (TF-IDF + LogReg)": f"{f1_b:.2f}%",
                    "Model B (Fine-Tuned DistilBERT)": f"{f1_t:.2f}%",
                },
                {
                    "Metric": "Macro Precision",
                    "Model A (TF-IDF + LogReg)": f"{b_metrics['macro_precision']*100:.2f}%",
                    "Model B (Fine-Tuned DistilBERT)": f"{t_metrics['macro_precision']*100:.2f}%",
                },
                {
                    "Metric": "Macro Recall",
                    "Model A (TF-IDF + LogReg)": f"{b_metrics['macro_recall']*100:.2f}%",
                    "Model B (Fine-Tuned DistilBERT)": f"{t_metrics['macro_recall']*100:.2f}%",
                },
                {
                    "Metric": "Category-Level Accuracy",
                    "Model A (TF-IDF + LogReg)": f"{cat_b:.2f}%",
                    "Model B (Fine-Tuned DistilBERT)": f"{cat_t:.2f}%",
                },
                {
                    "Metric": "Multiclass Brier Score (Lower is Better)",
                    "Model A (TF-IDF + LogReg)": f"{b_metrics['multiclass_brier_score']:.4f}",
                    "Model B (Fine-Tuned DistilBERT)": f"{t_metrics['multiclass_brier_score']:.4f}",
                },
                {
                    "Metric": "Average Confidence",
                    "Model A (TF-IDF + LogReg)": f"{conf_b:.2f}%",
                    "Model B (Fine-Tuned DistilBERT)": f"{conf_t:.2f}%",
                },
                {
                    "Metric": "Inference Latency (ms / ticket)",
                    "Model A (TF-IDF + LogReg)": f"{b_metrics['avg_latency_ms']:.3f} ms",
                    "Model B (Fine-Tuned DistilBERT)": f"{t_metrics['avg_latency_ms']:.2f} ms",
                },
            ]
            st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)
        else:
            st.warning("Model comparison metrics not found. Run evaluation scripts to populate `reports/metrics/`.")

        comp_plot = FIGURES_DIR / "08_model_comparison.png"
        if comp_plot.exists():
            st.image(str(comp_plot), caption="Performance Comparison: Baseline vs. Fine-Tuned DistilBERT")

        if t_metrics and t_metrics.get("per_class"):
            with st.expander("📋 View Per-Intent Metrics (Fine-Tuned DistilBERT — 27 Classes)"):
                per_cls_df = pd.DataFrame.from_dict(t_metrics["per_class"], orient="index").reset_index()
                per_cls_df.columns = ["Intent", "Precision", "Recall", "F1-Score", "Support"]
                for col in ["Precision", "Recall", "F1-Score"]:
                    per_cls_df[col] = (per_cls_df[col] * 100).round(2).astype(str) + "%"
                st.dataframe(per_cls_df, use_container_width=True, hide_index=True)

        st.markdown(
            """
            #### Key Scientific Findings:
            - **Model B (Fine-Tuned DistilBERT)** is integrated as the primary classification engine, delivering superior contextual intent accuracy, stronger probability calibration (lower Brier score), and higher confidence on complex phrasing.
            - **Model A (TF-IDF + Logistic Regression)** serves as an ultra-fast linear baseline, demonstrating the regularized phrasing and slot placeholders characteristic of the Bitext dataset.
            - Both models can be switched live in the sidebar to compare predictions, confidence scores, and LIME attributions interactively.
            """
        )

    with t2:
        st.markdown("### Confidence Gating & Calibration (Fine-Tuned DistilBERT)")
        routing_data = saved_metrics.get("routing", {})
        routing_test = routing_data.get("held_out_test_results", {})
        ece_val = routing_test.get("expected_calibration_error_ece", 0.0)

        r_col1, r_col2 = st.columns(2)

        with r_col1:
            cov_plot = FIGURES_DIR / "09_routing_coverage_vs_error.png"
            if cov_plot.exists():
                st.image(str(cov_plot), caption="Coverage vs. Error Rate Trade-off Across Confidence Thresholds")

        with r_col2:
            calib_plot = FIGURES_DIR / "10_confidence_calibration_curve.png"
            if calib_plot.exists():
                st.image(str(calib_plot), caption=f"Reliability Diagram (Expected Calibration Error ECE = {ece_val:.4f})")

        if routing_test:
            tau_pct = routing_test["threshold_applied"] * 100
            cov_pct = routing_test["coverage_percentage"]
            err_pct = routing_test["error_rate_on_routed_tickets"]
            esc_pct = routing_test["human_escalation_percentage"]
            routed_acc = routing_test["accuracy_on_routed_tickets"]
            st.markdown(
                f"""
                #### Operational Metrics Summary (Held-Out Test Set — {routing_test['total_test_tickets']:,} Tickets):
                - **Selected Optimal Threshold ($\\tau^*$)**: **{tau_pct:.1f}%** (tuned strictly on validation split).
                - **Selective Routing Coverage**: **{cov_pct:.2f}%** ({routing_test['automatically_routed_tickets']:,} tickets automatically assigned).
                - **Accuracy on Routed Tickets**: **{routed_acc:.2f}%** (Error rate: **{err_pct:.2f}%**).
                - **Escalated Tickets**: **{esc_pct:.2f}%** ({routing_test['human_review_tickets']:,} tickets safely sent to human triage).
                - **Expected Calibration Error (ECE)**: **{ece_val:.4f}**.
                """
            )

    with t3:
        st.markdown("### Confusion Matrices (Held-Out Test Split)")
        cm_col1, cm_col2 = st.columns(2)

        with cm_col1:
            cm_baseline = FIGURES_DIR / "05_baseline_confusion_matrix.png"
            if cm_baseline.exists():
                st.image(str(cm_baseline), caption="Model A (TF-IDF + LogReg) Normalized Confusion Matrix")

        with cm_col2:
            cm_trans = FIGURES_DIR / "07_transformer_confusion_matrix.png"
            if cm_trans.exists():
                st.image(str(cm_trans), caption="Model B (DistilBERT) Normalized Confusion Matrix")


# ==============================================================================
# PAGE 3: BATCH CSV CLASSIFICATION
# ==============================================================================
elif page == "📂 Batch CSV Classification":
    st.markdown("<div class='main-header'>Batch Ticket Processing</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='sub-header'>Upload a CSV file of customer queries for bulk confidence-aware routing</div>",
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader("Upload CSV (must contain an 'instruction' or 'text' column):", type=["csv"])

    demo_batch_button = st.button("🧪 Or Run Demo on 20 Random Test Tickets")

    df_to_process = None
    if uploaded_file is not None:
        try:
            df_to_process = pd.read_csv(uploaded_file)
            st.success(f"Uploaded CSV with {len(df_to_process)} records.")
        except Exception as e:
            st.error(f"Error reading CSV: {e}")
    elif demo_batch_button:
        test_csv = PROJECT_ROOT / "data" / "processed" / "test.csv"
        if test_csv.exists():
            df_test = pd.read_csv(test_csv)
            df_to_process = df_test.sample(n=20, random_state=42).copy()
            st.info("Loaded 20 representative test tickets.")
        else:
            st.warning("Processed test data not found. Please run Stage 1 first.")

    if df_to_process is not None:
        # Detect text column
        text_candidate_cols = ["instruction", "text", "query", "ticket", "message"]
        found_col = None
        for col in text_candidate_cols:
            if col in df_to_process.columns:
                found_col = col
                break

        if not found_col:
            st.error(f"No suitable text column found. Expected one of: {text_candidate_cols}")
        else:
            with st.spinner("Classifying tickets and evaluating confidence gates..."):
                t_start = time.time()
                results = []
                for text in df_to_process[found_col]:
                    res = router.predict_ticket(str(text))
                    results.append(
                        {
                            "ticket_text": res["ticket_text"],
                            "predicted_intent": res["predicted_intent"],
                            "predicted_category": res["predicted_category"],
                            "confidence": res["confidence"],
                            "status": res["status"],
                            "recommended_department": res["recommended_department"],
                        }
                    )
                elapsed = time.time() - t_start

            out_df = pd.DataFrame(results)

            st.markdown("### 📊 Batch Routing Summary")
            b1, b2, b3, b4 = st.columns(4)
            total_n = len(out_df)
            auto_n = int((out_df["status"] == "AUTOMATICALLY_ROUTED").sum())
            esc_n = total_n - auto_n

            b1.metric("Total Tickets", f"{total_n:,}")
            b2.metric("Auto-Routed Coverage", f"{auto_n/total_n*100:.1f}%", f"{auto_n} tickets")
            b3.metric("Escalated to Human", f"{esc_n/total_n*100:.1f}%", f"{esc_n} tickets")
            b4.metric("Avg Throughput", f"{total_n/elapsed:.0f} tickets/sec")

            st.dataframe(out_df, use_container_width=True)

            # CSV Download
            csv_buffer = io.StringIO()
            out_df.to_csv(csv_buffer, index=False)
            st.download_button(
                label="📥 Download Classified Tickets (CSV)",
                data=csv_buffer.getvalue(),
                file_name="classified_tickets_output.csv",
                mime="text/csv",
            )


# ==============================================================================
# PAGE 4: PROJECT OVERVIEW & METHODOLOGY
# ==============================================================================
elif page == "ℹ️ Project Overview & Methodology":
    st.markdown("<div class='main-header'>Project Documentation & Architecture</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='sub-header'>AI-Based Classification of Customer Support Tickets Using Confidence-Aware Routing and Explainable AI</div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        ### 1. Research Contribution & Objectives
        This project tackles automated customer support ticket triage through a **selective classification framework**:
        - **Granular Intent Understanding**: Classifies tickets across **27 fine-grained intents** and **11 parent categories**.
        - **Risk-Sensitive Routing**: Rather than blindly auto-routing 100% of queries, confidence thresholding routes high-certainty tickets to specialized departments and diverts ambiguous queries to human agents.
        - **Explainable AI (LIME)**: Unpacks black-box predictions by computing local word-level attribution scores.

        ---

        ### 2. Dataset Profile & Disclaimers
        - **Source**: `bitext/Bitext-customer-support-llm-chatbot-training-dataset` (Hugging Face).
        - **Scale**: 26,872 raw records; 2,237 duplicate instructions removed to prevent train-test split leakage.
        - **Cleaned Set**: 24,635 records split reproducibly into **70% Train (17,244)**, **15% Validation (3,695)**, and **15% Test (3,696)**.
        - **Academic Limitation**: The dataset is synthetically generated with slot variables (`{{Order Number}}`, `{{Account Type}}`). Performance figures reflect synthetic benchmarks; real-world enterprise tickets feature higher vocabulary noise and multi-intent queries.

        ---

        ### 3. Department Routing Hierarchy
        | Category | Primary Responsibility | Assigned Enterprise Department |
        | :--- | :--- | :--- |
        | `ORDER` | Order status, cancellation, modifications | **Order Fulfillment Desk** |
        | `SHIPPING` | Delivery addresses, couriers, logistics | **Logistics & Dispatch** |
        | `DELIVERY` | Delivery windows, delays, tracking | **Logistics & Dispatch** |
        | `CANCEL` | Cancellation fees, contracts | **Customer Retention & Cancellation Support** |
        | `INVOICE` | Receipts, tax breakdowns, billing | **Billing & Invoicing Team** |
        | `PAYMENT` | Transactions, payment methods, charge failures | **Payment & Financial Operations** |
        | `REFUND` | Refund policies, claims, returns | **Returns & Refunds Team** |
        | `ACCOUNT` | Passwords, account security, profile edits | **Account Security & Identity Management** |
        | `SUBSCRIPTION` | Newsletters, recurring plans | **Customer Success & Subscriptions** |
        | `FEEDBACK` | Complaints, ratings, customer reviews | **Customer Experience & Quality Assurance** |
        | `CONTACT` | Human agent handoff, live support | **General Triage & Help Desk** |
        | *Low Confidence* | Queries below threshold $\tau$ | **Tier-1 Human Review / Escalation Queue** |
        """
    )
