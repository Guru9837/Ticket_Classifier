"""
Configuration settings, global constants, and paths for the NLP Customer Support Ticket project.
"""

from pathlib import Path

# Base Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
BASELINE_MODEL_DIR = MODELS_DIR / "baseline"
TRANSFORMER_MODEL_DIR = MODELS_DIR / "transformer"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"

# Ensure all primary directories exist
for directory in [
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    BASELINE_MODEL_DIR,
    TRANSFORMER_MODEL_DIR,
    FIGURES_DIR,
    METRICS_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)

# Dataset configuration
DATASET_NAME = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
RANDOM_SEED = 42

# Train / Validation / Test split ratios (e.g., 70% Train, 15% Validation, 15% Test)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Columns
TEXT_COL = "instruction"
PRIMARY_TARGET = "intent"
SECONDARY_TARGET = "category"

# Mapping from intent to parent Category (verified deterministically from dataset)
INTENT_TO_CATEGORY = {
    "cancel_order": "ORDER",
    "change_order": "ORDER",
    "change_shipping_address": "SHIPPING",
    "check_cancellation_fee": "CANCEL",
    "check_invoice": "INVOICE",
    "check_payment_methods": "PAYMENT",
    "check_refund_policy": "REFUND",
    "complaint": "FEEDBACK",
    "contact_customer_service": "CONTACT",
    "contact_human_agent": "CONTACT",
    "create_account": "ACCOUNT",
    "delete_account": "ACCOUNT",
    "delivery_options": "DELIVERY",
    "delivery_period": "DELIVERY",
    "edit_account": "ACCOUNT",
    "get_invoice": "INVOICE",
    "get_refund": "REFUND",
    "newsletter_subscription": "SUBSCRIPTION",
    "payment_issue": "PAYMENT",
    "place_order": "ORDER",
    "recover_password": "ACCOUNT",
    "registration_problems": "ACCOUNT",
    "review": "FEEDBACK",
    "set_up_shipping_address": "SHIPPING",
    "switch_account": "ACCOUNT",
    "track_order": "ORDER",
    "track_refund": "REFUND",
}

# Mapping from Category to Responsible Support Department (Documented Enterprise Routing)
CATEGORY_TO_DEPARTMENT = {
    "ORDER": "Order Fulfillment Desk",
    "SHIPPING": "Logistics & Dispatch",
    "DELIVERY": "Logistics & Dispatch",
    "CANCEL": "Customer Retention & Cancellation Support",
    "INVOICE": "Billing & Invoicing Team",
    "PAYMENT": "Payment & Financial Operations",
    "REFUND": "Returns & Refunds Team",
    "ACCOUNT": "Account Security & Identity Management",
    "SUBSCRIPTION": "Customer Success & Subscriptions",
    "FEEDBACK": "Customer Experience & Quality Assurance",
    "CONTACT": "General Triage & Help Desk",
}

# Default confidence routing threshold (tuned on validation set in Stage 4)
DEFAULT_CONFIDENCE_THRESHOLD = 0.75
FALLBACK_DEPARTMENT = "Tier-1 Human Review / Escalation Queue"
