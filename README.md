# AI-Based Classification of Customer Support Tickets Using Confidence-Aware Routing and Explainable AI

An end-to-end NLP system for college research and enterprise demonstration. It categorizes customer support tickets into fine-grained **intents** (27 classes) and parent **categories** (11 classes), routes high-confidence predictions to responsible departments, escalates low-confidence tickets to human agents, and produces local feature explanations via LIME.

---

## 📁 Project Architecture & Directory Structure

```
NLP_project/
├── data/
│   ├── raw/                  # Cached raw HuggingFace dataset
│   │   └── bitext_customer_support_raw.csv
│   └── processed/            # Cleaned splits with zero data leakage
│       ├── train.csv         # 17,244 records (70%)
│       ├── val.csv           # 3,695 records (15%)
│       └── test.csv          # 3,696 records (15%)
├── models/
│   ├── baseline/             # TF-IDF + Logistic Regression artifacts (Stage 2)
│   └── transformer/          # Fine-tuned DistilBERT artifacts (Stage 3)
├── notebooks/
│   └── 01_exploratory_data_analysis.ipynb # Interactive EDA & visualization
├── reports/
│   ├── figures/              # Publication-grade analysis plots
│   │   ├── 01_category_distribution.png
│   │   ├── 02_intent_distribution.png
│   │   ├── 03_text_length_distribution.png
│   │   └── 04_intents_per_category.png
│   └── metrics/              # Verified numerical summaries
│       └── eda_summary.json
├── src/
│   ├── __init__.py
│   ├── config.py             # Global constants, paths, and department mappings
│   ├── data_loader.py        # Loading, cleaning, and leak-free splitting
│   ├── eda.py                # Exploratory Data Analysis & visualizer
│   ├── baseline_model.py     # Stage 2: TF-IDF + Logistic Regression
│   ├── transformer_model.py  # Stage 3: DistilBERT fine-tuning
│   ├── routing.py            # Stage 4: Confidence-aware thresholding
│   └── explainability.py     # Stage 5: LIME explainer
├── app/
│   └── app.py                # Stage 6: Interactive Streamlit application
├── requirements.txt
└── README.md
```

---

## ⚙️ Environment Setup & Installation

### 1. Prerequisites
- Python 3.10+ (tested on Python 3.14)
- Pip package manager

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```
*(If `streamlit` is not yet installed on your system, install it with `pip install streamlit`)*

---

## 🚀 Stage 1 Execution & Verification

### Run Dataset Loading and Stratified Splitting:
```bash
python src/data_loader.py
```

### Run Exploratory Data Analysis & Generate Visualizations:
```bash
python src/eda.py
```

---

## 📊 Stage 1 Findings & Academic Disclaimers

1. **Dataset Origin**: `bitext/Bitext-customer-support-llm-chatbot-training-dataset`
   - Total Raw Records: **26,872**
   - Exact Duplicate Instructions: **2,237**
   - Cleaned Records: **24,635**
   - Train / Validation / Test: **17,244 / 3,695 / 3,696** (Stratified by Intent, **0 overlap**)
2. **Class Targets**:
   - Primary: **27 Intents** (mean ~912 samples per intent, balanced)
   - Secondary: **11 Categories** (deterministic 1-to-many parent hierarchy)
3. **Synthetic Dataset Limitations**:
   - Contains placeholder tokens such as `{{Order Number}}` (2,087 occurrences) and `{{Person Name}}` (720 occurrences).
   - Generated synthetically for conversational training; metrics obtained represent model performance on structured synthetic queries, not real-world customer noisy text.
