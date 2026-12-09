"""
Exploratory Data Analysis (EDA) module for Customer Support Tickets.
Analyzes class balance, text length distributions, synthetic tags, and hierarchy.
Generates charts in reports/figures/ and summary stats in reports/metrics/.
"""

import json
import re
import sys
from pathlib import Path
from typing import Dict, Any

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import (
    FIGURES_DIR,
    METRICS_DIR,
    TEXT_COL,
    PRIMARY_TARGET,
    SECONDARY_TARGET,
)
from src.data_loader import load_raw_dataset, clean_dataset

# Set modern aesthetic styling for plots
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.size"] = 10


def analyze_text_lengths(df: pd.DataFrame) -> pd.DataFrame:
    """Compute character and word length statistics."""
    df_calc = df.copy()
    df_calc["char_len"] = df_calc[TEXT_COL].astype(str).str.len()
    df_calc["word_count"] = df_calc[TEXT_COL].astype(str).apply(lambda x: len(x.split()))
    return df_calc


def detect_synthetic_placeholders(df: pd.DataFrame) -> Dict[str, int]:
    """Find occurrences of placeholder patterns like {{Variable}} in the synthetic dataset."""
    pattern = re.compile(r"\{\{([^}]+)\}\}")
    placeholder_counts = {}
    for text in df[TEXT_COL].dropna():
        matches = pattern.findall(text)
        for match in matches:
            placeholder_counts[match] = placeholder_counts.get(match, 0) + 1
    return dict(sorted(placeholder_counts.items(), key=lambda item: item[1], reverse=True))


def generate_eda_figures(df: pd.DataFrame) -> None:
    """Generate and save publication-quality visual analysis charts."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df_calc = analyze_text_lengths(df)

    # -------------------------------------------------------------
    # 1. Category Distribution Plot
    # -------------------------------------------------------------
    plt.figure(figsize=(10, 5))
    cat_order = df[SECONDARY_TARGET].value_counts().index
    palette = sns.color_palette("mako", len(cat_order))
    ax = sns.countplot(
        data=df,
        y=SECONDARY_TARGET,
        order=cat_order,
        palette=palette,
        hue=SECONDARY_TARGET,
        legend=False,
    )
    plt.title("Distribution of Customer Tickets by Category", fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("Number of Tickets", fontsize=11)
    plt.ylabel("Category", fontsize=11)

    # Add count labels on bars
    for p in ax.patches:
        width = p.get_width()
        if width > 0:
            ax.annotate(
                f"{int(width):,}",
                (width + 25, p.get_y() + p.get_height() / 2.0),
                va="center",
                fontsize=9,
            )

    plt.tight_layout()
    cat_fig_path = FIGURES_DIR / "01_category_distribution.png"
    plt.savefig(cat_fig_path, dpi=300)
    plt.close()
    print(f"[EDA] Saved category distribution plot to: {cat_fig_path}")

    # -------------------------------------------------------------
    # 2. Intent Distribution Plot (27 intents)
    # -------------------------------------------------------------
    plt.figure(figsize=(12, 10))
    intent_order = df[PRIMARY_TARGET].value_counts().index
    palette_intent = sns.color_palette("viridis", len(intent_order))
    ax = sns.countplot(
        data=df,
        y=PRIMARY_TARGET,
        order=intent_order,
        palette=palette_intent,
        hue=PRIMARY_TARGET,
        legend=False,
    )
    plt.title("Distribution of Tickets across 27 Specific Intents", fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("Number of Tickets", fontsize=11)
    plt.ylabel("Intent", fontsize=11)

    for p in ax.patches:
        width = p.get_width()
        if width > 0:
            ax.annotate(
                f"{int(width):,}",
                (width + 10, p.get_y() + p.get_height() / 2.0),
                va="center",
                fontsize=8,
            )

    plt.tight_layout()
    intent_fig_path = FIGURES_DIR / "02_intent_distribution.png"
    plt.savefig(intent_fig_path, dpi=300)
    plt.close()
    print(f"[EDA] Saved intent distribution plot to: {intent_fig_path}")

    # -------------------------------------------------------------
    # 3. Text Length Distribution (Word Count & Character Count)
    # -------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Word Count
    sns.histplot(
        df_calc["word_count"],
        bins=25,
        kde=True,
        color="#2b5c8f",
        ax=axes[0],
    )
    axes[0].axvline(
        df_calc["word_count"].mean(),
        color="red",
        linestyle="--",
        label=f"Mean: {df_calc['word_count'].mean():.1f} words",
    )
    axes[0].axvline(
        df_calc["word_count"].median(),
        color="green",
        linestyle="-.",
        label=f"Median: {df_calc['word_count'].median():.0f} words",
    )
    axes[0].set_title("Instruction Word Count Distribution", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Word Count")
    axes[0].set_ylabel("Frequency")
    axes[0].legend()

    # Char Count
    sns.histplot(
        df_calc["char_len"],
        bins=30,
        kde=True,
        color="#2a9d8f",
        ax=axes[1],
    )
    axes[1].axvline(
        df_calc["char_len"].mean(),
        color="red",
        linestyle="--",
        label=f"Mean: {df_calc['char_len'].mean():.1f} chars",
    )
    axes[1].axvline(
        df_calc["char_len"].median(),
        color="green",
        linestyle="-.",
        label=f"Median: {df_calc['char_len'].median():.0f} chars",
    )
    axes[1].set_title("Instruction Character Length Distribution", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Character Count")
    axes[1].set_ylabel("Frequency")
    axes[1].legend()

    plt.tight_layout()
    len_fig_path = FIGURES_DIR / "03_text_length_distribution.png"
    plt.savefig(len_fig_path, dpi=300)
    plt.close()
    print(f"[EDA] Saved text length distribution plot to: {len_fig_path}")

    # -------------------------------------------------------------
    # 4. Intent Count Breakdown Per Category
    # -------------------------------------------------------------
    plt.figure(figsize=(10, 5))
    intent_per_cat = df.groupby(SECONDARY_TARGET)[PRIMARY_TARGET].nunique().sort_values(ascending=False)
    ax = sns.barplot(
        x=intent_per_cat.index,
        y=intent_per_cat.values,
        palette="crest",
        hue=intent_per_cat.index,
        legend=False,
    )
    plt.title("Number of Distinct Intents per Category", fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("Category", fontsize=11)
    plt.ylabel("Number of Sub-Intents", fontsize=11)
    plt.xticks(rotation=45, ha="right")

    for p in ax.patches:
        height = p.get_height()
        ax.annotate(
            f"{int(height)}",
            (p.get_x() + p.get_width() / 2.0, height + 0.1),
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    intent_cat_path = FIGURES_DIR / "04_intents_per_category.png"
    plt.savefig(intent_cat_path, dpi=300)
    plt.close()
    print(f"[EDA] Saved intents per category breakdown to: {intent_cat_path}")


def run_comprehensive_eda() -> Dict[str, Any]:
    """Execute full EDA, generate summary dict and export metrics."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load raw and cleaned data
    raw_df = load_raw_dataset()
    cleaned_df = clean_dataset(raw_df, drop_duplicates=True)
    df_calc = analyze_text_lengths(cleaned_df)
    placeholders = detect_synthetic_placeholders(cleaned_df)

    # Calculate statistics
    stats = {
        "dataset_name": "bitext/Bitext-customer-support-llm-chatbot-training-dataset",
        "raw_record_count": int(len(raw_df)),
        "cleaned_record_count": int(len(cleaned_df)),
        "exact_duplicates_removed": int(len(raw_df) - len(cleaned_df)),
        "num_categories": int(cleaned_df[SECONDARY_TARGET].nunique()),
        "num_intents": int(cleaned_df[PRIMARY_TARGET].nunique()),
        "word_count_stats": {
            "mean": float(df_calc["word_count"].mean()),
            "std": float(df_calc["word_count"].std()),
            "median": float(df_calc["word_count"].median()),
            "min": int(df_calc["word_count"].min()),
            "max": int(df_calc["word_count"].max()),
            "p25": float(df_calc["word_count"].quantile(0.25)),
            "p75": float(df_calc["word_count"].quantile(0.75)),
            "p95": float(df_calc["word_count"].quantile(0.95)),
        },
        "char_len_stats": {
            "mean": float(df_calc["char_len"].mean()),
            "std": float(df_calc["char_len"].std()),
            "median": float(df_calc["char_len"].median()),
            "min": int(df_calc["char_len"].min()),
            "max": int(df_calc["char_len"].max()),
        },
        "category_counts": cleaned_df[SECONDARY_TARGET].value_counts().to_dict(),
        "intent_counts": cleaned_df[PRIMARY_TARGET].value_counts().to_dict(),
        "top_placeholders": dict(list(placeholders.items())[:10]),
    }

    # Save summary JSON
    summary_path = METRICS_DIR / "eda_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=4)
    print(f"[EDA] Exported EDA metrics summary to: {summary_path}")

    # Generate charts
    generate_eda_figures(cleaned_df)
    return stats


if __name__ == "__main__":
    print("=" * 60)
    print("STAGE 1: RUNNING EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 60)
    summary = run_comprehensive_eda()
    print("\n--- Key EDA Insights ---")
    print(f"Raw records: {summary['raw_record_count']:,}")
    print(f"Cleaned records: {summary['cleaned_record_count']:,} (Duplicates dropped: {summary['exact_duplicates_removed']:,})")
    print(f"Categories: {summary['num_categories']} | Intents: {summary['num_intents']}")
    print(f"Word Count: Mean={summary['word_count_stats']['mean']:.2f}, Median={summary['word_count_stats']['median']:.1f}, Max={summary['word_count_stats']['max']}")
    print(f"Character Length: Mean={summary['char_len_stats']['mean']:.2f}, Median={summary['char_len_stats']['median']:.1f}, Max={summary['char_len_stats']['max']}")
    print("Top synthetic placeholders found in instructions:")
    for k, v in summary['top_placeholders'].items():
        print(f"  {{{{{k}}}}}: {v} occurrences")
