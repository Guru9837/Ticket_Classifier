"""
Data loading, cleaning, and leak-free stratified splitting module.
Dataset: bitext/Bitext-customer-support-llm-chatbot-training-dataset
"""

import os
import sys
from pathlib import Path
from typing import Tuple, Dict, Any

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

from src.config import (
    DATASET_NAME,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    TRAIN_RATIO,
    VAL_RATIO,
    TEST_RATIO,
    TEXT_COL,
    PRIMARY_TARGET,
    SECONDARY_TARGET,
)


def load_raw_dataset(cache_local: bool = True) -> pd.DataFrame:
    """
    Load the Bitext customer support dataset from Hugging Face.
    Caches to disk as CSV for offline reproducibility and fast reloading.
    """
    raw_cache_file = RAW_DATA_DIR / "bitext_customer_support_raw.csv"

    if raw_cache_file.exists():
        print(f"[DataLoader] Loading cached raw dataset from: {raw_cache_file}")
        df = pd.read_csv(raw_cache_file)
        return df

    print(f"[DataLoader] Downloading dataset '{DATASET_NAME}' from Hugging Face Hub...")
    dataset = load_dataset(DATASET_NAME)
    df = dataset["train"].to_pandas()

    if cache_local:
        raw_cache_file.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(raw_cache_file, index=False)
        print(f"[DataLoader] Cached raw dataset to: {raw_cache_file} ({len(df)} records)")

    return df


def inspect_raw_data(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Inspect the raw dataset for shapes, missing values, duplicates, and unique labels.
    """
    summary = {
        "total_records": len(df),
        "columns": list(df.columns),
        "missing_values": df.isnull().sum().to_dict(),
        "exact_instruction_duplicates": int(df.duplicated(subset=[TEXT_COL]).sum()),
        "full_row_duplicates": int(df.duplicated().sum()),
        "num_unique_intents": int(df[PRIMARY_TARGET].nunique()),
        "num_unique_categories": int(df[SECONDARY_TARGET].nunique()),
        "unique_categories": sorted(df[SECONDARY_TARGET].unique().tolist()),
    }
    return summary


def clean_dataset(df: pd.DataFrame, drop_duplicates: bool = True) -> pd.DataFrame:
    """
    Clean the dataset:
    1. Drop null or empty instruction texts.
    2. Strip leading/trailing whitespaces.
    3. Remove exact duplicate instructions to prevent split-leakage between train, val, and test.
    """
    initial_len = len(df)
    cleaned_df = df.copy()

    # Drop nulls in core fields
    cleaned_df = cleaned_df.dropna(subset=[TEXT_COL, PRIMARY_TARGET, SECONDARY_TARGET])

    # Clean text whitespace
    cleaned_df[TEXT_COL] = cleaned_df[TEXT_COL].astype(str).str.strip()

    # Remove empty strings
    cleaned_df = cleaned_df[cleaned_df[TEXT_COL] != ""]

    if drop_duplicates:
        dup_count = cleaned_df.duplicated(subset=[TEXT_COL]).sum()
        cleaned_df = cleaned_df.drop_duplicates(subset=[TEXT_COL]).reset_index(drop=True)
        print(f"[DataLoader] Removed {dup_count} duplicate instructions to eliminate data leakage.")

    print(f"[DataLoader] Cleaning completed: {initial_len} -> {len(cleaned_df)} records.")
    return cleaned_df


def create_stratified_splits(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    random_seed: int = RANDOM_SEED,
    save_to_disk: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Create reproducible stratified splits based on the primary target ('intent').
    Splits: Train (70%), Validation (15%), Test (15%).
    Ensures zero leakage across sets.
    """
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-5, "Split ratios must sum to 1.0"

    print(
        f"[DataLoader] Creating stratified splits: "
        f"Train={train_ratio*100:.0f}%, Val={val_ratio*100:.0f}%, Test={test_ratio*100:.0f}%"
    )

    # First split: Train vs Temp (Val + Test)
    temp_ratio = val_ratio + test_ratio
    train_df, temp_df = train_test_split(
        df,
        test_size=temp_ratio,
        random_state=random_seed,
        stratify=df[PRIMARY_TARGET],
    )

    # Second split: Val vs Test
    val_relative_ratio = val_ratio / temp_ratio
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1.0 - val_relative_ratio),
        random_state=random_seed,
        stratify=temp_df[PRIMARY_TARGET],
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    print(
        f"[DataLoader] Split sizes: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}"
    )

    if save_to_disk:
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        train_path = PROCESSED_DATA_DIR / "train.csv"
        val_path = PROCESSED_DATA_DIR / "val.csv"
        test_path = PROCESSED_DATA_DIR / "test.csv"

        train_df.to_csv(train_path, index=False)
        val_df.to_csv(val_path, index=False)
        test_df.to_csv(test_path, index=False)
        print(f"[DataLoader] Saved processed splits to '{PROCESSED_DATA_DIR}'")

    return train_df, val_df, test_df


def get_data_splits(
    force_reload: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Convenience function to load existing processed splits, or create them if missing.
    """
    train_path = PROCESSED_DATA_DIR / "train.csv"
    val_path = PROCESSED_DATA_DIR / "val.csv"
    test_path = PROCESSED_DATA_DIR / "test.csv"

    if (
        not force_reload
        and train_path.exists()
        and val_path.exists()
        and test_path.exists()
    ):
        print(f"[DataLoader] Loading existing processed splits from: {PROCESSED_DATA_DIR}")
        train_df = pd.read_csv(train_path)
        val_df = pd.read_csv(val_path)
        test_df = pd.read_csv(test_path)
        return train_df, val_df, test_df

    # Otherwise load raw, clean, and create splits
    raw_df = load_raw_dataset()
    cleaned_df = clean_dataset(raw_df, drop_duplicates=True)
    return create_stratified_splits(cleaned_df, save_to_disk=True)


if __name__ == "__main__":
    print("=" * 60)
    print("STAGE 1: DATA LOADING, INSPECTION, AND LEAK-FREE SPLITTING")
    print("=" * 60)

    # 1. Load Raw
    df_raw = load_raw_dataset()
    inspection = inspect_raw_data(df_raw)
    print("\n--- Raw Dataset Summary ---")
    for k, v in inspection.items():
        print(f"  {k}: {v}")

    # 2. Clean & Split
    df_cleaned = clean_dataset(df_raw, drop_duplicates=True)
    train_split, val_split, test_split = create_stratified_splits(
        df_cleaned, save_to_disk=True
    )

    print("\nVerification: Checking for split overlap...")
    train_texts = set(train_split[TEXT_COL])
    val_texts = set(val_split[TEXT_COL])
    test_texts = set(test_split[TEXT_COL])

    train_val_overlap = train_texts.intersection(val_texts)
    train_test_overlap = train_texts.intersection(test_texts)
    val_test_overlap = val_texts.intersection(test_texts)

    print(f"  Train & Val text overlap: {len(train_val_overlap)} (Expected: 0)")
    print(f"  Train & Test text overlap: {len(train_test_overlap)} (Expected: 0)")
    print(f"  Val & Test text overlap: {len(val_test_overlap)} (Expected: 0)")
    print("\n[DataLoader] Stage 1 Data Preparation Complete!")
