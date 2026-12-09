"""
Stage 3: Model B - Fine-Tuned DistilBERT Transformer for Intent Classification.
Supports both GPU acceleration (for Google Colab/CUDA) and CPU-efficient execution.
Evaluates on the exact same held-out test set as Model A (Baseline).
"""

import argparse
import json
import time
import sys
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional, Sequence

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)

from src.config import (
    TRANSFORMER_MODEL_DIR,
    FIGURES_DIR,
    METRICS_DIR,
    RANDOM_SEED,
    TEXT_COL,
    PRIMARY_TARGET,
    INTENT_TO_CATEGORY,
)
from src.data_loader import get_data_splits

# PyTorch Seed
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)


class DistilBertClassifier:
    """
    Scikit-learn-compatible inference wrapper around a saved DistilBERT sequence classifier.
    Exposes `classes_` and `predict_proba(texts)` for seamless use in routing and LIME XAI.
    """

    def __init__(
        self,
        model_dir: Path = TRANSFORMER_MODEL_DIR,
        device: Optional[str] = None,
        max_length: int = 128,
        batch_size: int = 32,
    ):
        self.model_dir = Path(model_dir)
        if not self.model_dir.exists() or not (self.model_dir / "config.json").exists():
            raise FileNotFoundError(
                f"Fine-tuned DistilBERT model not found at: {self.model_dir}"
            )

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.batch_size = batch_size

        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(self.model_dir))
        self.model.to(self.device)
        self.model.eval()

        id2label = self.model.config.id2label
        num_labels = len(id2label)
        self.classes_ = np.array(
            [id2label[i] if i in id2label else id2label[str(i)] for i in range(num_labels)]
        )
        self.label2id = {label: idx for idx, label in enumerate(self.classes_)}

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """Return class probability matrix of shape (n_samples, n_classes)."""
        if isinstance(texts, str):
            text_list = [texts]
        else:
            text_list = [str(t) for t in texts]

        if not text_list:
            return np.empty((0, len(self.classes_)), dtype=np.float32)

        all_probs = []
        with torch.no_grad():
            for i in range(0, len(text_list), self.batch_size):
                batch_texts = text_list[i : i + self.batch_size]
                encoding = self.tokenizer(
                    batch_texts,
                    truncation=True,
                    padding=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoding = {k: v.to(self.device) for k, v in encoding.items()}
                logits = self.model(**encoding).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                all_probs.append(probs)

        return np.vstack(all_probs)

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        """Return predicted intent labels for the given texts."""
        probs = self.predict_proba(texts)
        return self.classes_[np.argmax(probs, axis=1)]


class TicketDataset(Dataset):
    """PyTorch Dataset for customer support tickets."""

    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_length: int = 48):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = str(self.texts[idx])
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {key: val.squeeze(0) for key, val in encoding.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def prepare_labels(train_df: pd.DataFrame) -> Tuple[Dict[str, int], Dict[int, str]]:
    """Create reproducible label mapping from training intents."""
    unique_intents = sorted(train_df[PRIMARY_TARGET].unique())
    label2id = {intent: i for i, intent in enumerate(unique_intents)}
    id2label = {i: intent for i, intent in enumerate(unique_intents)}
    return label2id, id2label


def train_distilbert(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    model_name: str = "distilbert-base-uncased",
    epochs: int = 2,
    batch_size: int = 32,
    learning_rate: float = 3e-5,
    max_length: int = 48,
    device: str = "cpu",
    fast_cpu: bool = False,
) -> Tuple[AutoModelForSequenceClassification, AutoTokenizer, Dict[str, int], float]:
    """
    Fine-tune DistilBERT on customer support tickets.
    """
    label2id, id2label = prepare_labels(train_df)
    num_labels = len(label2id)

    # If running fast CPU mode, take a balanced stratified sample of 1,080 training samples (40 per intent)
    if fast_cpu and len(train_df) > 1500:
        print("[Transformer] Fast CPU Mode: Creating balanced stratified training subset (1,080 samples)...")
        from sklearn.model_selection import train_test_split
        train_df, _ = train_test_split(
            train_df,
            train_size=1080,
            stratify=train_df[PRIMARY_TARGET],
            random_state=RANDOM_SEED,
        )
        train_df = train_df.reset_index(drop=True)
        val_df, _ = train_test_split(
            val_df,
            train_size=405,
            stratify=val_df[PRIMARY_TARGET],
            random_state=RANDOM_SEED,
        )
        val_df = val_df.reset_index(drop=True)

    print(f"[Transformer] Initializing {model_name} with {num_labels} classes on device '{device}'...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )
    model.to(device)

    # Encode datasets
    train_labels = [label2id[intent] for intent in train_df[PRIMARY_TARGET]]
    val_labels = [label2id[intent] for intent in val_df[PRIMARY_TARGET]]

    train_dataset = TicketDataset(train_df[TEXT_COL].tolist(), train_labels, tokenizer, max_length)
    val_dataset = TicketDataset(val_df[TEXT_COL].tolist(), val_labels, tokenizer, max_length)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )

    print(f"[Transformer] Starting fine-tuning: {len(train_dataset)} samples, {epochs} epochs, batch size {batch_size}...")
    start_train_time = time.time()

    for epoch in range(epochs):
        model.train()
        total_train_loss = 0.0

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            total_train_loss += loss.item()
            if (step + 1) % 10 == 0 or (step + 1) == len(train_loader):
                print(
                    f"  Epoch {epoch+1}/{epochs} | Step {step+1}/{len(train_loader)} | "
                    f"Loss: {loss.item():.4f}"
                )

        # Validation at epoch end
        model.eval()
        val_loss = 0.0
        val_preds, val_targets = [], []
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                val_loss += outputs.loss.item()

                logits = outputs.logits
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                val_preds.extend(preds)
                val_targets.extend(labels.cpu().numpy())

        val_acc = accuracy_score(val_targets, val_preds)
        print(
            f"--> Epoch {epoch+1} Completed | Train Loss: {total_train_loss/len(train_loader):.4f} | "
            f"Val Loss: {val_loss/len(val_loader):.4f} | Val Accuracy: {val_acc*100:.2f}%"
        )

    train_duration = time.time() - start_train_time
    print(f"[Transformer] Training finished in {train_duration:.2f} seconds.")

    # Save model and tokenizer
    TRANSFORMER_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(TRANSFORMER_MODEL_DIR)
    tokenizer.save_pretrained(TRANSFORMER_MODEL_DIR)

    with open(TRANSFORMER_MODEL_DIR / "label_mapping.json", "w", encoding="utf-8") as f:
        json.dump({"label2id": label2id, "id2label": id2label}, f, indent=4)

    print(f"[Transformer] Model artifacts saved to: {TRANSFORMER_MODEL_DIR}")
    return model, tokenizer, label2id, train_duration


def evaluate_distilbert(
    model: AutoModelForSequenceClassification,
    tokenizer: AutoTokenizer,
    test_df: pd.DataFrame,
    label2id: Dict[str, int],
    device: str = "cpu",
    batch_size: int = 64,
    max_length: int = 48,
    max_eval_samples: int = None,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate fine-tuned DistilBERT on the held-out test split.
    """
    if max_eval_samples and len(test_df) > max_eval_samples:
        print(f"[Transformer] Subsampling test set to {max_eval_samples} samples for fast CPU evaluation...")
        eval_df = test_df.sample(n=max_eval_samples, random_state=RANDOM_SEED).reset_index(drop=True)
    else:
        eval_df = test_df.copy()

    id2label = {v: k for k, v in label2id.items()}
    true_intents = eval_df[PRIMARY_TARGET].tolist()
    true_labels = [label2id[intent] for intent in true_intents]

    dataset = TicketDataset(eval_df[TEXT_COL].tolist(), true_labels, tokenizer, max_length)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    model.eval()
    all_logits = []

    start_eval = time.time()
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            all_logits.append(outputs.logits.cpu())

    eval_duration = time.time() - start_eval
    avg_latency_ms = (eval_duration / len(eval_df)) * 1000.0

    logits = torch.cat(all_logits, dim=0)
    probabilities = torch.softmax(logits, dim=1).numpy()
    pred_indices = np.argmax(probabilities, axis=1)
    pred_intents = [id2label[i] for i in pred_indices]
    confidences = np.max(probabilities, axis=1)

    # Classification metrics
    acc = accuracy_score(true_intents, pred_intents)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        true_intents, pred_intents, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        true_intents, pred_intents, average="weighted", zero_division=0
    )

    # Category level evaluation
    pred_categories = [INTENT_TO_CATEGORY.get(intent, "UNKNOWN") for intent in pred_intents]
    true_categories = eval_df["category"].tolist()
    cat_accuracy = float(accuracy_score(true_categories, pred_categories))

    # Multiclass Brier Score
    one_hot_targets = np.zeros_like(probabilities)
    for i, idx in enumerate(true_labels):
        one_hot_targets[i, idx] = 1.0
    multiclass_brier = float(np.mean(np.sum((probabilities - one_hot_targets) ** 2, axis=1)))

    # Per-class breakdown
    class_names = sorted(list(label2id.keys()))
    p_cls, r_cls, f1_cls, s_cls = precision_recall_fscore_support(
        true_intents, pred_intents, labels=class_names, zero_division=0
    )
    per_class = {
        cls_name: {
            "precision": float(p_cls[i]),
            "recall": float(r_cls[i]),
            "f1": float(f1_cls[i]),
            "support": int(s_cls[i]),
        }
        for i, cls_name in enumerate(class_names)
    }

    results = {
        "model_name": "Fine-Tuned DistilBERT",
        "sample_count": len(eval_df),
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
        "per_class": per_class,
    }

    return results, np.array(true_intents), np.array(pred_intents), confidences


def plot_transformer_confusion_matrix(
    true_intents: np.ndarray,
    pred_intents: np.ndarray,
    class_names: List[str],
) -> None:
    """Plot normalized confusion matrix for DistilBERT."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(true_intents, pred_intents, labels=class_names, normalize="true")

    plt.figure(figsize=(16, 14))
    sns.heatmap(
        cm,
        annot=False,
        cmap="Greens",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Normalized Accuracy"},
    )
    plt.title(
        "Fine-Tuned DistilBERT: Normalized Confusion Matrix (Test Set)",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    plt.xlabel("Predicted Intent", fontsize=11)
    plt.ylabel("True Intent", fontsize=11)
    plt.xticks(rotation=90, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    cm_path = FIGURES_DIR / "07_transformer_confusion_matrix.png"
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"[Transformer] Saved confusion matrix to: {cm_path}")


def plot_model_comparison(baseline_metrics: Dict[str, Any], transformer_metrics: Dict[str, Any]) -> None:
    """Generate side-by-side comparison bar chart for Baseline vs Transformer."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    
    b_test = baseline_metrics["test_metrics"]
    t_test = transformer_metrics
    
    metrics = ["Accuracy", "Macro F1", "Category Acc", "Avg Conf"]
    baseline_vals = [
        b_test["accuracy"] * 100,
        b_test["macro_f1"] * 100,
        b_test["category_level_accuracy"] * 100,
        b_test["avg_confidence"] * 100,
    ]
    transformer_vals = [
        t_test["accuracy"] * 100,
        t_test["macro_f1"] * 100,
        t_test["category_level_accuracy"] * 100,
        t_test["avg_confidence"] * 100,
    ]

    x = np.arange(len(metrics))
    width = 0.35

    plt.figure(figsize=(10, 6))
    rects1 = plt.bar(x - width / 2, baseline_vals, width, label="Model A (TF-IDF + LogReg)", color="#457b9d")
    rects2 = plt.bar(x + width / 2, transformer_vals, width, label="Model B (DistilBERT)", color="#2a9d8f")

    plt.ylabel("Score (%)", fontsize=12)
    plt.title("Comparative Performance: Baseline vs. Fine-Tuned Transformer", fontsize=14, fontweight="bold", pad=12)
    plt.xticks(x, metrics, fontsize=11)
    plt.ylim(80, 105)
    plt.legend(loc="lower right")

    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            plt.annotate(
                f"{height:.2f}%",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    autolabel(rects1)
    autolabel(rects2)

    plt.tight_layout()
    comp_fig_path = FIGURES_DIR / "08_model_comparison.png"
    plt.savefig(comp_fig_path, dpi=300)
    plt.close()
    print(f"[Transformer] Saved comparison chart to: {comp_fig_path}")


def run_transformer_experiment(
    epochs: int = 1,
    batch_size: int = 32,
    fast_cpu: bool = True,
    max_eval_samples: int = 1000,
) -> Dict[str, Any]:
    """Execute complete Stage 3 fine-tuning and evaluation workflow."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Transformer] Execution Device: {device.upper()}")

    # 1. Load data splits
    train_df, val_df, test_df = get_data_splits()

    # 2. Train model
    model, tokenizer, label2id, train_time = train_distilbert(
        train_df,
        val_df,
        epochs=epochs,
        batch_size=batch_size,
        device=device,
        fast_cpu=fast_cpu,
    )

    # 3. Evaluate on held-out test split
    test_metrics, true_intents, pred_intents, confidences = evaluate_distilbert(
        model,
        tokenizer,
        test_df,
        label2id,
        device=device,
        batch_size=64,
        max_eval_samples=max_eval_samples if device == "cpu" else None,
    )
    test_metrics["training_time_seconds"] = round(train_time, 2)
    test_metrics["device_used"] = device

    # 4. Save metrics
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    trans_metrics_path = METRICS_DIR / "transformer_metrics.json"
    with open(trans_metrics_path, "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=4)
    print(f"[Transformer] Exported transformer metrics to: {trans_metrics_path}")

    # 5. Plot confusion matrix
    class_names = sorted(list(label2id.keys()))
    plot_transformer_confusion_matrix(true_intents, pred_intents, class_names)

    # 6. Compare with Baseline
    baseline_metrics_path = METRICS_DIR / "baseline_metrics.json"
    if baseline_metrics_path.exists():
        with open(baseline_metrics_path, "r", encoding="utf-8") as f:
            baseline_metrics = json.load(f)
        plot_model_comparison(baseline_metrics, test_metrics)

        comparison_data = {
            "baseline": baseline_metrics["test_metrics"],
            "transformer": test_metrics,
        }
        with open(METRICS_DIR / "model_comparison.json", "w", encoding="utf-8") as f:
            json.dump(comparison_data, f, indent=4)

    return test_metrics


def evaluate_saved_distilbert(
    model_dir: Path = TRANSFORMER_MODEL_DIR,
    max_eval_samples: Optional[int] = None,
    batch_size: int = 64,
    max_length: int = 128,
) -> Dict[str, Any]:
    """
    Load an already fine-tuned DistilBERT model from disk and evaluate it on the
    held-out test split, updating metrics JSONs and comparison/confusion-matrix plots.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Transformer] Evaluating saved model at {model_dir} on {device.upper()}...")

    _, _, test_df = get_data_splits()
    classifier = DistilBertClassifier(model_dir=model_dir, device=device, max_length=max_length, batch_size=batch_size)
    label2id = classifier.label2id

    test_metrics, true_intents, pred_intents, _ = evaluate_distilbert(
        classifier.model,
        classifier.tokenizer,
        test_df,
        label2id,
        device=device,
        batch_size=batch_size,
        max_length=max_length,
        max_eval_samples=max_eval_samples,
    )
    test_metrics["device_used"] = device

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    trans_metrics_path = METRICS_DIR / "transformer_metrics.json"
    with open(trans_metrics_path, "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=4)
    print(f"[Transformer] Exported transformer metrics to: {trans_metrics_path}")

    class_names = sorted(list(label2id.keys()))
    plot_transformer_confusion_matrix(true_intents, pred_intents, class_names)

    baseline_metrics_path = METRICS_DIR / "baseline_metrics.json"
    if baseline_metrics_path.exists():
        with open(baseline_metrics_path, "r", encoding="utf-8") as f:
            baseline_metrics = json.load(f)
        plot_model_comparison(baseline_metrics, test_metrics)

        comparison_data = {
            "baseline": baseline_metrics["test_metrics"],
            "transformer": test_metrics,
        }
        with open(METRICS_DIR / "model_comparison.json", "w", encoding="utf-8") as f:
            json.dump(comparison_data, f, indent=4)
        print(f"[Transformer] Updated model_comparison.json")

    return test_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 3: Fine-Tune and Evaluate DistilBERT.")
    parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for training")
    parser.add_argument("--full_train", action="store_true", help="Train on full 17k dataset (recommended on GPU)")
    parser.add_argument("--evaluate_only", action="store_true", help="Evaluate saved model in models/transformer without retraining")
    args = parser.parse_args()

    if args.evaluate_only:
        results = evaluate_saved_distilbert()
    else:
        use_fast_cpu = not args.full_train and not torch.cuda.is_available()

        print("=" * 60)
        print("STAGE 3: MODEL B — DISTILBERT FINE-TUNING & EVALUATION")
        print(f"Mode: {'Full Dataset' if args.full_train else 'Fast CPU Benchmark (Stratified)'}")
        print("=" * 60)

        results = run_transformer_experiment(
            epochs=args.epochs,
            batch_size=args.batch_size,
            fast_cpu=use_fast_cpu,
            max_eval_samples=1000 if not args.full_train and not torch.cuda.is_available() else None,
        )

    print("\n" + "=" * 60)
    print("DISTILBERT TEST SET RESULTS SUMMARY")
    print("=" * 60)
    print(f"Accuracy:                 {results['accuracy']*100:.2f}%")
    print(f"Macro F1-Score:           {results['macro_f1']*100:.2f}%")
    print(f"Macro Precision:          {results['macro_precision']*100:.2f}%")
    print(f"Macro Recall:             {results['macro_recall']*100:.2f}%")
    print(f"Weighted F1-Score:        {results['weighted_f1']*100:.2f}%")
    print(f"Category-Level Accuracy:  {results['category_level_accuracy']*100:.2f}%")
    print(f"Average Confidence:       {results['avg_confidence']*100:.2f}%")
    print(f"Multiclass Brier Score:   {results['multiclass_brier_score']:.4f}")
    print(f"Inference Latency:        {results['avg_latency_ms']:.2f} ms / sample")
    if "training_time_seconds" in results:
        print(f"Training Time:            {results['training_time_seconds']:.2f} seconds")
    print("=" * 60)
