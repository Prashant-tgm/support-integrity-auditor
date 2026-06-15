"""
train_pipeline.py

Standalone training script for the Support Integrity Auditor (SIA).

Usage:
    python train_pipeline.py --data data/customer_support_tickets.csv \
                              --output_dir models/sia_v1 \
                              --use_llm --use_embedding --epochs 4

Pipeline:
    1. Load raw ticket CSV.
    2. Stage 1: run pseudo-labeling (fuse signals -> inferred_severity ->
       binary mismatch_label). Print the ablation table.
    3. Stage 2: build structured features, tokenize text, train the
       DeBERTa-v3-small + LoRA + structured-feature classifier with
       class-weighted cross-entropy.
    4. Evaluate on a held-out split and report Accuracy, Macro F1, and
       per-class Recall against the verification thresholds.
    5. Save the model, tokenizer, feature encoder, and resolution-time
       medians (needed later for dossier generation) to --output_dir.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

from utils.pseudo_labeling import (
    run_stage1, rule_based_severity, resolution_time_severity,
    generate_mismatch_labels, pairwise_signal_agreement, fuse_signals,
    extract_email_domain,
)
from utils.feature_extraction import StructuredFeatureEncoder
from utils.model import TicketDataset, build_model, save_model


def parse_args():
    p = argparse.ArgumentParser(description="Train the SIA priority-mismatch classifier")
    p.add_argument("--data", required=True, help="Path to the raw ticket CSV")
    p.add_argument("--output_dir", default="models/sia_v1")
    p.add_argument("--base_model", default="microsoft/deberta-v3-small")
    p.add_argument("--use_llm", action="store_true", help="Include LLM zero-shot severity signal (slow)")
    p.add_argument("--use_embedding", action="store_true", help="Include embedding-clustering signal")
    p.add_argument("--mismatch_threshold", type=int, default=2,
                    help="|inferred - assigned| severity buckets to flag as mismatch")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max_length", type=int, default=256)
    p.add_argument("--lora_r", type=int, default=8)
    p.add_argument("--no_lora", action="store_true", help="Disable LoRA, fully fine-tune the encoder")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def run_ablation(df, threshold):
    """
    Prints the ablation table required by the README: each individual
    signal's mismatch rate, and pairwise agreement between signals.
    """
    print("\n=== Stage 1 Ablation ===")
    signal_cols = [c for c in ["rule_score", "res_time_score", "llm_score", "embedding_score"] if c in df.columns]

    rows = []
    for col in signal_cols:
        mismatch, _ = generate_mismatch_labels(df[col], df["Priority_Level"], threshold)
        rows.append((col, mismatch.mean()))
    rows.append(("fused (inferred_severity)", df["mismatch_label"].mean()))

    for name, rate in rows:
        print(f"  {name:30s} mismatch_rate={rate:.3f}")

    print("\n  Pairwise agreement between signals:")
    for i in range(len(signal_cols)):
        for j in range(i + 1, len(signal_cols)):
            a, b = signal_cols[i], signal_cols[j]
            agree = pairwise_signal_agreement(df[a], df[b], df["Priority_Level"], threshold)
            print(f"    {a} vs {b}: {agree:.3f}")
    print("=========================\n")


def main():
    args = parse_args()
    np.random.seed(args.seed)

    print(f"Loading data from {args.data} ...")
    df = pd.read_csv(args.data)
    df = extract_email_domain(df)
    df = df.dropna(subset=["Ticket_Subject", "Ticket_Description", "Priority_Level",
                            "Ticket_Channel", "Product_Purchased", "Resolution_Time_Hours", "Issue_Category"])
    print(f"  {len(df)} tickets after dropping rows with missing required fields")

    # ------------------------------------------------------------------ #
    # Stage 1: pseudo-label generation
    # ------------------------------------------------------------------ #
    llm_pipe = None
    if args.use_llm:
        from utils.pseudo_labeling import load_llm_pipeline
        print("Loading LLM for zero-shot severity scoring (this may take a while)...")
        llm_pipe = load_llm_pipeline()

    print("Running Stage 1 pseudo-labeling ...")
    df = run_stage1(df, threshold=args.mismatch_threshold,
                     use_llm=args.use_llm, use_embedding=args.use_embedding, llm_pipe=llm_pipe)

    run_ablation(df, args.mismatch_threshold)
    print(f"Overall pseudo-label mismatch rate: {df['mismatch_label'].mean():.3f}")

    # Save resolution-time medians for dossier generation later
    _, cat_medians, overall_median = resolution_time_severity(df, return_medians=True)

    # ------------------------------------------------------------------ #
    # Stage 2: classifier training
    # ------------------------------------------------------------------ #
    texts = (df["Ticket_Subject"].astype(str) + ". " + df["Ticket_Description"].astype(str)).tolist()
    labels = df["mismatch_label"].values

    struct_encoder = StructuredFeatureEncoder()
    struct_features = struct_encoder.fit_transform(df)

    idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(idx, test_size=0.2, random_state=args.seed, stratify=labels)

    train_texts = [texts[i] for i in train_idx]
    test_texts = [texts[i] for i in test_idx]
    train_struct, test_struct = struct_features[train_idx], struct_features[test_idx]
    train_labels, test_labels = labels[train_idx], labels[test_idx]

    print(f"Train size: {len(train_idx)}, Test size: {len(test_idx)}")
    print(f"Train mismatch rate: {train_labels.mean():.3f}, Test mismatch rate: {test_labels.mean():.3f}")

    # Imbalance handling: class-weighted cross-entropy
    class_weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=train_labels)
    print(f"Class weights (Consistent, Mismatched): {class_weights}")

    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=False)

    train_ds = TicketDataset(train_texts, train_struct, train_labels, tokenizer, max_length=args.max_length)
    test_ds = TicketDataset(test_texts, test_struct, test_labels, tokenizer, max_length=args.max_length)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    model = build_model(
        struct_feat_dim=struct_encoder.feature_dim,
        base_model_name=args.base_model,
        lora_r=args.lora_r,
        class_weights=class_weights,
        use_lora=not args.no_lora,
    ).to(device)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    print("\n=== Training ===")
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out["loss"]

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / max(len(train_loader), 1)
        metrics = evaluate(model, test_loader, device)
        print(f"Epoch {epoch + 1}/{args.epochs} | train_loss={avg_loss:.4f} | "
              f"acc={metrics['accuracy']:.3f} | macro_f1={metrics['macro_f1']:.3f} | "
              f"recall_consistent={metrics['recall_consistent']:.3f} | "
              f"recall_mismatch={metrics['recall_mismatch']:.3f}")

    # ------------------------------------------------------------------ #
    # Final evaluation against verification thresholds
    # ------------------------------------------------------------------ #
    final_metrics = evaluate(model, test_loader, device)
    print("\n=== Final Evaluation vs Verification Criteria ===")
    print(f"  Binary Accuracy : {final_metrics['accuracy']:.4f}  (threshold >= 0.83)")
    print(f"  Macro F1        : {final_metrics['macro_f1']:.4f}  (threshold >= 0.82)")
    print(f"  Recall Consistent: {final_metrics['recall_consistent']:.4f}  (threshold >= 0.78)")
    print(f"  Recall Mismatched: {final_metrics['recall_mismatch']:.4f}  (threshold >= 0.78)")

    # ------------------------------------------------------------------ #
    # Save artifacts
    # ------------------------------------------------------------------ #
    os.makedirs(args.output_dir, exist_ok=True)
    save_model(model, tokenizer, struct_encoder, args.output_dir)

    with open(os.path.join(args.output_dir, "resolution_time_medians.json"), "w") as f:
        json.dump({"category_medians": cat_medians, "overall_median": overall_median}, f, indent=2)

    with open(os.path.join(args.output_dir, "metrics.json"), "w") as f:
        json.dump(final_metrics, f, indent=2)

    with open(os.path.join(args.output_dir, "stage1_config.json"), "w") as f:
        json.dump({
            "use_llm": args.use_llm,
            "use_embedding": args.use_embedding,
            "mismatch_threshold": args.mismatch_threshold,
        }, f, indent=2)

    print(f"\nSaved model + artifacts to {args.output_dir}")


def evaluate(model, loader, device):
    import torch
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            preds = out["logits"].argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(batch["labels"].cpu().numpy().tolist())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    recalls = recall_score(all_labels, all_preds, average=None, labels=[0, 1], zero_division=0)
    return {
        "accuracy": accuracy_score(all_labels, all_preds),
        "macro_f1": f1_score(all_labels, all_preds, average="macro", zero_division=0),
        "recall_consistent": float(recalls[0]),
        "recall_mismatch": float(recalls[1]),
        "confusion_matrix": confusion_matrix(all_labels, all_preds, labels=[0, 1]).tolist(),
    }


if __name__ == "__main__":
    main()
