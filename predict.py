"""
predict.py

Inference script. Loads a trained SIA model and runs it on a CSV of tickets,
producing:
  - <output>_predictions.csv : one row per ticket with binary verdict,
    inferred severity, severity delta, and mismatch probability.
  - <output>_dossiers.json    : Evidence Dossier (per the required schema)
    for every ticket flagged as a Priority Mismatch.

Usage:
    python predict.py --model_dir models/sia_v1 \
                       --input data/new_tickets.csv \
                       --output_prefix outputs/run1
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

from utils.pseudo_labeling import (
    run_stage1, rule_based_severity, resolution_time_severity, SEVERITY_NAMES,
    extract_email_domain,
)
from utils.feature_extraction import StructuredFeatureEncoder
from utils.model import TicketDataset, load_model
from utils.dossier_generator import generate_dossier


def parse_args():
    p = argparse.ArgumentParser(description="Run SIA inference on a ticket CSV")
    p.add_argument("--model_dir", required=True)
    p.add_argument("--input", required=True, help="CSV of tickets to score")
    p.add_argument("--output_prefix", default="outputs/predictions")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_length", type=int, default=256)
    return p.parse_args()


def main():
    args = parse_args()

    df = pd.read_csv(args.input)
    df = extract_email_domain(df)
    df = df.dropna(subset=["Ticket_Subject", "Ticket_Description", "Ticket_Channel",
                            "Product_Purchased", "Resolution_Time_Hours", "Issue_Category"]).reset_index(drop=True)

    # Stage 1 config saved during training tells us which signals to recompute
    with open(os.path.join(args.model_dir, "stage1_config.json")) as f:
        stage1_cfg = json.load(f)

    llm_pipe = None
    if stage1_cfg.get("use_llm"):
        from utils.pseudo_labeling import load_llm_pipeline
        llm_pipe = load_llm_pipeline()

    # If 'Ticket Priority' isn't present (truly new/unlabeled tickets), use a
    # neutral placeholder so Stage 1 still runs -- inferred_severity itself
    # is independent of this column.
    if "Priority_Level" not in df.columns:
        df["Priority_Level"] = "Medium"

    df = run_stage1(df, threshold=stage1_cfg.get("mismatch_threshold", 2),
                     use_llm=stage1_cfg.get("use_llm", False),
                     use_embedding=stage1_cfg.get("use_embedding", False),
                     llm_pipe=llm_pipe)

    # Structured features, using the encoder fit during training
    with open(os.path.join(args.model_dir, "feature_encoder.json")) as f:
        struct_encoder = StructuredFeatureEncoder.from_dict(json.load(f))
    struct_features = struct_encoder.transform(df)

    # Resolution-time medians from training (for dossier evidence)
    with open(os.path.join(args.model_dir, "resolution_time_medians.json")) as f:
        res_time_stats = json.load(f)
    cat_medians = res_time_stats["category_medians"]
    overall_median = res_time_stats["overall_median"]

    # Load model
    model, tokenizer = load_model(args.model_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    texts = (df["Ticket_Subject"].astype(str) + ". " + df["Ticket_Description"].astype(str)).tolist()
    dummy_labels = np.zeros(len(df), dtype=int)
    ds = TicketDataset(texts, struct_features, dummy_labels, tokenizer, max_length=args.max_length)

    from torch.utils.data import DataLoader
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)

    all_probs = []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                         struct_features=batch["struct_features"])
            probs = torch.softmax(out["logits"], dim=-1)[:, 1]  # P(mismatch)
            all_probs.extend(probs.cpu().numpy().tolist())

    df["mismatch_probability"] = all_probs
    df["mismatch_prediction"] = (df["mismatch_probability"] >= 0.5).astype(int)

    # ------------------------------------------------------------------ #
    # Write predictions CSV
    # ------------------------------------------------------------------ #
    os.makedirs(os.path.dirname(args.output_prefix) or ".", exist_ok=True)
    pred_cols = ["Ticket_ID", "Priority_Level", "inferred_severity_label", "severity_delta",
                  "mismatch_probability", "mismatch_prediction"]
    pred_cols = [c for c in pred_cols if c in df.columns]
    df[pred_cols].to_csv(f"{args.output_prefix}_predictions.csv", index=False)
    print(f"Wrote predictions to {args.output_prefix}_predictions.csv")

    # ------------------------------------------------------------------ #
    # Write Evidence Dossiers for flagged tickets
    # ------------------------------------------------------------------ #
    dossiers = []
    for _, row in df[df["mismatch_prediction"] == 1].iterrows():
        text = f"{row['Ticket_Subject']}. {row['Ticket_Description']}"
        _, rule_evidence = rule_based_severity(text, return_evidence=True)
        dossier = generate_dossier(
            row, row["inferred_severity"], row["severity_delta"],
            row["mismatch_probability"], rule_evidence, cat_medians, overall_median,
        )
        dossiers.append(dossier)

    with open(f"{args.output_prefix}_dossiers.json", "w") as f:
        json.dump(dossiers, f, indent=2, default=str)
    print(f"Wrote {len(dossiers)} dossiers to {args.output_prefix}_dossiers.json")


if __name__ == "__main__":
    main()
