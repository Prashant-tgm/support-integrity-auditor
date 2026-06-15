"""
utils/model.py

Stage 2: the fine-tuned classifier.

Architecture:
  Ticket text  --> DeBERTa-v3-small (LoRA-adapted)  --> [CLS] pooled vector
  Structured features (channel one-hot, domain tier, log resolution time)
               --> small MLP projection
  [pooled_text ; projected_struct] --> 2-layer MLP --> binary logit
                                                        (0 = Consistent, 1 = Mismatch)

This satisfies the spec's requirement for a fine-tuned/adapter-trained model
(LoRA on DeBERTa-v3-small) that consumes both text and structured metadata,
with class-imbalance handled via weighted cross-entropy (see train_pipeline.py).
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset


DEFAULT_BASE_MODEL = "microsoft/deberta-v3-small"
DEFAULT_LORA_TARGETS = ["query_proj", "value_proj"]


class TicketDataset(Dataset):
    """Tokenizes ticket text and pairs it with precomputed structured features + labels."""

    def __init__(self, texts, struct_features, labels, tokenizer, max_length=256):
        self.encodings = tokenizer(
            list(texts), truncation=True, padding="max_length",
            max_length=max_length, return_tensors="pt",
        )
        self.struct_features = torch.tensor(struct_features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "struct_features": self.struct_features[idx],
            "labels": self.labels[idx],
        }


class SIAClassifier(nn.Module):
    """DeBERTa (optionally LoRA-wrapped) text encoder + structured-feature fusion head."""

    def __init__(self, encoder, struct_feat_dim, hidden_dim=128, num_labels=2,
                 class_weights=None):
        super().__init__()
        self.encoder = encoder
        encoder_hidden = encoder.config.hidden_size

        self.struct_proj = nn.Sequential(
            nn.Linear(struct_feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.classifier = nn.Sequential(
            nn.Linear(encoder_hidden + hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_labels),
        )

        self.register_buffer(
            "class_weights",
            torch.tensor(class_weights, dtype=torch.float32) if class_weights is not None else None,
            persistent=False,
        )

    def forward(self, input_ids, attention_mask, struct_features, labels=None):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0, :]  # [CLS] token representation

        struct_emb = self.struct_proj(struct_features)
        combined = torch.cat([pooled, struct_emb], dim=1)
        logits = self.classifier(combined)

        loss = None
        if labels is not None:
            weight = self.class_weights if self.class_weights is not None else None
            loss = nn.functional.cross_entropy(logits, labels, weight=weight)

        return {"loss": loss, "logits": logits}


def build_model(struct_feat_dim, base_model_name=DEFAULT_BASE_MODEL, num_labels=2,
                 lora_r=8, lora_alpha=16, lora_dropout=0.1, class_weights=None,
                 use_lora=True):
    """
    Loads the DeBERTa-v3-small backbone, wraps it with a LoRA adapter
    (targeting the query/value attention projections), and attaches the
    structured-feature fusion head.

    Set use_lora=False to fall back to full fine-tuning (e.g. for a quick
    sanity check on a tiny subset before committing to a full LoRA run).
    """
    from transformers import AutoModel

    encoder = AutoModel.from_pretrained(base_model_name)

    if use_lora:
        from peft import LoraConfig, get_peft_model
        lora_config = LoraConfig(
            r=lora_r, lora_alpha=lora_alpha,
            target_modules=DEFAULT_LORA_TARGETS,
            lora_dropout=lora_dropout, bias="none",
            task_type="FEATURE_EXTRACTION",
        )
        encoder = get_peft_model(encoder, lora_config)

    return SIAClassifier(encoder, struct_feat_dim, num_labels=num_labels, class_weights=class_weights)


def save_model(model, tokenizer, struct_encoder, save_dir):
    """Saves the LoRA adapter (or full encoder), classification head, tokenizer, and feature encoder config."""
    import os
    import json

    os.makedirs(save_dir, exist_ok=True)

    # Save encoder (LoRA adapter weights only if PEFT-wrapped, else full encoder)
    if hasattr(model.encoder, "save_pretrained"):
        model.encoder.save_pretrained(os.path.join(save_dir, "encoder"))
    tokenizer.save_pretrained(os.path.join(save_dir, "tokenizer"))

    # Save fusion head + class weights
    head_state = {
        "struct_proj": model.struct_proj.state_dict(),
        "classifier": model.classifier.state_dict(),
        "struct_feat_dim": model.struct_proj[0].in_features,
    }
    torch.save(head_state, os.path.join(save_dir, "head.pt"))

    with open(os.path.join(save_dir, "feature_encoder.json"), "w") as f:
        json.dump(struct_encoder.to_dict(), f, indent=2)


def load_model(save_dir, base_model_name=DEFAULT_BASE_MODEL, num_labels=2, class_weights=None):
    """Reconstructs a SIAClassifier from the artifacts written by save_model()."""
    import os
    from transformers import AutoModel, AutoTokenizer

    try:
        from peft import PeftModel
        base = AutoModel.from_pretrained(base_model_name)
        encoder = PeftModel.from_pretrained(base, os.path.join(save_dir, "encoder"))
    except Exception:
        encoder = AutoModel.from_pretrained(os.path.join(save_dir, "encoder"))

    tokenizer = AutoTokenizer.from_pretrained(os.path.join(save_dir, "tokenizer"), use_fast=False)

    head_state = torch.load(os.path.join(save_dir, "head.pt"), map_location="cpu")
    model = SIAClassifier(encoder, head_state["struct_feat_dim"], num_labels=num_labels,
                           class_weights=class_weights)
    model.struct_proj.load_state_dict(head_state["struct_proj"])
    model.classifier.load_state_dict(head_state["classifier"])

    return model, tokenizer
