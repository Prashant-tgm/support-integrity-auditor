# Support Integrity Auditor (SIA)

A self-supervised, evidence-grounded auditor that flags **Priority Mismatch** in CRM support
tickets: cases where a ticket's objective characteristics (text, channel, resolution time,
customer domain) conflict with its human-assigned `Ticket Priority`.

No mismatch labels exist in the source data. SIA bootstraps its own binary supervision signal
(Stage 1), fine-tunes a classifier on it (Stage 2), and produces a hallucination-free Evidence
Dossier for every flagged ticket (Stage 3).

DEPLOYED LINK: https://support-integrity-auditor-dash.streamlit.app/
---

## 1. Architecture

```mermaid
flowchart TB
    subgraph S1["Stage 1 — Pseudo-Label Generation (self-supervised)"]
        A["Ticket Subject + Description"]
        D["Ticket Type + Resolution Time"]
        A --> SigA["Signal A: LLM Zero-Shot Severity<br/>(Phi-3-mini-4k-instruct)"]
        A --> SigB["Signal B: Rule-based NLP Features<br/>(keyword density, escalation phrases, negation)"]
        D --> SigC["Signal C: Resolution-Time Regression<br/>(deviation from category median)"]
        A --> SigD["Signal D: Embedding Clustering<br/>(sentence-transformers + KMeans)"]
        SigA --> Fuse["Weighted Fusion"]
        SigB --> Fuse
        SigC --> Fuse
        SigD --> Fuse
        Fuse --> Inferred["Inferred Severity (1-4)"]
        Inferred --> Cmp{{"Compare vs<br/>Ticket Priority"}}
        Cmp --> Label["Binary Mismatch Label<br/>+ Severity Delta"]
    end

    subgraph S2["Stage 2 — Classifier Training"]
        Text["Ticket Text"] --> Enc["DeBERTa-v3-small + LoRA"]
        Struct["Structured Features<br/>(channel one-hot, domain tier, log resolution time)"] --> Proj["MLP Projection"]
        Enc --> CLS["[CLS] Embedding"]
        CLS --> Head["Fusion MLP"]
        Proj --> Head
        Head --> Pred["Binary Prediction:<br/>Consistent / Mismatch"]
        Label -. "supervises (weighted CE loss)" .-> Pred
    end

    subgraph S3["Stage 3 — Evidence Dossier"]
        Pred -- "if Mismatch = 1" --> Dossier["Build Dossier"]
        Inferred --> Dossier
        A --> Dossier
        D --> Dossier
        Dossier --> Out["Structured JSON Dossier<br/>(every claim traceable to an input field)"]
    end
```

---

## 2. Repository Structure

```
SIA/
├── notebook.ipynb              # Full reproducible pipeline: pseudo-labeling -> training -> inference
├── train_pipeline.py           # Standalone training script
├── predict.py                  # Inference: CSV in -> predictions + dossiers out
├── app.py                       # Streamlit web app
├── requirements.txt
├── README.md
├── data/
│   └── customer_support_tickets.csv  # 20,000-ticket CRM dataset
├── utils/
│   ├── pseudo_labeling.py        # Stage 1: all four signals + fusion + ablation helpers
│   │                              #   + normalize_columns() & extract_email_domain()
│   ├── feature_extraction.py     # Structured feature encoder (channel, domain tier, resolution time)
│   ├── model.py                  # Stage 2: DeBERTa-v3-small + LoRA + structured-feature fusion head
│   └── dossier_generator.py      # Stage 3: Evidence Dossier builder
└── models/
    └── sia_v1/                    # Created by train_pipeline.py / the notebook (gitignored)
```

---

## 3. Setup

```bash
pip install -r requirements.txt
```

The pipeline uses the dataset's raw column names directly (`Ticket_Subject`, `Ticket_Description`, `Priority_Level`, `Ticket_Channel`, `Resolution_Time_Hours`, `Issue_Category`, `Customer_Email`).

Since the dataset has `Customer_Email` but no `Product_Purchased`, the pipeline derives a
"domain tier" proxy from the email domain and adds it as the `Product_Purchased` column:
- `@enterprise.org` → Enterprise tier
- `@company.com` → Business tier
- `@tech.io` → Tech tier
- `@example.com/net/org` (generic) → Consumer tier

---

## 4. Stage 1 — Pseudo-Label Generation

### 4.1 Signals

| Signal | Source | What it measures |
|---|---|---|
| **A. LLM Zero-Shot Severity** | `microsoft/Phi-3-mini-4k-instruct`, prompted to classify Subject+Description as Low/Medium/High/Critical, independent of any label | Holistic semantic read of the issue's real-world urgency |
| **B. Rule-based NLP Features** | Keyword density across 4 urgency tiers, escalation-phrase regexes ("third time", "no response", "escalat..."), negation detection (only penalizes when near low-urgency keywords) | Surface-level urgency / escalation language |
| **C. Resolution-Time Regression** | Ratio of a ticket's `Resolution_Time_Hours` to its `Issue_Category` category median | Tickets that took far longer (or shorter) than peers in the same category often signal under- (or over-) prioritization |
| **D. Embedding Clustering** | `sentence-transformers/all-MiniLM-L6-v2` embeddings, KMeans (k=4), clusters ranked by mean rule-based score | Groups tickets by semantic similarity to surface clusters of similarly-worded issues that may share a true severity |

Each signal outputs a score in `{1, 2, 3, 4}` corresponding to `{Low, Medium, High, Critical}`.

### 4.2 Fusion Strategy

The default configuration (`utils.pseudo_labeling.DEFAULT_WEIGHTS`) fuses three signals:

```python
DEFAULT_WEIGHTS = {"llm": 0.5, "rules": 0.3, "res_time": 0.2, "embedding": 0.0}
```

`inferred_severity = round(weighted_average(active_signals))`, clipped to `[1, 4]`.

**Why these weights:** the LLM signal gets the largest weight because it reads the ticket
holistically (handles negation, sarcasm, and context that keyword rules miss — see the
adversarial section). The rule-based signal is a fast, interpretable sanity check and is given
secondary weight. Resolution time is the noisiest signal (confounded by staffing, time of day,
etc.) and is weighted lowest. The embedding signal is included for the ablation but set to 0 by
default — see results below for whether enabling it improves agreement.

**Binary mismatch label:**

```python
mismatch_label = 1  if  |inferred_severity - assigned_priority_severity| >= MISMATCH_THRESHOLD (default 2)
severity_delta = inferred_severity - assigned_priority_severity
mismatch_type  = "Hidden Crisis" if severity_delta > 0 else "False Alarm"
```

A "Hidden Crisis" is a ticket whose true severity is **higher** than its assigned priority
(under-prioritized); a "False Alarm" is the reverse (over-prioritized).

### 4.3 Ablation Table (fill in after running `notebook.ipynb` §3.6)

| Signal | Mismatch Rate | Agreement w/ Fused Label | Notes |
|---|---|---|---|
| Rule-based only | _TBD_ | _TBD_ | Fast, but blind to context/negation |
| Resolution-time only | _TBD_ | _TBD_ | Noisiest signal |
| LLM zero-shot only | _TBD_ | _TBD_ | Best single-signal performance expected |
| Embedding clustering only | _TBD_ | _TBD_ | Captures semantic similarity, not absolute severity |
| **Fused (default weights)** | _TBD_ | — | Final pseudo-label used for Stage 2 |

| Pairwise Agreement | Value |
|---|---|
| rules vs res_time | _TBD_ |
| rules vs llm | _TBD_ |
| rules vs embedding | _TBD_ |
| res_time vs llm | _TBD_ |
| res_time vs embedding | _TBD_ |
| llm vs embedding | _TBD_ |

*Run `python train_pipeline.py --data <csv> --use_llm --use_embedding` (or the notebook) to
populate this table — it prints exactly these rows under "Stage 1 Ablation".*

---

## 5. Stage 2 — Classifier Training

- **Backbone:** `microsoft/deberta-v3-small` with a LoRA adapter (`r=8`, targeting
  `query_proj`/`value_proj`) — satisfies the "fine-tuned or adapter-trained, not frozen
  zero-shot" requirement.
- **Inputs:** `Ticket_Subject + ". " + Ticket_Description` (tokenized, max 256 tokens) **plus**
  structured features: one-hot `Ticket_Channel` (including `Web Form`), a domain tier derived
  from `Customer_Email` domain (enterprise/business/tech/consumer), and log-scaled
  `Resolution_Time_Hours`.
- **Fusion head:** the DeBERTa `[CLS]` embedding is concatenated with a projected structured-
  feature vector and passed through a 2-layer MLP to a binary logit.
- **Imbalance handling:** class-weighted cross-entropy, with weights from
  `sklearn.utils.class_weight.compute_class_weight("balanced", ...)` computed on the training
  split's pseudo-label distribution.

---

## 6. Stage 3 — Evidence Dossier Schema

```json
{
  "ticket_id": "...",
  "assigned_priority": "Low",
  "inferred_severity": "Critical",
  "severity_delta": 3,
  "mismatch_type": "Hidden Crisis",
  "confidence_score": 0.91,
  "feature_evidence": [
    {"field": "Ticket_Description", "value": "Escalation language detected: matches pattern 'third time'", "contribution": "rule_based"},
    {"field": "Resolution_Time_Hours", "value": "72 hrs vs 'Technical issue' category median of 24.0 hrs", "contribution": "resolution_time"},
    {"field": "Ticket_Channel", "value": "Social media", "contribution": "channel_context"}
  ],
  "recommended_action": "Escalate immediately to L2 / on-call engineer"
}
```

**Hard rule:** every `feature_evidence[i].value` is read directly from the ticket row or from a
Stage 1 signal score already computed for that ticket (`utils/dossier_generator.py`). Nothing is
generated free-form, so dossiers cannot contain fabricated/unverifiable claims.

---

## 7. Evaluation & Verification Criteria (§5–6)

Run on the held-out test split (`train_pipeline.py` prints this block):

| Metric | Threshold | Result |
|---|---|---|
| Binary Classification Accuracy | ≥ 83% | _TBD_ |
| Macro F1 Score | ≥ 0.82 | _TBD_ |
| Recall — Consistent class | ≥ 0.78 | _TBD_ |
| Recall — Mismatched class | ≥ 0.78 | _TBD_ |
| Pseudo-Label Signal Agreement | — | see ablation table |
| Adversarial robustness (10 held-out) | ≥ 7/10 for 10% bonus | _TBD_ |

---

## 8. Running the Pipeline

**Train:**
```bash
python train_pipeline.py --data data/customer_support_tickets.csv \
    --output_dir models/sia_v1 --use_llm --use_embedding --epochs 4
```

**Predict on new tickets:**
```bash
python predict.py --model_dir models/sia_v1 \
    --input data/new_tickets.csv --output_prefix outputs/run1
```
Produces `outputs/run1_predictions.csv` and `outputs/run1_dossiers.json`.

**Launch the web app:**
```bash
streamlit run app.py
```
The app runs in **Stage 1-only mode** (pseudo-label vs assigned priority) if no trained model is
found at `models/sia_v1`, so the UI can be demoed before training completes.

---

## 9. Adversarial Robustness (Bonus, §5)

`notebook.ipynb` §6 includes a hand-crafted adversarial set: calmly-worded tickets describing
critical issues (e.g. a production outage reported with "no rush"), and alarmist tickets about
trivial issues (e.g. "URGENT EMERGENCY" about a missing sticker). The LLM signal (Signal A) is
the primary defense here, since it reads semantic content rather than surface keywords — the
rule-based signal alone is expected to misclassify most of these by design.

---

## 10. Limitations & Future Work

- The LLM and embedding signals add significant inference time over ~8,500 tickets; for fast
  iteration, run with `USE_LLM=False, USE_EMBEDDING=False` (rules + resolution-time only).
- The domain-tier feature is currently frequency-based (a proxy for "common consumer product" vs
  "niche/enterprise product"); a real customer-tier field (e.g. account plan) would be a stronger
  signal if available.
- Fusion weights are fixed heuristics; a natural extension is learning the fusion weights via a
  small logistic regression against a handful of human-reviewed spot checks.
