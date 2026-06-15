"""
utils/pseudo_labeling.py

Stage 1 of the SIA pipeline: self-supervised pseudo-label generation.

Implements four independent "true severity" signals (1=Low ... 4=Critical):
  A. LLM zero-shot severity scoring   (signal name: "llm")
  B. Rule-based NLP features           (signal name: "rules")
  C. Resolution-time regression proxy  (signal name: "res_time")
  D. Embedding-based clustering        (signal name: "embedding")

Any subset (>=2) can be fused. The default config in CONFIG.DEFAULT_WEIGHTS
uses llm + rules + res_time, with "embedding" available for the ablation.

The fused "inferred_severity" is compared against the human "Priority_Level"
to derive the binary mismatch label that supervises Stage 2.
"""

import re
import numpy as np
import pandas as pd

SEVERITY_NAMES = {1: "Low", 2: "Medium", 3: "High", 4: "Critical"}
PRIORITY_TO_NUM = {"low": 1, "medium": 2, "high": 3, "critical": 4}

# ---------------------------------------------------------------------------
# Email-domain extraction (derives Product_Purchased from Customer_Email)
# ---------------------------------------------------------------------------

# Enterprise-tier email domains found in the dataset
_ENTERPRISE_DOMAINS = {"enterprise.org", "company.com", "tech.io"}


def extract_email_domain(df, email_col="Customer_Email", target_col="Product_Purchased"):
    """
    Derive a 'Product_Purchased' proxy from the Customer_Email domain.

    The problem statement lists "Customer Email / Product Purchased" as
    a proxy for customer tier / domain.  The actual dataset has emails but
    no product column, so we extract the domain and classify it:
      - enterprise.org  -> 'Enterprise'
      - company.com      -> 'Business'
      - tech.io          -> 'Tech'
      - example.com/net/org (generic) -> 'Consumer'
    """
    df = df.copy()

    def _domain_label(email):
        email = str(email).strip().lower()
        if "@" not in email:
            return "Consumer"
        domain = email.split("@", 1)[1]
        if domain == "enterprise.org":
            return "Enterprise"
        elif domain == "company.com":
            return "Business"
        elif domain == "tech.io":
            return "Tech"
        else:
            return "Consumer"

    if email_col in df.columns and target_col not in df.columns:
        df[target_col] = df[email_col].apply(_domain_label)
    return df

# ---------------------------------------------------------------------------
# Signal B: Rule-based NLP features
# ---------------------------------------------------------------------------

URGENCY_KEYWORDS = {
    4: ["urgent", "asap", "immediately", "critical", "emergency", "outage",
        "data loss", "security breach", "lawsuit", "legal action", "safety issue"],
    3: ["broken", "not working", "crashed", "failed", "unable to", "blocked",
        "refund", "cancel", "unacceptable", "frustrat"],
    2: ["issue", "problem", "slow", "delay", "error", "flicker"],
    1: ["inquiry", "request", "information", "how to", "wondering", "question"],
}

ESCALATION_PATTERNS = [
    r"third time", r"again and again", r"no response",
    r"already (contacted|reported|emailed)", r"still (not|unresolved)",
    r"escalat\w*", r"manager", r"week", r"every day",
]

NEGATION_PATTERN = re.compile(r"\b(not|never|n't|no longer|cannot|can't)\b", re.IGNORECASE)


def _keyword_hits(text_lower, keywords):
    return [kw for kw in keywords if kw in text_lower]


def rule_based_severity(text, return_evidence=False):
    """
    Score severity 1-4 from raw ticket text using keyword density,
    escalation-phrase detection, and a simple negation check.

    Returns either the score (float) or (score, evidence_dict) when
    return_evidence=True. Evidence is reused later for the dossier.
    """
    text_lower = str(text).lower()

    # Start from the highest keyword tier that has a hit, then add density bonus.
    base_score = 1.0
    matched_keywords = []
    for level in (4, 3, 2, 1):
        hits = _keyword_hits(text_lower, URGENCY_KEYWORDS[level])
        if hits:
            base_score = max(base_score, float(level))
            matched_keywords.extend(hits)

    escalation_hits = [pat for pat in ESCALATION_PATTERNS if re.search(pat, text_lower)]
    escalation_bonus = 0.4 * len(escalation_hits)

    negation_hits = NEGATION_PATTERN.findall(text_lower)
    # Only apply negation penalty when negation appears near LOW-urgency
    # keywords (e.g. "not urgent" -> reduce score). When negation is near
    # HIGH-urgency words (e.g. "not working", "cannot login") it actually
    # *confirms* urgency, so no penalty.
    low_urgency_near_negation = any(
        kw in text_lower for kw in URGENCY_KEYWORDS[1]
    ) and negation_hits
    negation_penalty = 0.3 * len(negation_hits) if low_urgency_near_negation else 0.0

    score = base_score + escalation_bonus - negation_penalty
    score = float(np.clip(round(score), 1, 4))

    if return_evidence:
        evidence = {
            "urgency_keywords": matched_keywords,
            "escalation_phrases": escalation_hits,
            "negation_count": len(negation_hits),
        }
        return score, evidence
    return score


# ---------------------------------------------------------------------------
# Signal C: Resolution-time regression proxy
# ---------------------------------------------------------------------------

def resolution_time_severity(df, category_col="Issue_Category", time_col="Resolution_Time_Hours",
                              return_medians=False):
    """
    Severity proxy based on how a ticket's resolution time deviates from the
    median resolution time for its category.

    Rationale: tickets that take *much longer* than peers in the same
    category often signal an under-resourced / under-prioritized issue
    (a "Hidden Crisis" candidate). Tickets resolved *much faster* than peers
    suggest the issue was minor relative to its category.
    """
    df = df.copy()
    df[time_col] = pd.to_numeric(df[time_col], errors="coerce")
    medians = df.groupby(category_col)[time_col].median()
    overall_median = df[time_col].median()

    cat_medians = df[category_col].map(medians).fillna(overall_median)
    ratio = df[time_col] / cat_medians.replace(0, np.nan)
    ratio = ratio.fillna(1.0)

    def ratio_to_severity(r):
        if r >= 2.0:
            return 4.0
        elif r >= 1.3:
            return 3.0
        elif r >= 0.7:
            return 2.0
        else:
            return 1.0

    scores = ratio.apply(ratio_to_severity).tolist()
    if return_medians:
        return scores, medians.to_dict(), float(overall_median)
    return scores


# ---------------------------------------------------------------------------
# Signal D: Embedding-based clustering for semantic urgency grouping
# ---------------------------------------------------------------------------

def embedding_cluster_severity(texts, anchor_scores, n_clusters=4,
                                model_name="sentence-transformers/all-MiniLM-L6-v2",
                                random_state=42):
    """
    Embed ticket text with a sentence-transformer, cluster into n_clusters
    groups, then rank the clusters by the mean of `anchor_scores`
    (typically rule_based_severity) within each cluster. Clusters are
    relabeled 1-4 in ascending order of their anchor mean, giving every
    ticket an embedding-derived severity bucket.

    Requires `sentence-transformers` and `scikit-learn`. Import is local so
    the rest of the pipeline can run without these heavier deps installed.
    """
    from sentence_transformers import SentenceTransformer
    from sklearn.cluster import KMeans

    model = SentenceTransformer(model_name)
    embeddings = model.encode(list(texts), show_progress_bar=False, normalize_embeddings=True)

    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    cluster_ids = km.fit_predict(embeddings)

    tmp = pd.DataFrame({"cluster": cluster_ids, "anchor": anchor_scores})
    cluster_rank = tmp.groupby("cluster")["anchor"].mean().sort_values()
    cluster_to_severity = {c: i + 1 for i, c in enumerate(cluster_rank.index)}

    return [cluster_to_severity[c] for c in cluster_ids]


# ---------------------------------------------------------------------------
# Signal A: LLM zero-shot severity scoring
# ---------------------------------------------------------------------------

LLM_PROMPT_TEMPLATE = (
    "You are a support ticket triage expert. Read the ticket below and "
    "classify its TRUE severity, independent of any priority label that may "
    "already be attached to it.\n\n"
    "Ticket Subject: {subject}\n"
    "Ticket Description: {description}\n\n"
    "Respond with exactly one word: Low, Medium, High, or Critical."
)


def load_llm_pipeline(model_name="microsoft/Phi-3-mini-4k-instruct", device=None):
    """
    Loads a small open-source instruct model for zero-shot severity scoring.
    Phi-3-mini is used by default (~3.8B params, fits in 4-bit on a single
    consumer GPU / free-tier Colab GPU). Swap model_name for
    "mistralai/Mistral-7B-Instruct-v0.2" if you have more VRAM.
    """
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

    if device is None:
        device = 0 if torch.cuda.is_available() else -1

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if device >= 0 else torch.float32,
        device_map="auto" if device >= 0 else None,
        trust_remote_code=False,
    )
    return pipeline("text-generation", model=model, tokenizer=tokenizer,
                     max_new_tokens=8, do_sample=False)


def llm_severity_score(pipe, subjects, descriptions, fallback=2.0):
    """
    Runs the LLM pipeline over (subject, description) pairs and parses the
    Low/Medium/High/Critical response into a 1-4 score. Falls back to
    `fallback` if the model output can't be parsed.
    """
    scores = []
    for subj, desc in zip(subjects, descriptions):
        prompt = LLM_PROMPT_TEMPLATE.format(subject=subj, description=desc)
        out = pipe(prompt)[0]["generated_text"]
        completion = out[len(prompt):].strip().lower()

        score = None
        for word, val in PRIORITY_TO_NUM.items():
            if word in completion:
                score = float(val)
                break
        scores.append(score if score is not None else fallback)
    return scores


# ---------------------------------------------------------------------------
# Fusion + mismatch label generation
# ---------------------------------------------------------------------------

DEFAULT_WEIGHTS = {"llm": 0.5, "rules": 0.3, "res_time": 0.2, "embedding": 0.0}


def fuse_signals(signal_scores, weights=None):
    """
    signal_scores: dict {signal_name: list/array of per-ticket scores (1-4)}
    weights:       dict {signal_name: float}. Defaults to DEFAULT_WEIGHTS,
                    restricted + renormalized to the signals actually provided.
    Returns: np.ndarray of fused severity scores, rounded to nearest int in [1,4].
    """
    weights = weights or DEFAULT_WEIGHTS
    active = {k: v for k, v in weights.items() if k in signal_scores and v > 0}
    if not active:
        # equal-weight fallback over whatever signals were provided
        active = {k: 1.0 for k in signal_scores}

    total_w = sum(active.values())
    n = len(next(iter(signal_scores.values())))
    fused = np.zeros(n)
    for name, w in active.items():
        fused += (w / total_w) * np.asarray(signal_scores[name], dtype=float)

    return np.clip(np.round(fused), 1, 4).astype(int)


def generate_mismatch_labels(inferred_severity, assigned_priority, threshold=2):
    """
    Binary mismatch label = 1 if |inferred - assigned| >= threshold buckets.

    Returns (mismatch_labels, severity_delta) where severity_delta =
    inferred_severity - assigned_severity (positive => "Hidden Crisis",
    negative => "False Alarm").
    """
    assigned_numeric = np.array(
        [PRIORITY_TO_NUM.get(str(p).strip().lower(), 2) for p in assigned_priority]
    )
    inferred = np.asarray(inferred_severity, dtype=int)
    delta = inferred - assigned_numeric
    mismatch = (np.abs(delta) >= threshold).astype(int)
    return mismatch, delta


def pairwise_signal_agreement(signal_a, signal_b, assigned_priority, threshold=2):
    """
    For the ablation table: computes how often two signals, used alone,
    agree on the binary mismatch decision (and how often each agrees with
    the fused decision can be computed by calling this twice).
    """
    mismatch_a, _ = generate_mismatch_labels(signal_a, assigned_priority, threshold)
    mismatch_b, _ = generate_mismatch_labels(signal_b, assigned_priority, threshold)
    agreement = float(np.mean(mismatch_a == mismatch_b))
    return agreement


def run_stage1(df, weights=None, threshold=2, use_llm=False, use_embedding=False,
                llm_pipe=None):
    """
    End-to-end Stage 1 driver. Computes the configured signals on `df`,
    fuses them, and returns a copy of df with the new columns:
      rule_score, res_time_score, [llm_score], [embedding_score],
      inferred_severity, inferred_severity_label, mismatch_label, severity_delta

    Set use_llm/use_embedding=False (default) to run the lightweight signals
    only -- useful for fast iteration / CI. Enable them for the full
    pipeline used in the notebook.
    """
    df = df.copy()
    df = extract_email_domain(df)
    texts = (df["Ticket_Subject"].astype(str) + ". " + df["Ticket_Description"].astype(str))

    rule_results = [rule_based_severity(t, return_evidence=True) for t in texts]
    df["rule_score"] = [r[0] for r in rule_results]
    df["_rule_evidence"] = [r[1] for r in rule_results]

    df["res_time_score"] = resolution_time_severity(df)

    signal_scores = {"rules": df["rule_score"].tolist(), "res_time": df["res_time_score"].tolist()}

    if use_llm:
        if llm_pipe is None:
            llm_pipe = load_llm_pipeline()
        df["llm_score"] = llm_severity_score(llm_pipe, df["Ticket_Subject"], df["Ticket_Description"])
        signal_scores["llm"] = df["llm_score"].tolist()

    if use_embedding:
        df["embedding_score"] = embedding_cluster_severity(texts, df["rule_score"].tolist())
        signal_scores["embedding"] = df["embedding_score"].tolist()

    inferred = fuse_signals(signal_scores, weights)
    df["inferred_severity"] = inferred
    df["inferred_severity_label"] = df["inferred_severity"].map(SEVERITY_NAMES)

    mismatch, delta = generate_mismatch_labels(inferred, df["Priority_Level"], threshold)
    df["mismatch_label"] = mismatch
    df["severity_delta"] = delta

    return df
