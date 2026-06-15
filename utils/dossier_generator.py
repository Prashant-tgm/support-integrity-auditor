"""
utils/dossier_generator.py

Stage 3: builds the structured Evidence Dossier for every ticket flagged as
a Priority Mismatch.

Hard rule enforced here: every `feature_evidence` entry's "value" is read
directly from the input row or from signals computed earlier in the
pipeline (rule_score evidence, category resolution-time medians) -- nothing
is generated free-form by an LLM, so dossiers cannot contain hallucinated
claims.
"""

from .pseudo_labeling import SEVERITY_NAMES


def _severity_label(score):
    return SEVERITY_NAMES.get(int(round(score)), "Medium")


def recommend_action(mismatch_type, delta):
    if mismatch_type == "Hidden Crisis":
        if abs(delta) >= 3:
            return "Escalate immediately to L2 / on-call engineer"
        return "Re-prioritize upward and reassign to a senior agent"
    else:  # False Alarm
        if abs(delta) >= 3:
            return "Downgrade priority significantly; free up escalation resources"
        return "Downgrade priority; reassign freed capacity to higher-severity backlog"


def build_feature_evidence(row, rule_evidence, category_median, overall_median):
    """
    Assembles the feature_evidence list. Every item references a concrete
    field/value pair that is verifiable against `row` or the precomputed
    category statistics passed in.
    """
    evidence = []

    for phrase in rule_evidence.get("escalation_phrases", []):
        evidence.append({
            "field": "Ticket_Description",
            "value": f"Escalation language detected: matches pattern '{phrase}'",
            "contribution": "rule_based",
        })

    for kw in rule_evidence.get("urgency_keywords", []):
        evidence.append({
            "field": "Ticket_Description",
            "value": f"Urgency keyword present: '{kw}'",
            "contribution": "rule_based",
        })

    if rule_evidence.get("negation_count", 0) > 0:
        evidence.append({
            "field": "Ticket_Description",
            "value": f"{rule_evidence['negation_count']} negation term(s) detected near urgency language",
            "contribution": "rule_based",
        })

    res_time = row.get("Resolution_Time_Hours")
    cat = row.get("Issue_Category")
    med = category_median.get(cat, overall_median)
    evidence.append({
        "field": "Resolution_Time_Hours",
        "value": f"{res_time} hrs vs '{cat}' category median of {round(med, 1)} hrs",
        "contribution": "resolution_time",
    })

    evidence.append({
        "field": "Ticket_Channel",
        "value": str(row.get("Ticket_Channel")),
        "contribution": "channel_context",
    })

    evidence.append({
        "field": "Product_Purchased",
        "value": str(row.get("Product_Purchased", "N/A")),
        "contribution": "domain_context",
    })

    # Include Customer_Email domain as additional context if available
    email = row.get("Customer_Email", "")
    if email and "@" in str(email):
        evidence.append({
            "field": "Customer_Email (domain tier)",
            "value": str(email).split("@", 1)[1],
            "contribution": "domain_context",
        })

    # Always include the raw signal scores so the dossier is auditable end-to-end.
    if "rule_score" in row:
        evidence.append({
            "field": "rule_score (Stage 1 signal)",
            "value": row["rule_score"],
            "contribution": "rule_based",
        })
    if "res_time_score" in row:
        evidence.append({
            "field": "res_time_score (Stage 1 signal)",
            "value": row["res_time_score"],
            "contribution": "resolution_time",
        })
    if "llm_score" in row:
        evidence.append({
            "field": "llm_score (Stage 1 signal)",
            "value": row["llm_score"],
            "contribution": "llm",
        })
    if "embedding_score" in row:
        evidence.append({
            "field": "embedding_score (Stage 1 signal)",
            "value": row["embedding_score"],
            "contribution": "embedding",
        })

    return evidence


def generate_dossier(row, inferred_severity, severity_delta, confidence,
                      rule_evidence, category_median, overall_median):
    """
    row: a dict-like (pandas Series or dict) for a single ticket, must
         contain at minimum: Ticket_ID, Priority_Level, Resolution_Time_Hours,
         Issue_Category, Ticket_Channel, Product_Purchased.
    inferred_severity: int 1-4 (fused Stage 1 output)
    severity_delta: inferred_severity - assigned_severity
    confidence: float 0-1, the classifier's predicted probability of mismatch
    rule_evidence: dict returned by rule_based_severity(..., return_evidence=True)
    category_median / overall_median: from resolution_time_severity(..., return_medians=True)
    """
    mismatch_type = "Hidden Crisis" if severity_delta > 0 else "False Alarm"

    return {
        "ticket_id": row.get("Ticket_ID"),
        "assigned_priority": row.get("Priority_Level"),
        "inferred_severity": _severity_label(inferred_severity),
        "severity_delta": int(severity_delta),
        "mismatch_type": mismatch_type,
        "confidence_score": round(float(confidence), 3),
        "feature_evidence": build_feature_evidence(row, rule_evidence, category_median, overall_median),
        "recommended_action": recommend_action(mismatch_type, severity_delta),
    }
