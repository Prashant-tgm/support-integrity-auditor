"""
app.py

Streamlit front-end for the Support Integrity Auditor.

Tabs:
  - Single Ticket : form input -> binary verdict + Evidence Dossier
  - Batch Upload  : CSV upload -> predictions table + downloadable dossiers
  - Dashboard     : Priority Mismatch Dashboard (distribution, mismatch types,
                    top contributing signals)
  - Heatmap       : severity-delta heatmap across ticket categories / channels

If a trained classifier is found under MODEL_DIR, full Stage 2 predictions
are used (mismatch probability from the fine-tuned model). If no trained
model is present yet, the app runs in "Stage 1 only" mode, using the fused
pseudo-label (inferred_severity vs assigned priority) directly -- handy for
demoing the UI before training finishes.
"""

import json
import os

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from utils.pseudo_labeling import (
    run_stage1, rule_based_severity, resolution_time_severity, SEVERITY_NAMES,
    extract_email_domain,
)
from utils.dossier_generator import generate_dossier

MODEL_DIR = "models/sia_v1"
# Required columns in the actual dataset
REQUIRED_COLS = ["Ticket_ID", "Ticket_Subject", "Ticket_Description", "Priority_Level",
                 "Ticket_Channel", "Customer_Email", "Issue_Category", "Resolution_Time_Hours"]

st.set_page_config(page_title="Support Integrity Auditor", layout="wide")


# --------------------------------------------------------------------------- #
# Model loading (cached)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading SIA classifier...")
def load_artifacts():
    try:
        import torch
        from utils.feature_extraction import StructuredFeatureEncoder
        from utils.model import load_model

        model, tokenizer = load_model(MODEL_DIR)
        model.eval()

        with open(os.path.join(MODEL_DIR, "feature_encoder.json")) as f:
            struct_encoder = StructuredFeatureEncoder.from_dict(json.load(f))
        with open(os.path.join(MODEL_DIR, "resolution_time_medians.json")) as f:
            res_stats = json.load(f)
        with open(os.path.join(MODEL_DIR, "stage1_config.json")) as f:
            stage1_cfg = json.load(f)

        return {
            "model": model, "tokenizer": tokenizer,
            "struct_encoder": struct_encoder, "res_stats": res_stats,
            "stage1_cfg": stage1_cfg, "ready": True,
        }
    except Exception:
        return {"ready": False}


ARTIFACTS = load_artifacts()


# --------------------------------------------------------------------------- #
# Core scoring
# --------------------------------------------------------------------------- #
def score_dataframe(df):
    """
    Runs Stage 1 (+ Stage 2 if a trained model is available) on `df` and
    returns df enriched with: inferred_severity, severity_delta,
    mismatch_label/mismatch_probability/mismatch_prediction.
    """
    df = df.copy()
    df = extract_email_domain(df)

    if ARTIFACTS["ready"]:
        cfg = ARTIFACTS["stage1_cfg"]
        df = run_stage1(df, threshold=cfg.get("mismatch_threshold", 2),
                         use_llm=False, use_embedding=False)  # heavy signals off in-app
        df["mismatch_probability"] = _classifier_probs(df)
        df["mismatch_prediction"] = (df["mismatch_probability"] >= 0.5).astype(int)
        cat_medians = ARTIFACTS["res_stats"]["category_medians"]
        overall_median = ARTIFACTS["res_stats"]["overall_median"]
    else:
        df = run_stage1(df, threshold=2, use_llm=False, use_embedding=False)
        df["mismatch_prediction"] = df["mismatch_label"]
        # confidence heuristic in Stage-1-only mode, scaled by |delta|
        df["mismatch_probability"] = np.clip(0.5 + 0.15 * df["severity_delta"].abs(), 0.5, 0.97)
        df.loc[df["mismatch_prediction"] == 0, "mismatch_probability"] = \
            1 - df.loc[df["mismatch_prediction"] == 0, "mismatch_probability"]
        _, cat_medians, overall_median = resolution_time_severity(df, return_medians=True)

    return df, cat_medians, overall_median


def _classifier_probs(df):
    import torch
    from utils.model import TicketDataset
    from torch.utils.data import DataLoader

    texts = (df["Ticket_Subject"].astype(str) + ". " + df["Ticket_Description"].astype(str)).tolist()
    struct_features = ARTIFACTS["struct_encoder"].transform(df)
    dummy_labels = np.zeros(len(df), dtype=int)

    ds = TicketDataset(texts, struct_features, dummy_labels, ARTIFACTS["tokenizer"], max_length=256)
    loader = DataLoader(ds, batch_size=16, shuffle=False)

    probs = []
    model = ARTIFACTS["model"]
    with torch.no_grad():
        for batch in loader:
            out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                         struct_features=batch["struct_features"])
            p = torch.softmax(out["logits"], dim=-1)[:, 1]
            probs.extend(p.numpy().tolist())
    return probs


def build_dossiers(df, cat_medians, overall_median):
    dossiers = []
    for _, row in df[df["mismatch_prediction"] == 1].iterrows():
        text = f"{row['Ticket_Subject']}. {row['Ticket_Description']}"
        _, rule_evidence = rule_based_severity(text, return_evidence=True)
        dossiers.append(generate_dossier(
            row, row["inferred_severity"], row["severity_delta"],
            row["mismatch_probability"], rule_evidence, cat_medians, overall_median,
        ))
    return dossiers


# --------------------------------------------------------------------------- #
# UI helpers
# --------------------------------------------------------------------------- #
def render_dossier(dossier):
    badge = "🔴 Hidden Crisis" if dossier["mismatch_type"] == "Hidden Crisis" else "🟡 False Alarm"
    st.markdown(f"### {badge}  —  Ticket {dossier['ticket_id']}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Assigned Priority", dossier["assigned_priority"])
    c2.metric("Inferred Severity", dossier["inferred_severity"])
    c3.metric("Severity Delta", dossier["severity_delta"])
    c4.metric("Confidence", f"{dossier['confidence_score']:.0%}")

    st.markdown("**Feature Evidence**")
    ev_df = pd.DataFrame(dossier["feature_evidence"])
    st.dataframe(ev_df, use_container_width=True, hide_index=True)

    st.markdown(f"**Recommended Action:** {dossier['recommended_action']}")
    with st.expander("Raw dossier JSON"):
        st.json(dossier)


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
st.sidebar.title("🛡️ SIA")
st.sidebar.caption("Support Integrity Auditor")
if ARTIFACTS["ready"]:
    st.sidebar.success("Stage 2 classifier loaded")
else:
    st.sidebar.warning(
        f"No trained model found at `{MODEL_DIR}`.\n\n"
        "Running in **Stage 1 only** mode (pseudo-label severity vs assigned "
        "priority). Run `train_pipeline.py` to enable the fine-tuned classifier."
    )

page = st.sidebar.radio("Navigate", ["Single Ticket", "Batch Upload", "Dashboard", "Severity Delta Heatmap"])


# --------------------------------------------------------------------------- #
# Single Ticket
# --------------------------------------------------------------------------- #
if page == "Single Ticket":
    st.title("Single Ticket Audit")

    with st.form("single_ticket_form"):
        col1, col2 = st.columns(2)
        with col1:
            ticket_id = st.text_input("Ticket ID", value="T-0001")
            subject = st.text_input("Ticket Subject", value="Camera won't turn on")
            priority = st.selectbox("Ticket Priority (assigned)", ["Low", "Medium", "High", "Critical"])
            channel = st.selectbox("Ticket Channel", ["Email", "Chat", "Web Form", "Phone", "Social media"])
        with col2:
            customer_email = st.text_input("Customer Email", value="user@example.com")
            ticket_type = st.selectbox("Ticket Type", ["Technical", "Billing", "Account", "General Inquiry", "Fraud"])
            resolution_time = st.number_input("Time to Resolution (hours)", min_value=0.0, value=24.0, step=1.0)

        description = st.text_area("Ticket Description", height=140,
                                    value="The camera is completely dead and won't turn on. I've already "
                                          "contacted support twice with no response.")
        submitted = st.form_submit_button("Run Audit")

    if submitted:
        # Derive Product Purchased (domain tier) from Customer Email
        email_domain = str(customer_email).split("@", 1)[-1] if "@" in str(customer_email) else ""
        domain_map = {"enterprise.org": "Enterprise", "company.com": "Business", "tech.io": "Tech"}
        product = domain_map.get(email_domain, "Consumer")

        row = pd.DataFrame([{
            "Ticket_ID": ticket_id, "Ticket_Subject": subject, "Ticket_Description": description,
            "Priority_Level": priority, "Ticket_Channel": channel, "Product_Purchased": product,
            "Issue_Category": ticket_type, "Resolution_Time_Hours": resolution_time,
            "Customer_Email": customer_email,
        }])

        # Need at least 2 rows for the structured-feature encoder's domain-tier
        # logic at inference time when no trained encoder is available.
        scored, cat_medians, overall_median = score_dataframe(row)
        r = scored.iloc[0]

        if r["mismatch_prediction"] == 1:
            _, rule_evidence = rule_based_severity(f"{subject}. {description}", return_evidence=True)
            dossier = generate_dossier(r, r["inferred_severity"], r["severity_delta"],
                                        r["mismatch_probability"], rule_evidence, cat_medians, overall_median)
            st.error("**Verdict: PRIORITY MISMATCH DETECTED**")
            render_dossier(dossier)
        else:
            st.success("**Verdict: Consistent** — assigned priority matches inferred severity")
            c1, c2 = st.columns(2)
            c1.metric("Assigned Priority", priority)
            c2.metric("Inferred Severity", SEVERITY_NAMES[int(r["inferred_severity"])])


# --------------------------------------------------------------------------- #
# Batch Upload
# --------------------------------------------------------------------------- #
elif page == "Batch Upload":
    st.title("Batch Ticket Audit")
    st.caption(f"CSV must contain columns: {', '.join(REQUIRED_COLS)}")

    uploaded = st.file_uploader("Upload ticket CSV", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        missing_cols = [c for c in REQUIRED_COLS if c not in df.columns]
        if missing_cols:
            st.error(f"Missing required columns: {missing_cols}")
        else:
            df = extract_email_domain(df)
            df = df.dropna(subset=[c for c in REQUIRED_COLS if c in df.columns]).reset_index(drop=True)
            with st.spinner(f"Auditing {len(df)} tickets..."):
                scored, cat_medians, overall_median = score_dataframe(df)
                dossiers = build_dossiers(scored, cat_medians, overall_median)

            st.session_state["scored_df"] = scored
            st.session_state["dossiers"] = dossiers
            st.session_state["cat_medians"] = cat_medians
            st.session_state["overall_median"] = overall_median

            n_flagged = int(scored["mismatch_prediction"].sum())
            st.success(f"Audited {len(scored)} tickets — {n_flagged} flagged as Priority Mismatch "
                       f"({n_flagged / len(scored):.1%})")

            display_cols = ["Ticket_ID", "Priority_Level", "inferred_severity_label",
                              "severity_delta", "mismatch_probability", "mismatch_prediction"]
            display_cols = [c for c in display_cols if c in scored.columns]
            st.dataframe(scored[display_cols], use_container_width=True, hide_index=True)

            c1, c2 = st.columns(2)
            c1.download_button("Download predictions CSV",
                                scored[display_cols].to_csv(index=False),
                                file_name="sia_predictions.csv", mime="text/csv")
            c2.download_button("Download dossiers JSON",
                                json.dumps(dossiers, indent=2, default=str),
                                file_name="sia_dossiers.json", mime="application/json")

            st.markdown("---")
            st.subheader("Flagged Ticket Dossiers")
            for d in dossiers[:20]:
                with st.expander(f"Ticket {d['ticket_id']} — {d['mismatch_type']}"):
                    render_dossier(d)
            if len(dossiers) > 20:
                st.caption(f"... and {len(dossiers) - 20} more (see downloaded JSON)")


# --------------------------------------------------------------------------- #
# Dashboard
# --------------------------------------------------------------------------- #
elif page == "Dashboard":
    st.title("Priority Mismatch Dashboard")

    if "scored_df" not in st.session_state:
        st.info("Upload a CSV on the **Batch Upload** page first to populate the dashboard.")
    else:
        scored = st.session_state["scored_df"]
        dossiers = st.session_state["dossiers"]

        c1, c2, c3 = st.columns(3)
        c1.metric("Total Tickets", len(scored))
        c2.metric("Flagged Mismatches", int(scored["mismatch_prediction"].sum()))
        c3.metric("Mismatch Rate", f"{scored['mismatch_prediction'].mean():.1%}")

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Mismatches by Assigned Priority")
            dist = scored.groupby("Priority_Level")["mismatch_prediction"].sum().reset_index()
            fig = px.bar(dist, x="Priority_Level", y="mismatch_prediction",
                          labels={"mismatch_prediction": "Flagged Count"})
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Mismatch Types")
            if dossiers:
                types = pd.DataFrame(dossiers)["mismatch_type"].value_counts().reset_index()
                types.columns = ["mismatch_type", "count"]
                fig = px.pie(types, names="mismatch_type", values="count")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.caption("No mismatches flagged.")

        st.subheader("Top Contributing Signals")
        if dossiers:
            contributions = pd.DataFrame(dossiers)["feature_evidence"].explode()
            contrib_types = pd.json_normalize(contributions)["contribution"].value_counts().reset_index()
            contrib_types.columns = ["signal", "count"]
            fig = px.bar(contrib_types, x="signal", y="count")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.caption("No mismatches flagged.")


# --------------------------------------------------------------------------- #
# Severity Delta Heatmap
# --------------------------------------------------------------------------- #
elif page == "Severity Delta Heatmap":
    st.title("Severity Delta Heatmap")
    st.caption("Average (inferred severity − assigned severity) by ticket category and channel. "
               "Positive = under-prioritized on average (Hidden Crises); negative = over-prioritized "
               "(False Alarms).")

    if "scored_df" not in st.session_state:
        st.info("Upload a CSV on the **Batch Upload** page first to populate the heatmap.")
    else:
        scored = st.session_state["scored_df"]
        pivot = scored.pivot_table(index="Issue_Category", columns="Ticket_Channel",
                                    values="severity_delta", aggfunc="mean")
        fig = px.imshow(pivot, text_auto=".2f", color_continuous_scale="RdBu_r",
                        color_continuous_midpoint=0, aspect="auto",
                        labels={"color": "Avg Severity Delta"})
        st.plotly_chart(fig, use_container_width=True)
