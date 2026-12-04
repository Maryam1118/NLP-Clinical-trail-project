"""Clinical Trial Matcher - Streamlit dashboard."""
import os

import pandas as pd
import requests
import streamlit as st

from src.api_client import fetch_studies, flatten_study
from src.matcher import TrialMatcher, rank_trials

st.set_page_config(page_title="Clinical Trial Matcher", layout="wide")
st.title("Clinical Trial Matcher")
st.warning(
    "Educational research prototype. It does not replace clinical judgment. "
    "Enter synthetic or de-identified data only."
)


@st.cache_data(ttl=3600, show_spinner=False)
def load_trials(condition, status, page_size):
    return [flatten_study(s) for s in fetch_studies(condition, status=status, page_size=page_size)]


with st.sidebar:
    st.header("Patient profile")
    with st.form("patient_form"):
        condition = st.text_input("Condition", placeholder="e.g. type 2 diabetes")
        age = st.number_input("Age (years)", min_value=0, max_value=120, value=45)
        sex = st.selectbox("Sex", ["Female", "Male", "Other / prefer not to say"])
        notes = st.text_area(
            "Clinical notes (synthetic)",
            placeholder="e.g. Metformin treated. No history of heart failure.",
        )
        status = st.selectbox("Trial status", ["RECRUITING", "NOT_YET_RECRUITING"])
        page_size = st.slider("Trials to fetch", 10, 100, 50, step=10)
        top_k = st.slider("Top matches to show", 3, 20, 10)
        submitted = st.form_submit_button("Find trials")

tab_match, tab_eval = st.tabs(["Match trials", "Evaluation"])

# ---------------- Evaluation tab ----------------
with tab_eval:
    st.subheader("System vs keyword baseline")
    if not os.path.exists("results/metrics.csv"):
        st.info("Run `python build_eval.py` first to generate the evaluation results.")
    else:
        metrics = pd.read_csv("results/metrics.csv").set_index("method")
        per_patient = pd.read_csv("results/per_patient.csv")
        n_patients = per_patient["patient_id"].nunique()
        st.caption(
            f"{n_patients} synthetic patients, top-5 results each. "
            "Labels are rule-based (condition match plus age and sex not excluded), "
            "not expert-reviewed."
        )
        cols = st.columns(2)
        for col, method in zip(cols, ["System", "Keyword baseline"]):
            if method in metrics.index:
                col.markdown(f"**{method}**")
                col.metric("Precision@5", f"{metrics.loc[method, 'precision_at_5']:.1%}")
                col.metric("Recall@5", f"{metrics.loc[method, 'recall_at_5']:.1%}")
                col.metric("F1@5", f"{metrics.loc[method, 'f1_at_5']:.1%}")
        st.dataframe(metrics)
        st.bar_chart(metrics[["precision_at_5", "recall_at_5", "f1_at_5"]])
        st.warning(
            "The system's advantage is inflated: the gold labels use the same age and "
            "sex rules as the system. Do not read the precision as real clinical accuracy."
        )
        st.info(
            "Recall@5 is low by design: each patient has many relevant trials, "
            "and only the top 5 are counted."
        )
        with st.expander("Per-patient results"):
            st.dataframe(per_patient)

# ---------------- Matching tab ----------------
with tab_match:
    if not submitted:
        st.info("Fill in the patient profile in the sidebar and click Find trials.")
    else:
        if not condition.strip():
            st.error("Please enter a condition.")
            st.stop()
        try:
            with st.spinner("Fetching trials from ClinicalTrials.gov..."):
                trials = load_trials(condition.strip(), status, page_size)
        except requests.RequestException:
            st.error("Could not reach ClinicalTrials.gov. Please try again later.")
            st.stop()
        if not trials:
            st.info("No trials found for this condition and status.")
            st.stop()

        patient = {
            "condition": condition.strip(),
            "age": age,
            "sex": sex.upper() if sex in ("Female", "Male") else None,
            "notes": notes,
        }
        matcher = TrialMatcher().fit(trials)
        results = rank_trials(matcher, patient, top_k=top_k)

        st.subheader(f"Top {len(results)} matches out of {len(trials)} fetched trials")
        table = pd.DataFrame([{
            "NCT ID": r["nct_id"],
            "Title": r["title"],
            "Match score": r["final_score"],
            "Similarity": r["similarity"],
            "Age": r["age_status"],
            "Sex": r["sex_status"],
            "Exclusion flags": len(r["exclusion_flags"]),
        } for r in results])
        st.dataframe(table)
        st.download_button("Download results (CSV)", table.to_csv(index=False), "matches.csv")

        for r in results:
            with st.expander(f"{r['nct_id']} | score {r['final_score']} | {r['title']}"):
                st.write(f"**Status:** {r['status']}")
                st.write(f"**Conditions:** {', '.join(r['conditions']) or 'N/A'}")
                st.write(
                    f"**Score breakdown:** similarity {r['similarity']} (weight 0.7), "
                    f"eligibility {r['eligibility_score']} (weight 0.3), "
                    f"exclusion penalty {0.2 if r['exclusion_flags'] else 0}"
                )
                st.write(f"**Age check:** {r['age_status']} | **Sex check:** {r['sex_status']}")
                if r["exclusion_flags"]:
                    st.warning("Possible exclusion, review manually:")
                    for line in r["exclusion_flags"]:
                        st.write(f"- {line}")
                if r["url"]:
                    st.link_button("View on ClinicalTrials.gov", r["url"])
