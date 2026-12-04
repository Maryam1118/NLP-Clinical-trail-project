"""Build labels, predictions and metrics for the system and a keyword baseline."""
import json
import os
import re

import pandas as pd

from src.api_client import fetch_studies, flatten_study
from src.eligibility import evaluate_eligibility
from src.matcher import TrialMatcher, build_trial_document, rank_trials
from src.preprocess import clean_text, content_tokens

K = 5
os.makedirs("results", exist_ok=True)
os.makedirs("data", exist_ok=True)


def load_trials(condition):
    slug = re.sub(r"\W+", "_", condition.lower())
    path = f"data/trials_{slug}.json"
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    trials = [flatten_study(s) for s in fetch_studies(condition, page_size=50)]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(trials, f)
    return trials


def is_relevant(patient, trial):
    """Rule-based gold label: condition matches AND age and sex are not excluded."""
    want = content_tokens(patient["condition"])
    have = content_tokens(" ".join(trial["conditions"]) + " " + trial["title"])
    if not want or len(want & have) / len(want) < 0.5:
        return 0
    elig = evaluate_eligibility(patient, trial)
    return int(elig["age"] != "not met" and elig["sex"] != "not met")


def baseline_rank(patient, trials):
    """Keyword overlap only: no age, sex, negation or exclusion logic."""
    q = content_tokens(patient["condition"] + " " + patient["notes"])
    scored = [(len(q & content_tokens(build_trial_document(t))), t["nct_id"]) for t in trials]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [n for _, n in scored]


def score(ranked_ids, gold):
    top = ranked_ids[:K]
    hits = len(set(top) & gold)
    p, r = hits / K, hits / len(gold)
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1


patients = pd.read_csv("data/patients.csv")
label_rows, pred_rows, per_patient = [], [], []

for _, row in patients.iterrows():
    patient = {"condition": row.condition, "age": int(row.age),
               "sex": row.sex, "notes": row.notes}
    trials = load_trials(patient["condition"])
    gold = set()
    for t in trials:
        rel = is_relevant(patient, t)
        label_rows.append({"patient_id": row.patient_id, "nct_id": t["nct_id"], "relevant": rel})
        if rel:
            gold.add(t["nct_id"])
    if not gold:
        print(f"Skipping {row.patient_id}: no relevant trials")
        continue

    matcher = TrialMatcher().fit(trials)
    system_ids = [r["nct_id"] for r in rank_trials(matcher, patient, top_k=len(trials))]
    base_ids = baseline_rank(patient, trials)

    for method, ids in (("System", system_ids), ("Keyword baseline", base_ids)):
        for rank, nid in enumerate(ids, 1):
            pred_rows.append({"patient_id": row.patient_id, "method": method,
                              "nct_id": nid, "rank": rank})
        p, r, f1 = score(ids, gold)
        per_patient.append({"patient_id": row.patient_id, "method": method,
                            "precision_at_5": p, "recall_at_5": r, "f1_at_5": f1,
                            "n_relevant": len(gold)})

pd.DataFrame(label_rows).to_csv("data/labels.csv", index=False)
pd.DataFrame(pred_rows).to_csv("results/predictions.csv", index=False)
pp = pd.DataFrame(per_patient)
pp.to_csv("results/per_patient.csv", index=False)
metrics = pp.groupby("method")[["precision_at_5", "recall_at_5", "f1_at_5"]].mean().round(3)
metrics.to_csv("results/metrics.csv")
print(metrics)
