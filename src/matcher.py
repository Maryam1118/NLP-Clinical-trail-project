"""TF-IDF + cosine-similarity Nearest Neighbors retrieval, with a hybrid ranking score."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from src.eligibility import evaluate_eligibility
from src.preprocess import (
    clean_text, content_tokens, remove_negated_clauses,
    split_criteria_lines, split_eligibility,
)

W_SIMILARITY = 0.7
W_ELIGIBILITY = 0.3
EXCLUSION_PENALTY = 0.2


def build_trial_document(trial):
    """Combine title (weighted x2), conditions, summary, and inclusion criteria."""
    incl, _ = split_eligibility(trial.get("eligibility_text", ""))
    conditions = " ".join(trial.get("conditions", []))
    parts = [trial.get("title", "")] * 2 + [conditions, trial.get("summary", ""), incl]
    return clean_text(" ".join(parts))


def build_query(patient):
    """Patient condition (weighted x2) plus negation-filtered notes."""
    condition = clean_text(patient.get("condition", ""))
    notes = remove_negated_clauses(clean_text(patient.get("notes", "")))
    return f"{condition} {condition} {notes}".strip()


def exclusion_hits(patient, trial):
    """Flag exclusion lines that strongly overlap the patient's non-negated text.
    This is a crude heuristic for manual review, not a clinical decision."""
    _, excl_text = split_eligibility(trial.get("eligibility_text", ""))
    patient_tokens = content_tokens(build_query(patient))
    hits = []
    for line in split_criteria_lines(excl_text):
        tokens = content_tokens(line)
        if not tokens:
            continue
        overlap = tokens & patient_tokens
        if overlap and len(overlap) / len(tokens) >= 0.5:
            hits.append(line)
    return hits


class TrialMatcher:
    def __init__(self, n_neighbors=50):
        self.n_neighbors = n_neighbors
        self.vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), sublinear_tf=True
        )
        self.nn = None
        self.trials = []

    def fit(self, trials):
        if not trials:
            raise ValueError("No trials to index.")
        self.trials = trials
        matrix = self.vectorizer.fit_transform([build_trial_document(t) for t in trials])
        self.nn = NearestNeighbors(metric="cosine", algorithm="brute").fit(matrix)
        return self

    def similarities(self, patient):
        """Return {trial_index: cosine similarity} for the nearest trials."""
        query = self.vectorizer.transform([build_query(patient)])
        k = min(self.n_neighbors, len(self.trials))
        distances, indices = self.nn.kneighbors(query, n_neighbors=k)
        return {int(i): float(1 - d) for i, d in zip(indices[0], distances[0])}


def rank_trials(matcher, patient, top_k=10):
    """Combine similarity, eligibility, and exclusion flags into a final score."""
    results = []
    for idx, sim in matcher.similarities(patient).items():
        trial = matcher.trials[idx]
        elig = evaluate_eligibility(patient, trial)
        hits = exclusion_hits(patient, trial)
        penalty = EXCLUSION_PENALTY if hits else 0.0
        final = W_SIMILARITY * sim + W_ELIGIBILITY * elig["score"] - penalty
        results.append({
            "nct_id": trial.get("nct_id"),
            "title": trial.get("title"),
            "status": trial.get("status"),
            "conditions": trial.get("conditions", []),
            "url": trial.get("url"),
            "similarity": round(sim, 3),
            "age_status": elig["age"],
            "sex_status": elig["sex"],
            "eligibility_score": round(elig["score"], 3),
            "exclusion_flags": hits,
            "final_score": round(max(0.0, min(1.0, final)), 3),
        })
    results.sort(key=lambda r: r["final_score"], reverse=True)
    return results[:top_k]
