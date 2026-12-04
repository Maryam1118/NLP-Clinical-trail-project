"""Rule-based age and sex eligibility checks. Each check returns met, not met, or unknown."""
from src.preprocess import parse_age_years

STATUS_SCORE = {"met": 1.0, "unknown": 0.5, "not met": 0.0}


def check_age(age, min_age, max_age):
    if age is None:
        return "unknown"
    lo, hi = parse_age_years(min_age), parse_age_years(max_age)
    if lo is None and hi is None:
        return "unknown"
    if lo is not None and age < lo:
        return "not met"
    if hi is not None and age > hi:
        return "not met"
    return "met"


def check_sex(patient_sex, trial_sex):
    trial_sex = (trial_sex or "ALL").upper()
    if trial_sex == "ALL":
        return "met"
    patient_sex = (patient_sex or "").upper()
    if patient_sex not in ("FEMALE", "MALE"):
        return "unknown"
    return "met" if patient_sex == trial_sex else "not met"


def evaluate_eligibility(patient, trial):
    """Return age/sex statuses and an eligibility score in [0, 1]."""
    age_status = check_age(patient.get("age"), trial.get("min_age"), trial.get("max_age"))
    sex_status = check_sex(patient.get("sex"), trial.get("sex"))
    statuses = [age_status, sex_status]
    if "not met" in statuses:
        score = 0.0
    else:
        score = sum(STATUS_SCORE[s] for s in statuses) / len(statuses)
    return {"age": age_status, "sex": sex_status, "score": score}
