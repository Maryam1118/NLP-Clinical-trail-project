"""ClinicalTrials.gov API v2 client."""
import requests

BASE_URL = "https://clinicaltrials.gov/api/v2/studies"
FIELDS = "|".join([
    "NCTId", "BriefTitle", "OverallStatus", "Condition", "BriefSummary",
    "EligibilityCriteria", "MinimumAge", "MaximumAge", "Sex", "HealthyVolunteers",
])


def fetch_studies(condition, status="RECRUITING", page_size=50, timeout=20):
    """Fetch up to `page_size` studies for a condition, following pagination tokens."""
    studies, token = [], None
    while len(studies) < page_size:
        params = {
            "query.cond": condition,
            "filter.overallStatus": status,
            "pageSize": min(100, page_size - len(studies)),
            "fields": FIELDS,
            "format": "json",
        }
        if token:
            params["pageToken"] = token
        resp = requests.get(BASE_URL, params=params, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        studies.extend(data.get("studies", []))
        token = data.get("nextPageToken")
        if not token:
            break
    return studies[:page_size]


def flatten_study(study):
    """Convert the nested API v2 record into a flat dict used by the matcher."""
    ps = study.get("protocolSection", {})
    ident = ps.get("identificationModule", {})
    status = ps.get("statusModule", {})
    cond = ps.get("conditionsModule", {})
    desc = ps.get("descriptionModule", {})
    elig = ps.get("eligibilityModule", {})
    nct_id = ident.get("nctId", "")
    return {
        "nct_id": nct_id,
        "title": ident.get("briefTitle", ""),
        "status": status.get("overallStatus", ""),
        "conditions": cond.get("conditions", []),
        "summary": desc.get("briefSummary", ""),
        "eligibility_text": elig.get("eligibilityCriteria", ""),
        "min_age": elig.get("minimumAge", ""),
        "max_age": elig.get("maximumAge", ""),
        "sex": elig.get("sex", "ALL"),
        "healthy_volunteers": elig.get("healthyVolunteers"),
        "url": f"https://clinicaltrials.gov/study/{nct_id}" if nct_id else "",
    }
