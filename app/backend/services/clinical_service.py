"""Patients, visits and assessments on the clinical node (FR-04 to FR-13, FR-21, FR-22).

An assessment runs entirely on this node against the locally activated model
version (FR-04): the record is preprocessed with the parameters frozen in the
artefact, the model gives a probability, and SHAP explains it. If the
explanation cannot be produced, or does not add up, the result is withheld
(FR-10).
"""

import html
import json
import os
import time
from datetime import date, datetime, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from backend.core import audit
from backend.core.config import settings
from backend.core.database import get_connection
from ml.data.cohort import FEATURE_BY_NAME, FEATURES
from ml.data.preprocessing import MissingDataError
from ml.explainability.shapley import plain_language_summary, rank_contributions, shapley_values
from ml.model_registry import TASKS, KeyUnavailableError, LoadedModel, ModelRegistry, RegistryError

# Values recorded per visit; sex and education live on the patient, age is derived.
VISIT_FIELDS = [f.name for f in FEATURES if f.name not in ("age", "sex", "education_years")]

ADVISORY = (
    "Research prototype. This estimate supports, and does not replace, clinical judgement. "
    "It is not a diagnosis and must not be disclosed to the patient without a clinician. "
    "SHAP values describe what the model weighted, not medical causation."
)


class NotFound(Exception):
    pass


class AssessmentUnavailable(Exception):
    """No result can be given: no active model, too much missing data, or no explanation."""


# Plain names for the stage codes stored with each visit (CN / MCI / AD).
STAGE_NAMES = {"CN": "Normal cognition", "MCI": "Mild cognitive impairment", "AD": "Alzheimer's dementia"}
NO_RISK_FOR_AD = "No progression risk is given: the most likely current stage is Alzheimer's dementia."

def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def registry() -> ModelRegistry:
    return ModelRegistry(os.path.join(settings.DATA_DIR, "registry"))


_model_cache: Dict[str, LoadedModel] = {}


def load_model(entry: dict) -> LoadedModel:
    """Load (and verify) an artefact once; cached by content hash."""
    if entry["sha256"] not in _model_cache:
        _model_cache[entry["sha256"]] = registry().load(entry["version_id"])
    return _model_cache[entry["sha256"]]


def rollback_model(task: str, actor: str, reason: str, role: str = "system") -> Optional[dict]:
    """Withdraw the active version of `task` and restore the one before it (FR-25), through the federation's
    lifecycle service so it is audited like any rollback. Returns the restored entry, or None."""
    from backend.services import lifecycle_service

    return lifecycle_service.rollback(task, {"username": actor, "role": role}, reason)


def validate_values(values: Dict[str, Optional[float]]) -> Dict[str, Optional[float]]:
    """Keep only known visit fields; check each against its range (FR-06)."""
    clean = {}
    for name in VISIT_FIELDS:
        value = values.get(name)
        if value is None or value == "":
            clean[name] = None
            continue
        value = float(value)
        feature = FEATURE_BY_NAME[name]
        if not feature.low <= value <= feature.high:
            raise ValueError(f"{feature.label} must be between {feature.low:g} and {feature.high:g} ({feature.unit})")
        clean[name] = value
    return clean


# --- patients and visits -----------------------------------------------------------------

def list_patients(search: str = "") -> List[dict]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT p.*, COUNT(DISTINCT v.id) AS visit_count, MAX(v.visit_date) AS last_visit,
                   (SELECT json_extract(result_json, '$.results.staging.category') FROM assessments
                    WHERE patient_id = p.id ORDER BY created_at DESC, id DESC LIMIT 1) AS stage,
                   (SELECT MAX(created_at) FROM assessments WHERE patient_id = p.id) AS last_assessed
            FROM patients p LEFT JOIN visits v ON v.patient_id = p.id
            WHERE p.patient_code LIKE ? OR p.full_name LIKE ?
            GROUP BY p.id ORDER BY last_visit DESC
            """,
            (f"%{search.strip()}%", f"%{search.strip()}%"),
        ).fetchall()
    return [dict(r) for r in rows]


def create_patient(data: dict, user: dict) -> dict:
    with get_connection() as conn:
        if conn.execute("SELECT 1 FROM patients WHERE patient_code = ?", (data["patient_code"],)).fetchone():
            raise ValueError(f"Patient {data['patient_code']} already exists")
        cur = conn.execute(
            "INSERT INTO patients (patient_code, full_name, sex, birth_year, education_years, consent_ai, consent_training, created_at, created_by) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (data["patient_code"], data["full_name"].strip(), data["sex"], data["birth_year"], data["education_years"],
             1, 1, _now(), user["username"]),  # AI assessment and local training are part of care at this node, not options
        )
        patient_id = cur.lastrowid
    audit.record(user["username"], "patient_created", f"patient:{patient_id}")
    return get_patient(patient_id, user, log_access=False)


def _visit_row(row) -> dict:
    visit = dict(row)
    visit["values"] = json.loads(visit.pop("values_json"))
    visit["vitals"] = json.loads(visit.pop("vitals_json", None) or "{}")
    visit["provenance"] = json.loads(visit.pop("provenance_json", None) or "{}")
    return visit


def get_patient(patient_id: int, user: dict, log_access: bool = True) -> dict:
    with get_connection() as conn:
        patient = conn.execute("SELECT * FROM patients WHERE id = ?", (patient_id,)).fetchone()
        if patient is None:
            raise NotFound(f"Patient {patient_id} not found")
        visits = conn.execute("SELECT * FROM visits WHERE patient_id = ? ORDER BY visit_date", (patient_id,)).fetchall()
        assessments = conn.execute(
            "SELECT id, visit_id, created_at, created_by, result_json, feedback, feedback_note, feedback_by, feedback_at "
            "FROM assessments WHERE patient_id = ? ORDER BY created_at DESC, id DESC", (patient_id,)
        ).fetchall()
    if log_access:
        audit.record(user["username"], "patient_viewed", f"patient:{patient_id}")
    result = dict(patient)
    result["visits"] = [_visit_row(v) for v in visits]
    result["assessments"] = [_assessment_row(a) for a in assessments]
    result["alerts"] = progress_alerts(result["visits"], result["assessments"])
    return result


STAGE_ORDER = {"CN": 0, "MCI": 1, "AD": 2}
RISK_RISE, MMSE_DECLINE_PER_YEAR = 0.10, 3.0


def progress_alerts(visits: List[dict], assessments: List[dict]) -> List[dict]:
    """Signs that the patient is getting worse between consecutive visits, newest first: the estimated stage
    moves towards dementia, the 24-month risk rises by RISK_RISE or more, or MMSE falls by MMSE_DECLINE_PER_YEAR
    points a year or more."""
    latest = {}
    for a in assessments:  # newest first: keep each visit's latest assessment
        latest.setdefault(a["visit_id"], a["result"]["results"])
    alerts = []
    for prev, cur in zip(visits, visits[1:]):
        years = max((date.fromisoformat(cur["visit_date"]) - date.fromisoformat(prev["visit_date"])).days / 365.25, 0.25)
        found = []
        before, now = latest.get(prev["id"], {}), latest.get(cur["id"], {})
        s0, s1 = before.get("staging", {}).get("category"), now.get("staging", {}).get("category")
        if s0 in STAGE_ORDER and s1 in STAGE_ORDER and STAGE_ORDER[s1] > STAGE_ORDER[s0]:
            found.append(f"Estimated stage moved from {STAGE_NAMES[s0].lower()} to {STAGE_NAMES[s1].lower()}")
        r0, r1 = before.get("progression", {}).get("risk"), now.get("progression", {}).get("risk")
        if r0 is not None and r1 is not None and r1 - r0 >= RISK_RISE:
            found.append(f"24-month risk rose from {r0:.0%} to {r1:.0%}")
        m0, m1 = prev["values"].get("mmse"), cur["values"].get("mmse")
        if m0 is not None and m1 is not None and (m0 - m1) / years >= MMSE_DECLINE_PER_YEAR:
            found.append(f"MMSE fell from {m0:g} to {m1:g} ({(m0 - m1) / years:.1f} points a year)")
        alerts += [{"visit_id": cur["id"], "visit_date": cur["visit_date"], "message": m} for m in found]
    return alerts[::-1]


def add_visit(patient_id: int, visit_date: str, values: dict, user: dict, vitals: Optional[dict] = None,
              provenance: Optional[dict] = None) -> dict:
    """`vitals` and `provenance` (where and when each value was measured) come with results imported from the
    hospital (hospital_service.import_latest)."""
    clean = validate_values(values)
    with get_connection() as conn:
        if conn.execute("SELECT 1 FROM patients WHERE id = ?", (patient_id,)).fetchone() is None:
            raise NotFound(f"Patient {patient_id} not found")
        cur = conn.execute(
            "INSERT INTO visits (patient_id, visit_date, values_json, created_at, created_by, vitals_json, provenance_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (patient_id, visit_date, json.dumps(clean), _now(), user["username"],
             json.dumps(vitals) if vitals else None, json.dumps(provenance) if provenance else None),
        )
        visit_id = cur.lastrowid
    audit.record(user["username"], "visit_created", f"visit:{visit_id}", patient_id=patient_id)
    return get_visit(visit_id)


def update_visit(visit_id: int, values: dict, user: dict) -> dict:
    """Correct a visit's values. Earlier assessments keep the inputs they were computed from."""
    clean = validate_values(values)
    with get_connection() as conn:
        cur = conn.execute(
            "UPDATE visits SET values_json = ?, updated_at = ? WHERE id = ?",
            (json.dumps(clean), _now(), visit_id),
        )
        if cur.rowcount == 0:
            raise NotFound(f"Visit {visit_id} not found")
    audit.record(user["username"], "visit_updated", f"visit:{visit_id}")
    return get_visit(visit_id)


def get_visit(visit_id: int) -> dict:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM visits WHERE id = ?", (visit_id,)).fetchone()
    if row is None:
        raise NotFound(f"Visit {visit_id} not found")
    return _visit_row(row)


# --- assessment -------------------------------------------------------------------------

def _record_for(patient: dict, visit: dict, values: dict) -> dict:
    visit_year = date.fromisoformat(visit["visit_date"]).year
    return {
        **{name: values.get(name) for name in VISIT_FIELDS},
        "age": float(visit_year - patient["birth_year"]),
        "sex": float(patient["sex"]),
        "education_years": float(patient["education_years"]),
    }


def _explain(model: LoadedModel, record: dict, output: Optional[str] = None) -> dict:
    """One result with its SHAP explanation. `output` (progression / staging) picks the unified network's head;
    a single-task model answers its own task."""
    output = output or model.task
    missing = model.preprocessor.check_record(record)
    x, _ = model.preprocessor.transform(pd.DataFrame([record]), settings.NODE_SITE_ID)
    if output == "progression" and model.task == "unified":
        # P(dementia within 24 months) from the risk head; one column so SHAP explains exactly that number
        def predict(rows):
            p24 = model.predict_risk(rows)[:, 1]
            return np.column_stack([1 - p24, p24])
    else:
        predict = model.predict
    probs = predict(x)[0]
    risk_12m = float(model.predict_risk(x)[0, 0]) if output == "progression" and model.task == "unified" else None
    class_names = TASKS[output]["classes"] if model.task == "unified" else model.class_names

    if output == "progression":
        target = 1
        risk = float(probs[1])
        elevated = risk >= model.threshold
        # Distance of the estimate from the operating threshold: 0 on the threshold, 1 at 0% or 100%.
        t = model.threshold
        confidence = (risk - t) / (1 - t) if elevated else (t - risk) / t
        headline = ("Higher risk of progressing to Alzheimer's dementia within 24 months" if elevated
                    else "Lower risk of progressing to Alzheimer's dementia within 24 months")
        category = "elevated" if elevated else "lower"
    else:
        target = int(np.argmax(probs))
        confidence = float(probs[target])
        risk = None
        category = class_names[target]
        headline = f"Current stage estimate: {STAGE_NAMES[category].lower()}"

    groups = [model.preprocessor.input_columns(name) for name in model.preprocessor.features]
    try:
        values = shapley_values(lambda rows: predict(rows)[:, target], x[0], model.reference, groups)
        baseline = float(predict(model.reference[None, :])[0, target])
        if not np.all(np.isfinite(values)) or abs(values.sum() - (probs[target] - baseline)) > 1e-4:
            raise ValueError("contributions do not add up to the prediction")
    except Exception as exc:
        raise AssessmentUnavailable(f"Assessment withheld: the explanation could not be produced ({exc}).") from exc

    contributions = rank_contributions(model.preprocessor.features, values, record)
    threshold = model.threshold if output == "progression" else None
    return {
        "task": output,
        "model_task": model.task,
        "task_title": TASKS[output]["title"],
        "model_version": model.version_id,
        "model_sha256": model.entry["sha256"],
        "headline": headline,
        "category": category,
        "risk": risk,
        "risk_12m": None if risk_12m is None else round(risk_12m, 4),
        "decision_threshold": threshold,
        "confidence": round(float(confidence), 4),
        "probabilities": {name: round(float(p), 4) for name, p in zip(class_names, probs)},
        "baseline": round(baseline, 4),
        "contributions": contributions,
        "summary": plain_language_summary(headline, risk, threshold, contributions),
        "missing": [FEATURE_BY_NAME[n].label for n in missing],
    }


def run_assessment(visit_id: int, user: dict, override_values: Optional[dict] = None, store: bool = True) -> dict:
    """Assess a visit. With override_values and store=False this is a what-if query (FR-22)."""
    started = time.perf_counter()
    visit = get_visit(visit_id)
    with get_connection() as conn:
        patient = dict(conn.execute("SELECT * FROM patients WHERE id = ?", (visit["patient_id"],)).fetchone())

    values = validate_values(override_values) if override_values is not None else visit["values"]
    record = _record_for(patient, visit, values)
    reg = registry()
    results, notes = {}, []
    # Staging first: the estimated stage decides whether a progression risk is meaningful. The clinician
    # records measurements only, never a diagnosis.
    # The unified network answers both questions in one model; without it the two single-task models are used.
    tasks = ("unified",) if reg.active("unified") is not None else ("staging", "progression")
    for task in tasks:
        entry = reg.active(task)
        if entry is None:
            title = TASKS[task]["title"]
            notes.append(f"No active model on this node for {title[0].lower()}{title[1:]}.")
            continue
        if task == "progression" and results.get("staging", {}).get("category") == "AD":
            notes.append(NO_RISK_FOR_AD)
            continue
        try:
            model = load_model(entry)
        except KeyUnavailableError as exc:  # this node cannot check signatures: a setup problem, not a faulty model
            audit.record(f"agent-{settings.NODE_SITE_ID}", "model_verification_unavailable", entry["version_id"],
                         role="SITE_AGENT", hospital_id=settings.NODE_SITE_ID, reason=str(exc))
            notes.append(f"The active {task} model could not be verified on this node (federation key unavailable); "
                         "no result is given until the administrator restores the key.")
            continue
        except RegistryError as exc:  # the active artefact is missing, revoked or fails its integrity check
            from backend.services.consortium_service import consortium

            if not consortium.hospital_state(settings.NODE_SITE_ID)["automation_enabled"]:
                audit.record(f"agent-{settings.NODE_SITE_ID}", "automatic_rollback_paused", entry["version_id"],
                             role="SITE_AGENT", hospital_id=settings.NODE_SITE_ID, reason=str(exc))
                notes.append(f"The active {task} model could not be loaded and automatic rollback is paused at this "
                             "hospital; the hospital administrator has been notified.")
                continue
            restored = rollback_model(task, f"agent-{settings.NODE_SITE_ID}", f"Active version could not be loaded: {exc}",
                                      role="SITE_AGENT")
            if restored is None:
                notes.append(f"The active {task} model failed to load and was withdrawn; no earlier version is available.")
                continue
            model = load_model(restored)
        for output in (("staging", "progression") if task == "unified" else (task,)):
            stage = results.get("staging", {}).get("category")
            if output == "progression" and stage == "AD":
                notes.append(NO_RISK_FOR_AD)
                continue
            if output == "progression" and stage == "CN":
                notes.append("The most likely current stage is cognitively normal; the risk model was trained on "
                             "patients with mild cognitive impairment, so its risk is indicative only.")
            try:
                results[output] = _explain(model, record, output)
            except MissingDataError as exc:
                raise AssessmentUnavailable(f"Assessment refused: {exc}.") from exc
    if not results:
        raise AssessmentUnavailable(" ".join(notes) or "No model is active on this node.")

    result = {"results": results, "notes": notes, "latency_ms": round((time.perf_counter() - started) * 1000, 1),
              "advisory": ADVISORY}
    if not store:
        result["what_if"] = True
        return result

    with get_connection() as conn:
        cur = conn.execute(
            "INSERT INTO assessments (visit_id, patient_id, created_at, created_by, inputs_json, result_json) VALUES (?, ?, ?, ?, ?, ?)",
            (visit_id, patient["id"], _now(), user["username"], json.dumps(record), json.dumps(result)),
        )
        assessment_id = cur.lastrowid
    audit.record(user["username"], "assessment_created", f"assessment:{assessment_id}",
                 patient_id=patient["id"], models=[r["model_version"] for r in results.values()])
    return get_assessment(assessment_id)


def _assessment_row(row) -> dict:
    item = dict(row)
    item["result"] = json.loads(item.pop("result_json"))
    if "inputs_json" in item:
        item["inputs"] = json.loads(item.pop("inputs_json"))
    return item


def get_assessment(assessment_id: int) -> dict:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM assessments WHERE id = ?", (assessment_id,)).fetchone()
    if row is None:
        raise NotFound(f"Assessment {assessment_id} not found")
    return _assessment_row(row)


def record_feedback(assessment_id: int, feedback: str, note: str, user: dict) -> dict:
    with get_connection() as conn:
        cur = conn.execute(
            "UPDATE assessments SET feedback = ?, feedback_note = ?, feedback_by = ?, feedback_at = ? WHERE id = ?",
            (feedback, note or None, user["username"], _now(), assessment_id),
        )
        if cur.rowcount == 0:
            raise NotFound(f"Assessment {assessment_id} not found")
    audit.record(user["username"], "assessment_feedback", f"assessment:{assessment_id}", feedback=feedback)
    return get_assessment(assessment_id)


def list_assessments(pending: bool = False, limit: int = 200) -> List[dict]:
    """Newest assessments with their patient and headline result (no inputs, no SHAP), for lists."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT a.id, a.patient_id, a.visit_id, a.created_at, a.created_by, a.result_json, a.feedback, a.feedback_by, "
            "p.patient_code, p.full_name, p.sex, p.birth_year, p.education_years FROM assessments a JOIN patients p ON p.id = a.patient_id "
            f"{'WHERE a.feedback IS NULL' if pending else ''} ORDER BY a.created_at DESC, a.id DESC LIMIT ?", (limit,)
        ).fetchall()
    items = []
    for row in rows:
        item = dict(row)
        results = json.loads(item.pop("result_json"))["results"]
        main = results.get("progression") or results.get("staging") or {}
        item.update(task=main.get("task"), risk=main.get("risk"), category=main.get("category"),
                    headline=main.get("headline"), model_version=main.get("model_version"))
        items.append(item)
    return items


def assessment_counts() -> dict:
    with get_connection() as conn:
        today = conn.execute("SELECT COUNT(*) FROM assessments WHERE date(created_at, 'localtime') = date('now', 'localtime')").fetchone()[0]
        pending = conn.execute("SELECT COUNT(*) FROM assessments WHERE feedback IS NULL").fetchone()[0]
    return {"today": today, "pending_review": pending}


def feedback_summary() -> dict:
    with get_connection() as conn:
        rows = conn.execute("SELECT feedback, COUNT(*) AS n FROM assessments GROUP BY feedback").fetchall()
    counts = {r["feedback"] or "none": r["n"] for r in rows}
    rated = sum(v for k, v in counts.items() if k != "none")
    return {"counts": counts, "agreement_rate": (counts.get("agree", 0) / rated) if rated else None}


# --- report export (FR-13) ------------------------------------------------------------------

def render_report(assessment_id: int, user: dict) -> str:
    assessment = get_assessment(assessment_id)
    with get_connection() as conn:
        patient = conn.execute("SELECT * FROM patients WHERE id = ?", (assessment["patient_id"],)).fetchone()
        visit = conn.execute("SELECT * FROM visits WHERE id = ?", (assessment["visit_id"],)).fetchone()
    audit.record(user["username"], "report_exported", f"assessment:{assessment_id}")
    e = html.escape
    inputs = assessment["inputs"]

    sections = []
    for res in assessment["result"]["results"].values():
        rows = "".join(
            f"<tr><td>{e(c['label'])}</td><td>{e(c['display_value'])}</td><td class='num'>{c['contribution']:+.3f}</td></tr>"
            for c in res["contributions"]
        )
        risk = ""
        if res["risk"] is not None:
            side = "above" if res["risk"] >= res["decision_threshold"] else "below"
            risk = (f"<p><b>Estimated probability of progression within 24 months:</b> {res['risk']:.0%} "
                    f"({side} the model's decision threshold of {res['decision_threshold']:.0%})</p>")
            if res.get("risk_12m") is not None:
                risk += f"<p><b>Estimated probability of progression within 12 months:</b> {res['risk_12m']:.0%}</p>"
        if res["task"] == "staging":
            risk = ("<p><b>Estimated stage:</b> " + " &middot; ".join(
                f"{e(STAGE_NAMES[k])} {p:.0%}" for k, p in res["probabilities"].items()) + "</p>")
        total = len(res["contributions"])
        sections.append(f"""
        <h2>{e(res['task_title'])}</h2>
        <p class="headline">{e(res['headline'])}</p>
        {risk}
        <p><b>Model:</b> {e(res['model_version'])} <span class="muted">(sha256 {e(res['model_sha256'][:16])}...)</span>
           &nbsp; <b>Assessed:</b> {e(assessment['created_at'])}
           &nbsp; <b>Data completeness:</b> {total - len(res['missing'])} / {total} variables available</p>
        <p>{e(res['summary'])}</p>
        <table><tr><th>Input</th><th>Value</th><th>Contribution to the estimate (SHAP)</th></tr>{rows}</table>
        <p class="muted">Not measured: {e(', '.join(res['missing']) or 'none')}. The contribution of a missing input reflects how
           the model handles missing inputs, not a clinical finding. Contributions describe model behaviour and do not establish
           that a factor caused or prevented disease progression.</p>""")

    measured = "".join(
        f"<tr><td>{e(FEATURE_BY_NAME[n].label)}</td><td>{'' if inputs.get(n) is None else e(f'{inputs[n]:g}')}</td><td>{e(FEATURE_BY_NAME[n].unit)}</td></tr>"
        for n in [f.name for f in FEATURES]
    )
    feedback = assessment["feedback"] or "not recorded"
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>FedXAI assessment {assessment_id}</title>
<style>
 body {{ font-family: Arial, sans-serif; color: #1f2933; max-width: 820px; margin: 24px auto; font-size: 14px; }}
 h1 {{ font-size: 20px; margin-bottom: 4px; }} h2 {{ font-size: 16px; margin-top: 24px; }}
 table {{ border-collapse: collapse; width: 100%; }} td, th {{ border-bottom: 1px solid #d9dee3; padding: 4px 6px; text-align: left; }}
 .num {{ text-align: right; font-family: monospace; }} .muted {{ color: #6b7785; font-size: 12px; }}
 .headline {{ font-size: 16px; font-weight: bold; }} .advisory {{ border: 1px solid #c9a227; padding: 8px; background: #fff8e1; }}
</style></head><body>
<h1>FedXAI assessment report</h1>
<p class="muted">Assessment #{assessment_id} &middot; created {e(assessment['created_at'])} by {e(assessment['created_by'])}
 &middot; node {e(settings.NODE_SITE_ID)}</p>
<p><b>Patient code:</b> {e(patient['patient_code'])} &middot; <b>Name:</b> {e(patient['full_name'] or '-')} &middot; <b>Age:</b> {int(visit['visit_date'][:4]) - patient['birth_year']} &middot; <b>Sex:</b> {'male' if patient['sex'] else 'female'} &middot; <b>Education:</b> {patient['education_years']:g} years</p>
<p><b>Visit:</b> {e(visit['visit_date'])}</p>
{''.join(sections)}
{''.join(f'<p class="muted">{e(n)}</p>' for n in assessment["result"].get("notes", []))}
<h2>Measurements used</h2>
<table><tr><th>Measurement</th><th>Value</th><th>Unit</th></tr>{measured}</table>
<p><b>Clinician review:</b> {e(feedback)}{(' - ' + e(assessment['feedback_note'])) if assessment['feedback_note'] else ''}</p>
<p class="advisory">{e(ADVISORY)}</p>
</body></html>"""
