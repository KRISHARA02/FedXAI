import React, { useEffect, useMemo, useState } from 'react';
import { api, downloadFile } from '../services/api';
import { Assessment, AssessmentResult, FeatureSpec, Feedback, Patient, Stage, TaskResult, Values } from '../types';
import { ErrorNotice, Loading, Pill, StatusPill } from '../components/Common';
import { ShapChart } from '../components/ShapChart';
import { ValuesForm } from '../components/ValuesForm';
import { ageAt, date, dateTime, pct, sexLabel } from '../components/format';

type Mode = 'view' | 'edit' | 'new-visit';
const TREND_FIELDS: Array<[string, string]> = [
  ['mmse', 'MMSE'], ['moca', 'MoCA'], ['cdr_sb', 'CDR-SB'], ['adas_cog13', 'ADAS-13'], ['hippocampus', 'Hippocampus mm3'],
];
const show = (value: number | null | undefined) =>
  value === null || value === undefined ? '-' : value.toLocaleString(undefined, { maximumFractionDigits: 2 });

const ResultPanel: React.FC<{ result: TaskResult; primary: boolean }> = ({ result, primary }) => (
  <div className="stack">
    <div>
      <div className="row" style={{ justifyContent: 'space-between' }}>
        <h2 style={{ color: result.category === 'elevated' ? '#fca5a5' : undefined }}>{result.headline}</h2>
        <span className="small muted">{result.model_version}</span>
      </div>
      {result.risk !== null ? (
        <p className="secondary" style={{ marginTop: '0.3rem' }}>
          Estimated probability of progression within 24 months: <strong className="mono">{pct(result.risk)}</strong>
          {' '}(decision threshold {pct(result.decision_threshold)}) · confidence <strong className="mono">{result.confidence.toFixed(2)}</strong>
        </p>
      ) : (
        <p className="secondary" style={{ marginTop: '0.3rem' }}>
          {Object.entries(result.probabilities).map(([k, v]) => `${k} ${pct(v)}`).join(' · ')} · confidence{' '}
          <strong className="mono">{result.confidence.toFixed(2)}</strong>
        </p>
      )}
    </div>
    {primary && (
      <>
        <div>
          <h3 className="secondary" style={{ marginBottom: '0.4rem' }}>What drove it (SHAP contribution to the probability)</h3>
          <ShapChart contributions={result.contributions} />
        </div>
        <div className="well">
          <div className="small muted" style={{ marginBottom: '0.2rem' }}>In plain words</div>
          {result.summary}
        </div>
      </>
    )}
    {result.missing.length > 0 && <p className="small muted">Not measured: {result.missing.join(', ')}</p>}
  </div>
);

export const PatientWorkspace: React.FC<{ patientId: number; onBack: () => void }> = ({ patientId, onBack }) => {
  const [patient, setPatient] = useState<Patient | null>(null);
  const [features, setFeatures] = useState<FeatureSpec[]>([]);
  const [visitId, setVisitId] = useState<number | null>(null);
  const [mode, setMode] = useState<Mode>('view');
  const [draft, setDraft] = useState<Values>({});
  const [draftStage, setDraftStage] = useState<Stage>('MCI');
  const [draftDate, setDraftDate] = useState(new Date().toISOString().slice(0, 10));
  const [preview, setPreview] = useState<AssessmentResult | null>(null);
  const [note, setNote] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const reload = async (selectVisit?: number) => {
    const p = await api.patient(patientId);
    setPatient(p);
    setVisitId(selectVisit ?? (p.visits.length ? p.visits[p.visits.length - 1].id : null));
  };

  useEffect(() => {
    Promise.all([reload(), api.features().then(setFeatures)]).catch((e) => setError(e.message));
  }, [patientId]);

  const visit = patient?.visits.find((v) => v.id === visitId) ?? null;
  const visitAssessments = useMemo(
    () => (patient?.assessments ?? []).filter((a) => a.visit_id === visitId),
    [patient, visitId],
  );
  const latest: Assessment | undefined = visitAssessments[0];

  const run = async (action: () => Promise<unknown>) => {
    setBusy(true);
    setError(null);
    try {
      await action();
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  if (!patient) return <div className="page">{error ? <ErrorNotice error={error} /> : <Loading />}</div>;

  const assess = () => run(async () => {
    await api.assess(visit!.id);
    setPreview(null);
    await reload(visit!.id);
  });
  const sendFeedback = (feedback: Feedback) => run(async () => {
    await api.feedback(latest!.id, feedback, note);
    setNote('');
    await reload(visit!.id);
  });
  const exportReport = () => run(async () => {
    downloadFile(`fedxai-assessment-${latest!.id}.html`, await api.report(latest!.id), 'text/html');
  });
  const startEdit = () => {
    setDraft({ ...visit!.values });
    setDraftStage(visit!.clinical_stage);
    setPreview(null);
    setMode('edit');
  };
  const startNewVisit = () => {
    setDraft({});
    setDraftStage(visit?.clinical_stage ?? 'MCI');
    setPreview(null);
    setMode('new-visit');
  };
  const saveDraft = () => run(async () => {
    if (mode === 'edit') {
      await api.updateVisit(visit!.id, draftStage, draft);
      await reload(visit!.id);
    } else {
      const created = await api.addVisit(patient.id, draftDate, draftStage, draft);
      await reload(created.id);
    }
    setPreview(null);
    setMode('view');
  });
  const previewDraft = () => run(async () => setPreview(await api.whatIf(visit!.id, draft)));

  const shown: AssessmentResult | undefined = preview ?? latest?.result;
  const perVisit = features.filter((f) => f.per_visit);
  const groups = Array.from(new Set(perVisit.map((f) => f.group)));

  return (
    <div className="page">
      <div className="page-header">
        <div>
          <button className="btn btn-small" onClick={onBack} style={{ marginBottom: '0.6rem' }}>&larr; All patients</button>
          <h1 className="mono">{patient.patient_code}</h1>
          <p>
            {sexLabel(patient.sex)} · born {patient.birth_year} · {patient.education_years} years of education · AI assessment consent{' '}
            {patient.consent_ai ? 'yes' : 'no'} · training consent {patient.consent_training ? 'yes' : 'no'}
          </p>
        </div>
        <div className="row">
          {patient.visits.map((v) => (
            <button key={v.id} className={`btn btn-small ${v.id === visitId && mode !== 'new-visit' ? 'selected' : ''}`}
                    onClick={() => { setVisitId(v.id); setMode('view'); setPreview(null); }}>
              {date(v.visit_date)} · {v.clinical_stage}
            </button>
          ))}
          <button className="btn btn-small" onClick={startNewVisit}>+ New visit</button>
        </div>
      </div>
      <ErrorNotice error={error} />

      <div className="two-pane">
        {/* Left pane: assessment and explanation */}
        <div className="card stack">
          <div className="card-title" style={{ marginBottom: 0 }}>
            <h2>Assessment and explanation</h2>
            {visit && mode === 'view' && (
              <button className="btn btn-primary" onClick={assess} disabled={busy || !patient.consent_ai}>
                {busy ? 'Working...' : latest ? 'Run again' : 'Run assessment'}
              </button>
            )}
          </div>
          {preview && <div className="notice notice-info small">Preview with the edited values. Nothing has been saved.</div>}
          {!visit && <p className="muted">Record a visit to assess this patient.</p>}
          {visit && !shown && (
            <p className="muted">
              No assessment for the visit of {date(visit.visit_date)} yet.
              {visit.clinical_stage !== 'MCI' && ' The progression model applies to patients with MCI; only the staging model will run.'}
            </p>
          )}
          {shown && (
            <>
              {shown.results.progression && <ResultPanel result={shown.results.progression} primary />}
              {shown.results.staging && (
                <div className={shown.results.progression ? 'well' : ''}>
                  {shown.results.progression && <div className="small muted">Staging model (pipeline check)</div>}
                  <ResultPanel result={shown.results.staging} primary={!shown.results.progression} />
                </div>
              )}
              {shown.notes.map((n) => <p key={n} className="small muted">{n}</p>)}
              <p className="small muted">Computed on this node in {shown.latency_ms} ms.</p>
            </>
          )}

          {latest && !preview && (
            <div className="well stack">
              <div className="row" style={{ justifyContent: 'space-between' }}>
                <span className="small secondary">
                  Assessed {dateTime(latest.created_at)} by {latest.created_by}
                  {latest.feedback && <> · review: <StatusPill status={latest.feedback} /> by {latest.feedback_by}</>}
                </span>
                <button className="btn btn-small" onClick={exportReport} disabled={busy}>Export report</button>
              </div>
              <div className="row">
                <span className="small secondary">Your review:</span>
                {(['agree', 'uncertain', 'disagree'] as Feedback[]).map((f) => (
                  <button key={f} className={`btn btn-small ${latest.feedback === f ? 'selected' : ''}`} disabled={busy}
                          onClick={() => sendFeedback(f)}>
                    {f[0].toUpperCase() + f.slice(1)}
                  </button>
                ))}
                <input className="input" style={{ flex: 1, minWidth: 160 }} placeholder="Optional note (sent with the review)"
                       value={note} maxLength={500} onChange={(e) => setNote(e.target.value)} />
              </div>
              {latest.feedback_note && <p className="small secondary">Note: {latest.feedback_note}</p>}
            </div>
          )}
          {visitAssessments.length > 1 && (
            <details>
              <summary className="small secondary">Earlier assessments of this visit ({visitAssessments.length - 1})</summary>
              <table className="table">
                <tbody>
                  {visitAssessments.slice(1).map((a) => (
                    <tr key={a.id}>
                      <td className="small">{dateTime(a.created_at)}</td>
                      <td className="small">{a.result.results.progression?.headline ?? a.result.results.staging?.headline}</td>
                      <td className="small mono">{pct(a.result.results.progression?.risk)}</td>
                      <td>{a.feedback ? <StatusPill status={a.feedback} /> : <span className="muted small">not reviewed</span>}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </details>
          )}
          <p className="small muted">
            Research prototype. The estimate supports clinical judgement; the treating clinician decides and discloses.
            SHAP values show what the model weighted, not medical causes.
          </p>
        </div>

        {/* Right pane: patient's own measurements */}
        <div className="card stack">
          {mode === 'view' && visit && (
            <>
              <div className="card-title" style={{ marginBottom: 0 }}>
                <h2>Visit of {date(visit.visit_date)}</h2>
                <button className="btn btn-small" onClick={startEdit}>Edit values</button>
              </div>
              <p className="small secondary">
                Age at visit {ageAt(patient.birth_year, visit.visit_date)} · recorded stage <Pill>{visit.clinical_stage}</Pill>
                {visit.updated_at && <> · corrected {dateTime(visit.updated_at)}</>}
              </p>
              {groups.map((group) => (
                <div key={group}>
                  <h3 className="secondary" style={{ marginBottom: '0.3rem' }}>{group}</h3>
                  <div className="value-list">
                    {perVisit.filter((f) => f.group === group).map((f) => (
                      <React.Fragment key={f.name}>
                        <span>{f.label}</span>
                        {visit.values[f.name] === null || visit.values[f.name] === undefined
                          ? <span className="missing">not measured</span>
                          : <span className="mono right">{show(visit.values[f.name])} <span className="muted">{f.unit}</span></span>}
                      </React.Fragment>
                    ))}
                  </div>
                </div>
              ))}
            </>
          )}

          {mode !== 'view' && (
            <>
              <h2>{mode === 'edit' ? `Correct values for ${date(visit?.visit_date)}` : 'New visit'}</h2>
              <div className="form-grid">
                {mode === 'new-visit' && (
                  <label className="field">Visit date
                    <input className="input" type="date" value={draftDate} onChange={(e) => setDraftDate(e.target.value)} />
                  </label>
                )}
                <label className="field">Recorded clinical stage
                  <select className="input" value={draftStage} onChange={(e) => setDraftStage(e.target.value as Stage)}>
                    <option value="CN">CN - cognitively normal</option>
                    <option value="MCI">MCI - mild cognitive impairment</option>
                    <option value="AD">AD - Alzheimer's dementia</option>
                  </select>
                </label>
              </div>
              {mode === 'new-visit' && patient.visits.length > 0 && (
                <div>
                  <button className="btn btn-small" onClick={() => setDraft({ ...patient.visits[patient.visits.length - 1].values })}>
                    Copy values from the previous visit
                  </button>
                </div>
              )}
              <ValuesForm features={features} values={draft} onChange={setDraft} />
              <div className="row">
                <button className="btn btn-primary" onClick={saveDraft} disabled={busy}>Save</button>
                {mode === 'edit' && (
                  <button className="btn" onClick={previewDraft} disabled={busy}>Preview result without saving</button>
                )}
                <button className="btn" onClick={() => { setMode('view'); setPreview(null); }}>Cancel</button>
              </div>
            </>
          )}

          {patient.visits.length > 1 && mode === 'view' && (
            <div>
              <h3 className="secondary" style={{ marginBottom: '0.3rem' }}>Change over time</h3>
              <table className="table">
                <thead>
                  <tr>
                    <th>Visit</th>
                    {TREND_FIELDS.map(([f, label]) => <th key={f} className="num">{label}</th>)}
                    <th className="num">p(convert)</th>
                  </tr>
                </thead>
                <tbody>
                  {patient.visits.map((v) => {
                    const risk = patient.assessments.find((a) => a.visit_id === v.id)?.result.results.progression?.risk;
                    return (
                      <tr key={v.id}>
                        <td style={{ whiteSpace: 'nowrap' }}>{date(v.visit_date)}</td>
                        {TREND_FIELDS.map(([f]) => <td key={f} className="num">{show(v.values[f])}</td>)}
                        <td className="num">{pct(risk)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
