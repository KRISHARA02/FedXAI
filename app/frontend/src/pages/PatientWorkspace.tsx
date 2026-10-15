import React, { useEffect, useMemo, useState } from 'react';
import {
  ArrowLeft, ClipboardList, Download, FileText, History, LayoutDashboard, Lightbulb, Stethoscope,
} from 'lucide-react';
import { api, downloadFile } from '../services/api';
import { Assessment, AssessmentResult, FeatureSpec, Feedback, Patient, TaskResult, Values } from '../types';
import { ErrorNotice, Loading, StatusPill } from '../components/Common';
import { ShapChart } from '../components/ShapChart';
import { ProgressionExplanation, TechnicalDetail } from '../components/Explanation';
import { ValuesForm } from '../components/ValuesForm';
import { ScanPanel } from '../components/ScanPanel';
import { LineChart } from '../components/LineChart';
import { Avatar, ReviewStatus, RiskBadge } from '../components/Clinical';
import { ageAt, date, dateTime, pct, sexLabel, STAGE_LABELS } from '../components/format';

type Mode = 'view' | 'edit' | 'new-visit';
type Section = 'overview' | 'clinical' | 'assessments' | 'explanation' | 'history' | 'reports';

const SECTIONS: Array<[Section, string, React.ReactNode]> = [
  ['overview', 'Overview', <LayoutDashboard size={15} />],
  ['clinical', 'Clinical data', <Stethoscope size={15} />],
  ['assessments', 'Assessments', <ClipboardList size={15} />],
  ['explanation', 'Explanation', <Lightbulb size={15} />],
  ['history', 'History', <History size={15} />],
  ['reports', 'Reports', <FileText size={15} />],
];
const TREND_FIELDS: Array<[string, string]> = [
  ['mmse', 'MMSE'], ['moca', 'MoCA'], ['cdr_sb', 'CDR-SB'], ['adas_cog13', 'ADAS-13'], ['hippocampus', 'Hippocampus mm3'],
];
const show = (value: number | null | undefined) =>
  value === null || value === undefined ? '-' : value.toLocaleString(undefined, { maximumFractionDigits: 2 });
const VITAL_LABELS: Record<string, string> = {
  systolic_bp: 'BP systolic (mmHg)', diastolic_bp: 'BP diastolic (mmHg)', heart_rate: 'Pulse (/min)',
  temperature: 'Temperature (°C)', height: 'Height (cm)', weight: 'Weight (kg)',
};

const STAGE_COLOURS: Record<string, string> = { CN: 'var(--green)', MCI: 'var(--amber)', AD: 'var(--red)' };

/** Estimated stage as percentages, the most likely one first in weight; the clinician never selects a stage. */
const StageSummary: React.FC<{ result: TaskResult; notes: string[] }> = ({ result, notes }) => (
  <div className="stack" style={{ gap: '0.5rem' }}>
    <div className="row" style={{ justifyContent: 'space-between' }}>
      <h3>Estimated current stage</h3>
      <span className="small muted">{result.model_version}</span>
    </div>
    {Object.entries(result.probabilities).map(([k, v]) => (
      <div key={k}>
        <div className="row small" style={{ justifyContent: 'space-between', fontWeight: k === result.category ? 600 : 400 }}>
          <span>{STAGE_LABELS[k] ?? k}{k === result.category && ' (most likely)'}</span><span>{pct(v)}</span>
        </div>
        <div className="progress"><div style={{ width: `${v * 100}%`, background: STAGE_COLOURS[k] }} /></div>
      </div>
    ))}
    {notes.map((n) => <p key={n} className="small muted">{n}</p>)}
  </div>
);

/** The staging model's result (shown only when the progression model does not apply). */
const StagingPanel: React.FC<{ result: TaskResult }> = ({ result }) => (
  <div className="stack">
    <div className="row" style={{ justifyContent: 'space-between' }}>
      <h2>{result.headline}</h2>
      <span className="small muted">{result.model_version}</span>
    </div>
    <p className="secondary">{Object.entries(result.probabilities).map(([k, v]) => `${STAGE_LABELS[k] ?? k} ${pct(v)}`).join(' · ')}</p>
    <div>
      <h3 className="secondary" style={{ marginBottom: '0.4rem' }}>What influenced the model estimate?</h3>
      <ShapChart contributions={result.contributions} limit={20} points />
    </div>
    <p className="small muted">
      These contributions describe model behaviour and do not establish that a factor caused disease.
      {result.missing.length > 0 && ` Not measured: ${result.missing.join(', ')}.`}
    </p>
    <TechnicalDetail result={result} />
  </div>
);

export const PatientWorkspace: React.FC<{ patientId: number; onBack: () => void }> = ({ patientId, onBack }) => {
  const [patient, setPatient] = useState<Patient | null>(null);
  const [features, setFeatures] = useState<FeatureSpec[]>([]);
  const [section, setSection] = useState<Section>('overview');
  const [visitId, setVisitId] = useState<number | null>(null);
  const [mode, setMode] = useState<Mode>('view');
  const [draft, setDraft] = useState<Values>({});
  const [draftDate, setDraftDate] = useState(new Date().toISOString().slice(0, 10));
  const [preview, setPreview] = useState<AssessmentResult | null>(null);
  const [whatIfField, setWhatIfField] = useState('mmse');
  const [whatIfValue, setWhatIfValue] = useState('');
  const [whatIf, setWhatIf] = useState<{ field: string; value: number; result: AssessmentResult } | null>(null);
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

  const selectVisit = (id: number) => { setVisitId(id); setMode('view'); setPreview(null); setWhatIf(null); };
  const assess = () => run(async () => {
    await api.assess(visit!.id);
    setPreview(null);
    setWhatIf(null);
    await reload(visit!.id);
  });
  const sendFeedback = (feedback: Feedback) => run(async () => {
    await api.feedback(latest!.id, feedback, note);
    setNote('');
    await reload(visit!.id);
  });
  const exportReport = (assessmentId: number) => run(async () => {
    downloadFile(`fedxai-assessment-${assessmentId}.html`, await api.report(assessmentId), 'text/html');
  });
  const startEdit = () => {
    setDraft({ ...visit!.values });
    setPreview(null);
    setMode('edit');
    setSection('clinical');
  };
  const importFromHospital = () => run(async () => {
    // today's visit from the hospital's current results, assessed straight away
    const created = await api.importHospitalResults(patient.id);
    await api.assess(created.id);
    setPreview(null);
    setWhatIf(null);
    setMode('view');
    await reload(created.id);
  });
  const startNewVisit = () => {
    setDraft({});
    setPreview(null);
    setMode('new-visit');
    setSection('clinical');
  };
  const saveDraft = () => run(async () => {
    if (mode === 'edit') {
      await api.updateVisit(visit!.id, draft);
      await reload(visit!.id);
    } else {
      const created = await api.addVisit(patient.id, draftDate, draft);
      await reload(created.id);
    }
    setPreview(null);
    setMode('view');
  });
  const previewDraft = () => run(async () => setPreview(await api.whatIf(visit!.id, draft)));
  const simulate = () => run(async () => {
    const value = Number(whatIfValue);
    setWhatIf({ field: whatIfField, value, result: await api.whatIf(visit!.id, { ...visit!.values, [whatIfField]: value }) });
  });

  const shown: AssessmentResult | undefined = preview ?? latest?.result;
  const progression = shown?.results.progression;
  const perVisit = features.filter((f) => f.per_visit);
  const groups = Array.from(new Set(perVisit.map((f) => f.group)));
  const age = ageAt(patient.birth_year, visit?.visit_date ?? new Date().toISOString());
  // The model's stage estimate for this visit; the clinician never records a diagnosis.
  const stage = latest?.result.results.staging?.category ?? null;

  const history = patient.visits.map((v) => ({
    visit: v,
    assessment: patient.assessments.find((a) => a.visit_id === v.id),
  }));
  const risks = history.map((h) => h.assessment?.result.results.progression?.risk ?? null);
  const whatIfFeature = perVisit.find((f) => f.name === whatIfField);
  const whatIfRisk = whatIf?.result.results.progression?.risk;

  const reviewBlock = latest && !preview && (
    <div className="well stack">
      <div className="row" style={{ justifyContent: 'space-between' }}>
        <span className="small secondary">
          Assessed {dateTime(latest.created_at)} by {latest.created_by}
          {latest.feedback && <> · review: <StatusPill status={latest.feedback} /> by {latest.feedback_by}</>}
        </span>
        <button className="btn btn-small" onClick={() => exportReport(latest.id)} disabled={busy}><Download size={13} /> Export report</button>
      </div>
      <div className="row">
        <span className="small secondary">Your review:</span>
        {(['agree', 'uncertain', 'disagree'] as Feedback[]).map((f) => (
          <button key={f} className={`btn btn-small ${latest.feedback === f ? 'selected' : ''}`} disabled={busy} onClick={() => sendFeedback(f)}>
            {f[0].toUpperCase() + f.slice(1)}
          </button>
        ))}
        <input className="input" style={{ flex: 1, minWidth: 160 }} placeholder="Optional note (sent with the review)"
               value={note} maxLength={500} onChange={(e) => setNote(e.target.value)} />
      </div>
      {latest.feedback_note && <p className="small secondary">Note: {latest.feedback_note}</p>}
    </div>
  );

  const runButton = visit && mode === 'view' && (
    <button className="btn btn-primary" onClick={assess} disabled={busy}>
      {busy ? 'Working...' : latest ? 'Run again' : 'Run assessment'}
    </button>
  );

  return (
    <div className="patient-layout">
      <aside className="patient-side">
        <button className="link-btn" onClick={onBack}><ArrowLeft size={14} /> Back to patients</button>
        <div className="patient-id">
          <Avatar name={patient.full_name || patient.patient_code.replace(/\W/g, ' ')} size={44} />
          <div>
            <div className="small mono muted">{patient.patient_code}</div>
            <div style={{ fontWeight: 600, fontSize: '1.05rem' }}>{patient.full_name || 'No name recorded'}</div>
            <div className="small secondary">{age} years · {sexLabel(patient.sex)} · {patient.education_years} years of education</div>
            {stage && <div className="small muted">Estimated: {STAGE_LABELS[stage] ?? stage}</div>}
          </div>
        </div>
        <label className="field">Visit
          <select className="input" value={mode === 'new-visit' ? '' : visitId ?? ''} onChange={(e) => selectVisit(Number(e.target.value))}>
            {mode === 'new-visit' && <option value="">New visit</option>}
            {patient.visits.map((v) => <option key={v.id} value={v.id}>{date(v.visit_date)}</option>)}
          </select>
        </label>
        {patient.hospital_ref && (
          <button className="btn btn-primary btn-small" onClick={importFromHospital} disabled={busy}>Import hospital results</button>
        )}
        <button className="btn btn-small" onClick={startNewVisit}>+ New visit</button>
        <nav className="side-nav">
          {SECTIONS.map(([id, label, icon]) => (
            <button key={id} className={section === id ? 'active' : ''} onClick={() => setSection(id)}>{icon} {label}</button>
          ))}
        </nav>
      </aside>

      <div className="patient-main">
        <ErrorNotice error={error} />
        {patient.alerts.length > 0 && (
          <div className="notice notice-warn stack" style={{ gap: '0.25rem' }}>
            <strong>Getting worse since the previous visit</strong>
            {patient.alerts.slice(0, 4).map((a) => <span key={a.visit_id + a.message} className="small">{date(a.visit_date)}: {a.message}</span>)}
          </div>
        )}

        {section === 'overview' && (
          <>
            <div className="row" style={{ justifyContent: 'space-between' }}>
              <h1>Patient overview</h1>
              {runButton}
            </div>
            {!visit && <div className="card"><p className="muted">Record a visit to assess this patient.</p></div>}
            {visit && (
              <div className="overview-grid">
                <div className="card stack">
                  {preview && <div className="notice notice-info small">Preview with the edited values. Nothing has been saved.</div>}
                  {!shown && (
                    <p className="muted">
                      No assessment for the visit of {date(visit.visit_date)} yet.
                    </p>
                  )}
                  {shown?.results.staging && <StageSummary result={shown.results.staging} notes={shown.notes} />}
                  {progression && (
                    <ProgressionExplanation result={progression} assessedAt={latest?.created_at ?? null} preview={Boolean(preview)}
                                            onViewData={() => setSection('clinical')} onViewDetail={() => setSection('explanation')} />
                  )}
                  {shown && !progression && shown.results.staging && <StagingPanel result={shown.results.staging} />}
                  {reviewBlock}
                </div>

                <div className="side-cards">

                  {progression && (
                    <div className="card stack">
                      <h3>What-if analysis</h3>
                      <p className="small muted">Re-run the model with one value changed. Nothing is saved.</p>
                      <div className="row" style={{ flexWrap: 'nowrap' }}>
                        <select className="input" value={whatIfField} onChange={(e) => { setWhatIfField(e.target.value); setWhatIf(null); }}>
                          {perVisit.map((f) => <option key={f.name} value={f.name}>{f.label}</option>)}
                        </select>
                        <input className="input" type="number" style={{ width: 90 }} step="any" value={whatIfValue}
                               placeholder={show(visit.values[whatIfField])} min={whatIfFeature?.low} max={whatIfFeature?.high}
                               onChange={(e) => setWhatIfValue(e.target.value)} aria-label="New value" />
                        <button className="btn btn-primary btn-small" onClick={simulate} disabled={busy || whatIfValue === ''}>Simulate</button>
                      </div>
                      <div className="small muted">
                        Recorded: {show(visit.values[whatIfField])} {whatIfFeature?.unit}
                        {whatIfFeature && <> · accepted {whatIfFeature.low} to {whatIfFeature.high}</>}
                      </div>
                      {whatIf && whatIfRisk !== undefined && whatIfRisk !== null && (
                        <div className="row">
                          <span className="small secondary">Estimated risk</span>
                          <RiskBadge risk={progression.risk} category={progression.category} />
                          <span>&rarr;</span>
                          <RiskBadge risk={whatIfRisk} category={whatIf.result.results.progression?.category} />
                          <span className="small mono muted">
                            {whatIfRisk - (progression.risk ?? 0) >= 0 ? '+' : ''}{((whatIfRisk - (progression.risk ?? 0)) * 100).toFixed(0)} pp
                          </span>
                        </div>
                      )}
                      <div className="notice notice-warn small">
                        Hypothetical model simulation. It is not a treatment recommendation and does not show that changing this
                        measurement would change the patient's actual risk.
                      </div>
                    </div>
                  )}

                  <div className="card stack">
                    <h3>Assessment history</h3>
                    {risks.filter((r) => r !== null).length > 1
                      ? <LineChart series={[{ name: 'Risk estimate', color: '#60a5fa', points: risks }]} height={140}
                                   xLabels={history.map((h) => new Date(h.visit.visit_date).toLocaleDateString(undefined, { month: 'short', year: '2-digit' }))}
                                   xTitle="visit" />
                      : <p className="small muted">The trend appears after two assessed visits.</p>}
                    <table className="table">
                      <thead><tr><th>Visit</th><th>Risk</th><th>Model</th></tr></thead>
                      <tbody>
                        {[...history].reverse().slice(0, 3).map(({ visit: v, assessment: a }) => (
                          <tr key={v.id}>
                            <td className="small">{date(v.visit_date)}</td>
                            <td>{a?.result.results.progression ? <RiskBadge risk={a.result.results.progression.risk} category={a.result.results.progression.category} /> : <span className="small muted">-</span>}</td>
                            <td className="small mono">{a?.result.results.progression?.model_version ?? a?.result.results.staging?.model_version ?? '-'}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                    <button className="link-btn" onClick={() => setSection('history')}>View all history &rarr;</button>
                  </div>
                </div>
              </div>
            )}
          </>
        )}

        {section === 'clinical' && (
          <div className="card stack">
            {mode === 'view' && visit && (
              <>
                <div className="card-title" style={{ marginBottom: 0 }}>
                  <h2>Clinical measurements · visit of {date(visit.visit_date)}</h2>
                  <button className="btn btn-small" onClick={startEdit}>Edit values</button>
                </div>
                <p className="small secondary">
                  Age at visit {age}
                  {visit.updated_at && <> · corrected {dateTime(visit.updated_at)}</>}
                </p>
                <table className="table">
                  <thead><tr><th>Category</th><th>Variable</th><th className="num">Value</th><th>Unit</th><th>Source</th><th>Date</th><th>Accepted range</th></tr></thead>
                  <tbody>
                    {features.filter((f) => !f.per_visit).map((f, i) => {
                      const v = f.name === 'age' ? age : f.name === 'sex' ? patient.sex : f.name === 'education_years' ? patient.education_years : null;
                      return (
                        <tr key={f.name}>
                          <td className="small muted">{i === 0 ? f.group : ''}</td>
                          <td>{f.label}</td>
                          <td className="num">{f.name === 'sex' ? sexLabel(patient.sex) : show(v)}</td>
                          <td className="small muted">{f.name === 'sex' ? '' : f.unit}</td>
                          <td className="small muted">{f.name === 'age' ? 'Year of birth and visit date' : 'Patient registration'}</td>
                          <td className="small muted">{date(f.name === 'age' ? visit.visit_date : null)}</td>
                          <td className="small muted">{f.name === 'sex' ? '' : `${f.low} to ${f.high}`}</td>
                        </tr>
                      );
                    })}
                    {groups.flatMap((group) => perVisit.filter((f) => f.group === group).map((f, i) => {
                      const v = visit.values[f.name];
                      const bad = v !== null && v !== undefined && (v < f.low || v > f.high);
                      return (
                        <tr key={f.name}>
                          <td className="small muted">{i === 0 ? group : ''}</td>
                          <td>{f.label}</td>
                          <td className="num">{v === null || v === undefined ? <span className="not-measured">not measured</span>
                            : <span style={{ color: bad ? 'var(--amber)' : undefined }}>{show(v)}</span>}</td>
                          <td className="small muted">{f.unit}</td>
                          <td className="small muted">{visit.provenance[f.name]?.source
                            ?? (visit.updated_at ? 'Visit record (corrected)' : 'Visit record')}<div>by {visit.created_by}</div></td>
                          <td className="small muted">{date(visit.provenance[f.name]?.date ?? visit.visit_date)}</td>
                          <td className="small muted">{f.low} to {f.high}</td>
                        </tr>
                      );
                    }))}
                  </tbody>
                </table>
                {Object.keys(visit.vitals).length > 0 && (
                  <div className="stack" style={{ gap: '0.3rem' }}>
                    <h3>Vitals (hospital nursing desk)</h3>
                    <p className="small secondary">{Object.entries(visit.vitals).map(([k, v]) => `${VITAL_LABELS[k] ?? k} ${v}`).join(' · ')}</p>
                  </div>
                )}
              </>
            )}
            {mode === 'view' && !visit && <p className="muted">No visits yet. Use "+ New visit" to record one.</p>}

            {mode !== 'view' && (
              <>
                <h2>{mode === 'edit' ? `Correct values for ${date(visit?.visit_date)}` : 'New visit'}</h2>
                <div className="form-grid">
                  {mode === 'new-visit' && (
                    <label className="field">Visit date
                      <input className="input" type="date" value={draftDate} onChange={(e) => setDraftDate(e.target.value)} />
                    </label>
                  )}
                </div>
                {mode === 'new-visit' && patient.visits.length > 0 && (
                  <div>
                    <button className="btn btn-small" onClick={() => setDraft({ ...patient.visits[patient.visits.length - 1].values })}>
                      Copy values from the previous visit
                    </button>
                  </div>
                )}
                <ValuesForm features={features} values={draft} onChange={setDraft} />
                {preview?.results.progression && (
                  <div className="notice notice-info small">
                    Preview with these values: estimated risk {pct(preview.results.progression.risk)} (not saved).
                  </div>
                )}
                <div className="row">
                  <button className="btn btn-primary" onClick={saveDraft} disabled={busy}>Save</button>
                  {mode === 'edit' && <button className="btn" onClick={previewDraft} disabled={busy}>Preview result without saving</button>}
                  <button className="btn" onClick={() => { setMode('view'); setPreview(null); }}>Cancel</button>
                </div>
              </>
            )}
          </div>
        )}
        {section === 'clinical' && visit && mode === 'view' && <ScanPanel visit={visit} onValuesChanged={() => reload(visit.id)} />}

        {section === 'assessments' && (
          <div className="card stack">
            <div className="card-title" style={{ marginBottom: 0 }}><h2>Assessments</h2>{runButton}</div>
            {reviewBlock ?? <p className="muted">No assessment for this visit yet.</p>}
            <table className="table">
              <thead><tr><th>Assessed</th><th>Visit</th><th>Result</th><th>Risk</th><th>Status</th><th /></tr></thead>
              <tbody>
                {patient.assessments.map((a) => {
                  const res = a.result.results.progression ?? a.result.results.staging;
                  return (
                    <tr key={a.id}>
                      <td className="small">{dateTime(a.created_at)}<div className="muted">by {a.created_by}</div></td>
                      <td className="small">{date(patient.visits.find((v) => v.id === a.visit_id)?.visit_date)}</td>
                      <td className="small">{res?.headline}</td>
                      <td>{a.result.results.progression ? <RiskBadge risk={a.result.results.progression.risk} category={a.result.results.progression.category} /> : '-'}</td>
                      <td><ReviewStatus feedback={a.feedback} /></td>
                      <td className="right"><button className="btn btn-small" onClick={() => selectVisit(a.visit_id)}>Open visit</button></td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}

        {section === 'explanation' && (
          <div className="card stack">
            {!shown ? <p className="muted">Run an assessment to see its explanation.</p> : (
              <>
                {preview && <div className="notice notice-info small">Preview with the edited values. Nothing has been saved.</div>}
                {shown.results.progression && <ProgressionExplanation result={shown.results.progression} assessedAt={latest?.created_at ?? null}
                                                                       preview={Boolean(preview)} full onViewData={() => setSection('clinical')} />}
                {shown.results.staging && (
                  <div className={shown.results.progression ? 'well' : ''}>
                    {shown.results.progression && <div className="small muted">Current stage: what influenced it</div>}
                    <StagingPanel result={shown.results.staging} />
                  </div>
                )}
                {shown.notes.map((n) => <p key={n} className="small muted">{n}</p>)}
                <p className="small muted">Computed on this node in {shown.latency_ms} ms.</p>
              </>
            )}
            <p className="small muted">
              Research prototype. The estimate supports clinical judgement; the treating clinician decides and discloses.
              SHAP values show what the model weighted, not medical causes.
            </p>
          </div>
        )}

        {section === 'history' && (
          <div className="card stack">
            <h2>Change over time</h2>
            {risks.filter((r) => r !== null).length > 1 && (
              <LineChart series={[{ name: 'Risk estimate', color: '#60a5fa', points: risks }]}
                         xLabels={history.map((h) => date(h.visit.visit_date))} xTitle="visit" />
            )}
            <table className="table">
              <thead>
                <tr><th>Visit</th><th>Estimated stage</th>{TREND_FIELDS.map(([f, label]) => <th key={f} className="num">{label}</th>)}<th>Risk</th></tr>
              </thead>
              <tbody>
                {history.map(({ visit: v, assessment: a }) => (
                  <tr key={v.id} className="clickable" onClick={() => { selectVisit(v.id); setSection('overview'); }}>
                    <td style={{ whiteSpace: 'nowrap' }}>{date(v.visit_date)}</td>
                    <td className="small">{a?.result.results.staging ? STAGE_LABELS[a.result.results.staging.category] ?? a.result.results.staging.category : '-'}</td>
                    {TREND_FIELDS.map(([f]) => <td key={f} className="num">{show(v.values[f])}</td>)}
                    <td>{a?.result.results.progression ? <RiskBadge risk={a.result.results.progression.risk} category={a.result.results.progression.category} /> : '-'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {section === 'reports' && (
          <div className="card stack">
            <h2>Reports</h2>
            <p className="small secondary">Each report holds the estimate, its explanation, the values used and the model version.</p>
            {patient.assessments.length === 0 ? <p className="muted">No assessments to report yet.</p> : (
              <table className="table">
                <tbody>
                  {patient.assessments.map((a) => (
                    <tr key={a.id}>
                      <td className="small">{dateTime(a.created_at)}</td>
                      <td className="small">{(a.result.results.progression ?? a.result.results.staging)?.headline}</td>
                      <td><ReviewStatus feedback={a.feedback} /></td>
                      <td className="right">
                        <button className="btn btn-small" onClick={() => exportReport(a.id)} disabled={busy}><Download size={13} /> Export</button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
