import React, { useEffect, useState } from 'react';
import { Activity, AlertCircle, ArrowRight, CheckCircle2, ClipboardList, Clock, FileText, UserPlus, Users } from 'lucide-react';
import { api } from '../services/api';
import { Overview, User } from '../types';
import { ErrorNotice, Loading } from '../components/Common';
import { ACTION_LABELS, ageAt, date, dateTime, sexLabel } from '../components/format';
import { ReviewStatus, RiskBadge } from '../components/Clinical';
import { NewPatientDialog } from '../components/NewPatient';
import type { Page } from '../App';

const greeting = () => {
  const hour = new Date().getHours();
  return hour < 12 ? 'Good morning' : hour < 17 ? 'Good afternoon' : 'Good evening';
};

const ACTIVITY_ICON: Record<string, React.ReactNode> = {
  assessment_created: <ClipboardList size={16} />,
  assessment_feedback: <CheckCircle2 size={16} />,
  patient_created: <UserPlus size={16} />,
  report_exported: <FileText size={16} />,
};

const StatCard: React.FC<{
  tone: string; icon: React.ReactNode; label: string; value: React.ReactNode; sub: React.ReactNode; link?: string; onClick?: () => void;
}> = ({ tone, icon, label, value, sub, link, onClick }) => (
  <div className={`stat-card tone-${tone}`}>
    <span className="stat-icon">{icon}</span>
    <div className="stack" style={{ gap: '0.15rem' }}>
      <span className="stat-card-label">{label}</span>
      <span className="stat-card-value">{value}</span>
      <span className="small secondary">{sub}</span>
      {link && <button className="link-btn" onClick={onClick}>{link} <ArrowRight size={13} /></button>}
    </div>
  </div>
);

export const ClinicianOverview: React.FC<{ user: User; onNavigate: (page: Page) => void; onOpenPatient: (id: number) => void }> = ({
  user, onNavigate, onOpenPatient,
}) => {
  const [data, setData] = useState<Overview | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [adding, setAdding] = useState(false);

  useEffect(() => { api.overview().then(setData).catch((e) => setError(e.message)); }, []);

  if (error) return <div className="page"><ErrorNotice error={error} /></div>;
  if (!data) return <div className="page"><Loading /></div>;

  const model = data.active_models.progression;
  const activity = data.recent_activity.slice(0, 5);

  return (
    <div className="page">
      <div className="page-header">
        <div>
          <h1>{data.node.name}</h1>
          <p>{greeting()}, {user.full_name}</p>
        </div>
        <button className="btn btn-primary" onClick={() => setAdding(true)}><UserPlus size={15} /> New patient</button>
      </div>
      {adding && <NewPatientDialog onClose={() => setAdding(false)} onCreated={(p) => onOpenPatient(p.id)} />}
      {!model && (
        <div className="notice notice-info">Assessments are unavailable until a site administrator activates a model.</div>
      )}
      <div className="notice notice-warn row" style={{ gap: '0.5rem' }}>
        <AlertCircle size={16} />
        <span><strong>Research prototype:</strong> all patient and hospital data in this environment is synthetic. Results are for
          research evaluation only and are not clinical findings or medical diagnoses.</span>
      </div>

      <div className="grid-3">
        <StatCard tone="blue" icon={<Users size={20} />} label="Patients" value={data.patients} sub="Registered at this site"
                  link="View patients" onClick={() => onNavigate('patients')} />
        <StatCard tone="green" icon={<ClipboardList size={20} />} label="Today's assessments" value={data.assessment_counts.today}
                  sub="Completed today" link="View assessments" onClick={() => onNavigate('assessments')} />
        <StatCard tone="amber" icon={<Clock size={20} />} label="Pending review" value={data.assessment_counts.pending_review}
                  sub="Results awaiting clinician review" link="View pending" onClick={() => onNavigate('assessments')} />
      </div>

      <div className="grid-dash">
        <div className="card">
          <div className="card-title">
            <h2>Recent assessments</h2>
            <button className="link-btn" onClick={() => onNavigate('assessments')}>View all <ArrowRight size={13} /></button>
          </div>
          {data.recent_assessments.length === 0 ? <p className="muted">No assessments yet. Open a patient to run one.</p> : (
            <table className="table">
              <thead><tr><th>Patient code</th><th>Patient name</th><th className="num">Age</th><th>Sex</th><th className="num">Education</th><th>Assessment date</th><th>Risk (24 mo)</th><th>Status</th><th>Model</th></tr></thead>
              <tbody>
                {data.recent_assessments.map((a) => (
                  <tr key={a.id} className="clickable" onClick={() => onOpenPatient(a.patient_id)}>
                    <td className="mono">{a.patient_code}</td>
                    <td><strong>{a.full_name ?? '-'}</strong></td>
                    <td className="num">{ageAt(a.birth_year, a.created_at)}</td>
                    <td>{sexLabel(a.sex)}</td>
                    <td className="num">{a.education_years} y</td>
                    <td>{date(a.created_at)}</td>
                    <td>{a.task === 'progression' ? <RiskBadge risk={a.risk} category={a.category} /> : <span className="small muted">staging only</span>}</td>
                    <td><ReviewStatus feedback={a.feedback} /></td>
                    <td className="mono small">{a.model_version?.replace(/^\w+-/, '')}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>

        <div className="card">
          <div className="card-title"><h2>Clinical activity</h2></div>
          {activity.length === 0 ? <p className="muted">Nothing recorded yet.</p> : (
            <ul className="timeline">
              {activity.map((e) => (
                <li key={e.id}>
                  <span className={`timeline-icon a-${e.action}`}>{ACTIVITY_ICON[e.action] ?? <Activity size={16} />}</span>
                  <span className="small muted">{dateTime(e.ts)}</span>
                  <span>{ACTION_LABELS[e.action] ?? e.action}<div className="small muted">{e.actor}</div></span>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>

    </div>
  );
};
