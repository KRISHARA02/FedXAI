import React, { useEffect, useState } from 'react';
import { Download } from 'lucide-react';
import { api, downloadFile } from '../services/api';
import { AssessmentSummary } from '../types';
import { ErrorNotice, Loading, StatusPill } from '../components/Common';
import { ageAt, dateTime, sexLabel } from '../components/format';
import { ReviewStatus, RiskBadge } from '../components/Clinical';

/** Every assessment at this node; "reports" mode is the same list with one-click report export. */
export const AssessmentsPage: React.FC<{ mode: 'assessments' | 'reports'; onOpenPatient: (id: number) => void }> = ({ mode, onOpenPatient }) => {
  const [filter, setFilter] = useState<'all' | 'pending'>('all');
  const [rows, setRows] = useState<AssessmentSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setRows(null);
    api.assessments(filter === 'pending').then(setRows).catch((e) => setError(e.message));
  }, [filter]);

  const exportReport = async (id: number) => {
    try {
      downloadFile(`fedxai-assessment-${id}.html`, await api.report(id), 'text/html');
    } catch (err) {
      setError((err as Error).message);
    }
  };

  return (
    <div className="page">
      <div className="page-header">
        <div>
          <h1>{mode === 'reports' ? 'Reports' : 'Assessments'}</h1>
          <p>{mode === 'reports'
            ? 'Export the report of any assessment: the estimate, its explanation and the values it used.'
            : 'Every assessment run at this node, newest first. Open one to review it with the patient record.'}</p>
        </div>
        {mode === 'assessments' && (
          <div className="row">
            {(['all', 'pending'] as const).map((f) => (
              <button key={f} className={`btn btn-small ${filter === f ? 'selected' : ''}`} onClick={() => setFilter(f)}>
                {f === 'all' ? 'All' : 'Pending review'}
              </button>
            ))}
          </div>
        )}
      </div>
      <ErrorNotice error={error} />
      <div className="card">
        {!rows ? <Loading /> : rows.length === 0 ? <p className="muted">No assessments{filter === 'pending' ? ' awaiting review' : ''}.</p> : (
          <table className="table">
            <thead>
              <tr><th>Patient code</th><th>Patient name</th><th className="num">Age</th><th>Sex</th><th className="num">Education</th><th>Assessed</th><th>Result</th><th>Risk (24 mo)</th><th>Status</th><th>Model</th>
                {mode === 'reports' && <th />}</tr>
            </thead>
            <tbody>
              {rows.map((a) => (
                <tr key={a.id} className="clickable" onClick={() => onOpenPatient(a.patient_id)}>
                  <td className="mono">{a.patient_code}</td>
                  <td><strong>{a.full_name ?? '-'}</strong></td>
                  <td className="num">{ageAt(a.birth_year, a.created_at)}</td>
                  <td>{sexLabel(a.sex)}</td>
                  <td className="num">{a.education_years} y</td>
                  <td className="small">{dateTime(a.created_at)}<div className="muted">by {a.created_by}</div></td>
                  <td className="small">{a.headline}</td>
                  <td>{a.task === 'progression' ? <RiskBadge risk={a.risk} category={a.category} /> : <span className="small muted">-</span>}</td>
                  <td>
                    {mode === 'reports' && a.feedback ? <StatusPill status={a.feedback} /> : <ReviewStatus feedback={a.feedback} />}
                  </td>
                  <td className="mono small">{a.model_version}</td>
                  {mode === 'reports' && (
                    <td className="right">
                      <button className="btn btn-small" onClick={(e) => { e.stopPropagation(); exportReport(a.id); }}>
                        <Download size={13} /> Export
                      </button>
                    </td>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
};
