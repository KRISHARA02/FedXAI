import React, { useEffect, useState } from 'react';
import { api } from '../services/api';
import { PatientSummary } from '../types';
import { ErrorNotice, Loading, Pill, SyntheticDataNotice } from '../components/Common';
import { NewPatientForm } from '../components/NewPatient';
import { ageAt, date, dateTime, sexLabel, STAGE_LABELS } from '../components/format';

export const PatientsPage: React.FC<{ onOpen: (id: number) => void }> = ({ onOpen }) => {
  const [patients, setPatients] = useState<PatientSummary[] | null>(null);
  const [search, setSearch] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [adding, setAdding] = useState(false);

  const load = (term = search) => api.patients(term).then(setPatients).catch((e) => setError(e.message));
  useEffect(() => { load(''); }, []);

  return (
    <div className="page">
      <div className="page-header">
        <div>
          <h1>Patients</h1>
          <p>Patients registered at this hospital. Search by name or patient code.</p>
        </div>
        <div className="row">
          <input className="input" style={{ width: 260 }} placeholder="Search name or patient code" value={search}
                 onChange={(e) => { setSearch(e.target.value); load(e.target.value); }} />
          <button className="btn btn-primary" onClick={() => setAdding(!adding)}>{adding ? 'Cancel' : 'New patient'}</button>
        </div>
      </div>
      <SyntheticDataNotice />
      <ErrorNotice error={error} />

      {adding && <div className="card"><NewPatientForm onCreated={(p) => onOpen(p.id)} onCancel={() => setAdding(false)} /></div>}

      <div className="card">
        {!patients ? <Loading /> : patients.length === 0 ? <p className="muted">No patients match.</p> : (
          <table className="table">
            <thead>
              <tr>
                <th>Patient code</th><th>Patient name</th><th className="num">Age</th><th>Sex</th><th className="num">Education</th>
                <th>Estimated stage</th><th className="num">Visits</th><th>Last visit</th><th>Last assessed</th>
              </tr>
            </thead>
            <tbody>
              {patients.map((p) => (
                <tr key={p.id} className="clickable" onClick={() => onOpen(p.id)}>
                  <td className="mono">{p.patient_code}</td>
                  <td><strong>{p.full_name || <span className="muted">no name recorded</span>}</strong></td>
                  <td className="num">{ageAt(p.birth_year, p.last_visit ?? new Date().toISOString())}</td>
                  <td>{sexLabel(p.sex)}</td>
                  <td className="num">{p.education_years} y</td>
                  <td>{p.stage ? <Pill tone={p.stage === 'MCI' ? 'amber' : p.stage === 'AD' ? 'red' : 'green'}>{STAGE_LABELS[p.stage] ?? p.stage}</Pill> : '-'}</td>
                  <td className="num">{p.visit_count}</td>
                  <td>{date(p.last_visit)}</td>
                  <td className="secondary">{p.last_assessed ? dateTime(p.last_assessed) : 'never'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
};
