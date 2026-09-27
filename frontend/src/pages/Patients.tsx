import React, { useEffect, useState } from 'react';
import { api } from '../services/api';
import { PatientSummary } from '../types';
import { ErrorNotice, Loading, Pill, SyntheticDataNotice } from '../components/Common';
import { ageAt, date, dateTime, sexLabel } from '../components/format';

const EMPTY = { patient_code: '', sex: 0, birth_year: 1955, education_years: 12, consent_ai: true, consent_training: false };

export const PatientsPage: React.FC<{ onOpen: (id: number) => void }> = ({ onOpen }) => {
  const [patients, setPatients] = useState<PatientSummary[] | null>(null);
  const [search, setSearch] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [adding, setAdding] = useState(false);
  const [form, setForm] = useState(EMPTY);

  const load = (term = search) => api.patients(term).then(setPatients).catch((e) => setError(e.message));
  useEffect(() => { load(''); }, []);

  const create = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    try {
      const patient = await api.createPatient(form);
      onOpen(patient.id);
    } catch (err) {
      setError((err as Error).message);
    }
  };

  return (
    <div className="page">
      <div className="page-header">
        <div>
          <h1>Patients</h1>
          <p>Patients registered at this node. Records stay on this node and are never sent to the consortium.</p>
        </div>
        <div className="row">
          <input className="input" style={{ width: 220 }} placeholder="Search patient code" value={search}
                 onChange={(e) => { setSearch(e.target.value); load(e.target.value); }} />
          <button className="btn btn-primary" onClick={() => setAdding(!adding)}>{adding ? 'Cancel' : 'Register patient'}</button>
        </div>
      </div>
      <SyntheticDataNotice />
      <ErrorNotice error={error} />

      {adding && (
        <form className="card stack" onSubmit={create}>
          <h2>Register patient</h2>
          <div className="form-grid">
            <label className="field">Patient code
              <input className="input" required pattern="[A-Za-z0-9\-]{3,20}" value={form.patient_code}
                     onChange={(e) => setForm({ ...form, patient_code: e.target.value })} placeholder="e.g. P-2041" />
            </label>
            <label className="field">Sex
              <select className="input" value={form.sex} onChange={(e) => setForm({ ...form, sex: Number(e.target.value) })}>
                <option value={0}>Female</option>
                <option value={1}>Male</option>
              </select>
            </label>
            <label className="field">Year of birth
              <input className="input" type="number" min={1910} max={2000} value={form.birth_year}
                     onChange={(e) => setForm({ ...form, birth_year: Number(e.target.value) })} />
            </label>
            <label className="field">Years of education
              <input className="input" type="number" min={0} max={25} value={form.education_years}
                     onChange={(e) => setForm({ ...form, education_years: Number(e.target.value) })} />
            </label>
          </div>
          <label className="checkbox">
            <input type="checkbox" checked={form.consent_ai} onChange={(e) => setForm({ ...form, consent_ai: e.target.checked })} />
            Consents to AI-assisted assessment
          </label>
          <label className="checkbox">
            <input type="checkbox" checked={form.consent_training} onChange={(e) => setForm({ ...form, consent_training: e.target.checked })} />
            Consents to use of records for local model training
          </label>
          <div><button className="btn btn-primary" type="submit">Register and open</button></div>
        </form>
      )}

      <div className="card">
        {!patients ? <Loading /> : patients.length === 0 ? <p className="muted">No patients match.</p> : (
          <table className="table">
            <thead>
              <tr>
                <th>Patient</th><th>Sex</th><th className="num">Age</th><th className="num">Education</th>
                <th>Recorded stage</th><th className="num">Visits</th><th>Last visit</th><th>Last assessed</th>
              </tr>
            </thead>
            <tbody>
              {patients.map((p) => (
                <tr key={p.id} className="clickable" onClick={() => onOpen(p.id)}>
                  <td className="mono">{p.patient_code}</td>
                  <td>{sexLabel(p.sex)}</td>
                  <td className="num">{p.last_visit ? ageAt(p.birth_year, p.last_visit) : '-'}</td>
                  <td className="num">{p.education_years} y</td>
                  <td>{p.stage ? <Pill tone={p.stage === 'MCI' ? 'amber' : p.stage === 'AD' ? 'red' : 'green'}>{p.stage}</Pill> : '-'}</td>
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
