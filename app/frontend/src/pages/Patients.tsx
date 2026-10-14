import React, { useEffect, useState } from 'react';
import { api } from '../services/api';
import { HospitalPatient, PatientSummary } from '../types';
import { ErrorNotice, Loading, Pill, SyntheticDataNotice } from '../components/Common';
import { NewPatientForm } from '../components/NewPatient';
import { ageAt, date, dateTime, sexLabel, STAGE_LABELS } from '../components/format';

export const PatientsPage: React.FC<{ onOpen: (id: number) => void }> = ({ onOpen }) => {
  const [patients, setPatients] = useState<PatientSummary[] | null>(null);
  const [search, setSearch] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [adding, setAdding] = useState(false);
  const [hospitalSearch, setHospitalSearch] = useState('');
  const [hospital, setHospital] = useState<HospitalPatient[] | null>(null);
  const [busy, setBusy] = useState(false);

  const load = (term = search) => api.patients(term).then(setPatients).catch((e) => setError(e.message));
  useEffect(() => { load(''); }, []);

  const searchHospital = () => {
    setError(null);
    api.hospitalPatients(hospitalSearch).then(setHospital).catch((e) => setError(e.message));
  };
  const addToLog = (p: HospitalPatient) => {
    setBusy(true);
    setError(null);
    api.enrollHospitalPatient(p.fhir_id).then((patient) => onOpen(patient.id))
      .catch((e) => setError(e.message)).finally(() => setBusy(false));
  };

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

      <div className="card stack">
        <h3>Find a patient in the hospital records</h3>
        <p className="small muted">Patients registered at the hospital desk. Adding one to your log brings in their details;
          their vitals, lab results, test scores and MRI measurements are imported at each visit.</p>
        <form className="row" onSubmit={(e) => { e.preventDefault(); searchHospital(); }}>
          <input className="input" style={{ width: 300 }} placeholder="Name or MRN" value={hospitalSearch}
                 onChange={(e) => setHospitalSearch(e.target.value)} />
          <button className="btn" type="submit" disabled={hospitalSearch.trim().length < 2}>Search hospital</button>
        </form>
        {hospital && (hospital.length === 0 ? <p className="muted small">No hospital patient matches.</p> : (
          <table className="table">
            <thead><tr><th>MRN</th><th>Name</th><th className="num">Born</th><th>Sex</th><th /></tr></thead>
            <tbody>
              {hospital.map((p) => (
                <tr key={p.fhir_id}>
                  <td className="mono">{p.mrn}</td>
                  <td>{p.name}</td>
                  <td className="num">{p.birth_year ?? '-'}</td>
                  <td>{sexLabel(p.sex)}</td>
                  <td className="num">
                    {p.patient_id
                      ? <button className="btn btn-small" onClick={() => onOpen(p.patient_id!)}>Open</button>
                      : <button className="btn btn-primary btn-small" disabled={busy} onClick={() => addToLog(p)}>Add to my log</button>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        ))}
      </div>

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
