import React, { useRef, useState } from 'react';
import { ScanLine, UserPlus, X } from 'lucide-react';
import { api } from '../services/api';
import { Patient } from '../types';
import { ErrorNotice } from './Common';

const EMPTY = { patient_code: '', full_name: '', birth_year: 1955, sex: 0, education_years: 12 };

/**
 * Register a patient: typed in, or pre-filled from the header of a DICOM scan. Pre-filled fields are marked
 * so the clinician checks them before saving. AI-assisted assessment and local training apply automatically.
 */
export const NewPatientForm: React.FC<{ onCreated: (patient: Patient) => void; onCancel?: () => void }> = ({ onCreated, onCancel }) => {
  const [form, setForm] = useState(EMPTY);
  const [filled, setFilled] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const zip = useRef<HTMLInputElement>(null);

  const fromScan = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    setBusy(true);
    setError(null);
    try {
      const details = await api.patientDetailsFromScan(file);
      const found = Object.entries(details).filter(([, v]) => v !== null) as Array<[keyof typeof EMPTY, string | number]>;
      if (found.length === 0) setError('The scan header has no patient details (it may have been anonymised). Enter them by hand.');
      setForm((f) => ({ ...f, ...Object.fromEntries(found) }));
      setFilled(found.map(([k]) => k));
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      onCreated(await api.createPatient(form));
    } catch (err) {
      setError((err as Error).message);
      setBusy(false);
    }
  };

  const mark = (field: string) => (filled.includes(field) ? ' prefilled' : '');

  return (
    <form className="stack" onSubmit={submit}>
      <div className="row" style={{ justifyContent: 'space-between' }}>
        <h2 className="row" style={{ gap: '0.5rem' }}><UserPlus size={18} /> New patient</h2>
        {onCancel && <button type="button" className="btn btn-small" onClick={onCancel} aria-label="Close"><X size={14} /></button>}
      </div>
      <div className="well row" style={{ justifyContent: 'space-between' }}>
        <span className="small secondary">Enter the details by hand, or fill them from the patient's MRI scan (a .zip of DICOM files).</span>
        <button type="button" className="btn btn-small" disabled={busy} onClick={() => zip.current?.click()}>
          <ScanLine size={14} /> {busy ? 'Reading...' : 'Fill from a scan'}
        </button>
        <input ref={zip} type="file" accept=".zip,application/zip" hidden onChange={fromScan} />
      </div>
      {filled.length > 0 && (
        <div className="notice notice-info small">Filled from the scan header: check the highlighted fields before saving.</div>
      )}
      <div className="form-grid">
        <label className="field">Patient code
          <input className={`input${mark('patient_code')}`} required pattern="[A-Za-z0-9\-]{3,20}" value={form.patient_code} autoFocus
                 onChange={(e) => setForm({ ...form, patient_code: e.target.value })} placeholder="e.g. P-2041" />
        </label>
        <label className="field">Patient name
          <input className={`input${mark('full_name')}`} required minLength={2} maxLength={100} value={form.full_name}
                 onChange={(e) => setForm({ ...form, full_name: e.target.value })} placeholder="e.g. Asha Verma" />
        </label>
        <label className="field">Year of birth
          <input className={`input${mark('birth_year')}`} type="number" min={1910} max={2000} value={form.birth_year}
                 onChange={(e) => setForm({ ...form, birth_year: Number(e.target.value) })} />
          <span className="small muted">Age {new Date().getFullYear() - form.birth_year}</span>
        </label>
        <label className="field">Sex
          <select className={`input${mark('sex')}`} value={form.sex} onChange={(e) => setForm({ ...form, sex: Number(e.target.value) })}>
            <option value={0}>Female</option>
            <option value={1}>Male</option>
          </select>
        </label>
        <label className="field">Years of education
          <input className="input" type="number" min={0} max={25} value={form.education_years}
                 onChange={(e) => setForm({ ...form, education_years: Number(e.target.value) })} />
          <span className="small muted">Used by the model to read cognitive test scores.</span>
        </label>
      </div>
      <ErrorNotice error={error} />
      <div className="row">
        <button className="btn btn-primary" type="submit" disabled={busy}>Register and open</button>
        {onCancel && <button className="btn" type="button" onClick={onCancel}>Cancel</button>}
      </div>
    </form>
  );
};

/** The form in a dialog, for registering without leaving the current page. */
export const NewPatientDialog: React.FC<{ onCreated: (patient: Patient) => void; onClose: () => void }> = ({ onCreated, onClose }) => (
  <div className="dialog-backdrop" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose(); }}
       onKeyDown={(e) => { if (e.key === 'Escape') onClose(); }} role="dialog" aria-modal="true" aria-label="New patient">
    <div className="card dialog">
      <NewPatientForm onCreated={onCreated} onCancel={onClose} />
    </div>
  </div>
);
