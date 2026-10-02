import React, { useEffect, useState } from 'react';
import { api } from '../services/api';

type Tone = 'green' | 'amber' | 'red' | 'blue' | 'grey';

const STATUS_TONES: Record<string, Tone> = {
  completed: 'green',
  released: 'green',
  active: 'blue',
  running: 'blue',
  rejected: 'red',
  failed: 'red',
  cancelled: 'amber',
  agree: 'green',
  uncertain: 'amber',
  disagree: 'red',
  elevated: 'red',
  lower: 'green',
};

export const Pill: React.FC<{ tone?: Tone; children: React.ReactNode }> = ({ tone = 'grey', children }) => (
  <span className={`pill pill-${tone}`}>{children}</span>
);

export const StatusPill: React.FC<{ status: string; label?: string }> = ({ status, label }) => (
  <Pill tone={STATUS_TONES[status] || 'grey'}>{label || status}</Pill>
);

export const ErrorNotice: React.FC<{ error: string | null }> = ({ error }) =>
  error ? <div className="notice notice-error">{error}</div> : null;

export const Loading: React.FC<{ what?: string }> = ({ what = 'Loading' }) => <p className="muted">{what}...</p>;

// Which data the hospital nodes hold, looked up once per page load.
let datasetLookup: Promise<boolean> | null = null;
const hospitalsUseAdni = () =>
  (datasetLookup ??= api.sites().then((sites) => sites.some((s) => s.dataset.startsWith('ADNI'))).catch(() => false));

export const SyntheticDataNotice: React.FC = () => {
  const [adni, setAdni] = useState(false);
  useEffect(() => { hospitalsUseAdni().then(setAdni); }, []);
  return (
    <div className="notice notice-warn small">
      {adni
        ? 'Research node: the hospital datasets are real ADNI baseline records used for training and evaluation; the patients on this node are synthetic demo patients. No result shown is a clinical finding.'
        : 'Development node: every patient and every hospital dataset here is synthetic. No result shown is a clinical finding.'}
    </div>
  );
};
