import React, { useEffect, useState } from 'react';
import { AlertCircle } from 'lucide-react';
import { api, session } from '../services/api';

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
const hospitalsUseAdni = (): Promise<boolean> => {
  if (!session.load()) return Promise.resolve(false);  // the sign-in page: site details need a session
  return (datasetLookup ??= api.sites()
    .then((sites) => sites.some((s) => s.dataset.startsWith('ADNI')))
    .catch(() => { datasetLookup = null; return false; }));  // ask again next time instead of keeping a failure
};

export const SyntheticDataNotice: React.FC = () => {
  const [adni, setAdni] = useState(false);
  useEffect(() => { hospitalsUseAdni().then(setAdni); }, []);
  return (
    <div className="notice notice-warn row">
      <AlertCircle size={16} />
      {adni ? (
        <span><strong>Research node:</strong> the hospital datasets are real ADNI baseline records used for training and
          evaluation; the patients on this node are synthetic demo patients. Results are for research evaluation only and are
          not clinical findings or medical diagnoses.</span>
      ) : (
        <span><strong>Research prototype:</strong> all patient and hospital data in this environment is synthetic. Results are for
          research evaluation only and are not clinical findings or medical diagnoses.</span>
      )}
    </div>
  );
};

/** Page title with an icon, a one-line description and optional actions on the right. */
export const PageHeader: React.FC<{ icon: React.ReactNode; title: string; children?: React.ReactNode; actions?: React.ReactNode }> = ({
  icon, title, children, actions,
}) => (
  <div className="page-header">
    <div className="row" style={{ gap: '0.85rem', flexWrap: 'nowrap', alignItems: 'flex-start' }}>
      <span className="page-icon">{icon}</span>
      <div>
        <h1>{title}</h1>
        {children && <p>{children}</p>}
      </div>
    </div>
    {actions && <div className="row">{actions}</div>}
  </div>
);

/** Compact tinted stat card (tones: blue, green, amber, violet). */
export const MiniStat: React.FC<{ tone: string; icon: React.ReactNode; label: string; value: React.ReactNode; sub?: React.ReactNode }> = ({
  tone, icon, label, value, sub,
}) => (
  <div className={`stat-card tone-${tone}`}>
    <span className="stat-icon">{icon}</span>
    <div className="stack" style={{ gap: '0.1rem', minWidth: 0 }}>
      <span className="small secondary">{label}</span>
      <span className="admin-stat-title">{value}</span>
      {sub && <span className="small secondary">{sub}</span>}
    </div>
  </div>
);

/** Segmented tab buttons. */
export function Tabs<T extends string>({ value, options, onChange }: { value: T; options: Array<[T, string]>; onChange: (v: T) => void }) {
  return (
    <div className="seg" role="tablist">
      {options.map(([id, label]) => (
        <button key={id} role="tab" aria-selected={value === id} className={value === id ? 'active' : ''} onClick={() => onChange(id)}>{label}</button>
      ))}
    </div>
  );
}
