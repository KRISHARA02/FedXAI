import React from 'react';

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

export const SyntheticDataNotice: React.FC = () => (
  <div className="notice notice-warn small">
    Development node: every patient and every hospital dataset here is synthetic. No result shown is a clinical finding.
  </div>
);
