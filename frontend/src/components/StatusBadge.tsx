import React from 'react';

interface StatusBadgeProps {
  status: string;
}

export const StatusBadge: React.FC<StatusBadgeProps> = ({ status }) => {
  const normalized = status.toLowerCase();

  let label = status;
  let border = '#475569';
  let bg = '#1e293b';
  let color = '#cbd5e1';

  if (normalized === 'ready' || normalized === 'completed' || normalized === 'ok') {
    bg = '#064e3b';
    border = '#047857';
    color = '#6ee7b7';
    label = normalized === 'ready' ? 'Ready' : normalized === 'completed' ? 'Completed' : 'Operational';
  } else if (normalized === 'not_implemented' || normalized === 'planned') {
    bg = '#78350f';
    border = '#b45309';
    color = '#fcd34d';
    label = normalized === 'not_implemented' ? 'Coming Soon' : 'Planned';
  } else if (normalized === 'training' || normalized === 'in_progress') {
    bg = '#1e3a8a';
    border = '#1d4ed8';
    color = '#93c5fd';
    label = 'In Progress';
  }

  return (
    <span
      style={{
        display: 'inline-block',
        padding: '0.25rem 0.65rem',
        borderRadius: '9999px',
        fontSize: '0.75rem',
        fontWeight: 600,
        textTransform: 'uppercase',
        letterSpacing: '0.05em',
        border: `1px solid ${border}`,
        backgroundColor: bg,
        color: color,
      }}
    >
      {label}
    </span>
  );
};
