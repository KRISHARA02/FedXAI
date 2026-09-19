import React from 'react';

interface StatusBadgeProps {
  status: string;
}

export const StatusBadge: React.FC<StatusBadgeProps> = ({ status }) => {
  const normalized = status.toLowerCase();

  let label = status;
  let dotColor = '#94a3b8';
  let border = 'rgba(255, 255, 255, 0.08)';
  let bg = '#161e2e';
  let color = '#cbd5e1';

  if (normalized === 'ready' || normalized === 'completed' || normalized === 'ok') {
    bg = 'rgba(16, 185, 129, 0.1)';
    border = 'rgba(16, 185, 129, 0.25)';
    color = '#34d399';
    dotColor = '#10b981';
    label = normalized === 'ready' ? 'Operational' : normalized === 'completed' ? 'Verified' : 'Active';
  } else if (normalized === 'not_implemented' || normalized === 'planned') {
    bg = 'rgba(245, 158, 11, 0.1)';
    border = 'rgba(245, 158, 11, 0.25)';
    color = '#fbbf24';
    dotColor = '#f59e0b';
    label = normalized === 'not_implemented' ? 'Scheduled' : 'Planned';
  } else if (normalized === 'training' || normalized === 'in_progress') {
    bg = 'rgba(37, 99, 235, 0.12)';
    border = 'rgba(59, 130, 246, 0.28)';
    color = '#60a5fa';
    dotColor = '#3b82f6';
    label = 'Executing';
  }

  return (
    <span
      style={{
        display: 'inline-flex',
        alignItems: 'center',
        gap: '0.35rem',
        padding: '0.2rem 0.55rem',
        borderRadius: '4px',
        fontSize: '0.72rem',
        fontWeight: 500,
        letterSpacing: '0.01em',
        border: `1px solid ${border}`,
        backgroundColor: bg,
        color: color,
        whiteSpace: 'nowrap',
      }}
    >
      <span
        style={{
          width: '5px',
          height: '5px',
          borderRadius: '50%',
          backgroundColor: dotColor,
        }}
      />
      {label}
    </span>
  );
};
