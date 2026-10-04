import React from 'react';

export interface Series {
  name: string;
  color: string;
  points: Array<number | null>;
}

const COLORS = ['#60a5fa', '#34d399', '#fbbf24', '#f472b6', '#a78bfa'];
export const seriesColor = (index: number) => COLORS[index % COLORS.length];

/** Minimal line chart for round-by-round metrics (values between 0 and 1). */
export const LineChart: React.FC<{ series: Series[]; height?: number; yLabel?: string; xLabels?: string[]; xTitle?: string }> = ({
  series, height = 180, yLabel, xLabels, xTitle = 'round',
}) => {
  const width = 560;
  const pad = { left: 36, right: 12, top: 10, bottom: 24 };
  const rounds = Math.max(...series.map((s) => s.points.length), 1);
  const x = (i: number) => pad.left + (rounds === 1 ? 0 : (i / (rounds - 1)) * (width - pad.left - pad.right));
  const y = (v: number) => pad.top + (1 - v) * (height - pad.top - pad.bottom);

  return (
    <div>
      <svg viewBox={`0 0 ${width} ${height}`} style={{ width: '100%', height }} role="img" aria-label={yLabel}>
        {[0, 0.25, 0.5, 0.75, 1].map((v) => (
          <g key={v}>
            <line x1={pad.left} x2={width - pad.right} y1={y(v)} y2={y(v)} stroke="#1e293b" />
            <text x={pad.left - 6} y={y(v) + 4} fill="#64748b" fontSize="10" textAnchor="end">{v.toFixed(2)}</text>
          </g>
        ))}
        {Array.from({ length: rounds }, (_, i) => (
          <text key={i} x={x(i)} y={height - 6} fill="#64748b" fontSize="10" textAnchor="middle">
            {rounds <= 12 || i % Math.ceil(rounds / 12) === 0 ? xLabels?.[i] ?? i + 1 : ''}
          </text>
        ))}
        {series.map((s) => {
          const pts = s.points.map((v, i) => (v === null ? null : `${x(i)},${y(v)}`)).filter(Boolean);
          return (
            <g key={s.name}>
              <polyline points={pts.join(' ')} fill="none" stroke={s.color} strokeWidth="2" />
              {s.points.map((v, i) => (v === null ? null : <circle key={i} cx={x(i)} cy={y(v)} r="2.5" fill={s.color} />))}
            </g>
          );
        })}
      </svg>
      <div className="row small secondary" style={{ gap: '1rem' }}>
        {yLabel && <span>{yLabel} by {xTitle}</span>}
        {series.map((s) => (
          <span key={s.name} className="row" style={{ gap: '0.35rem' }}>
            <span style={{ width: 10, height: 3, background: s.color, display: 'inline-block' }} /> {s.name}
          </span>
        ))}
      </div>
    </div>
  );
};
