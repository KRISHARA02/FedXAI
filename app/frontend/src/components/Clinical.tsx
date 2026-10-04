import React from 'react';
import { CheckCircle2, Clock } from 'lucide-react';
import { Feedback } from '../types';
import { pct } from './format';

export const initials = (name: string) => {
  const words = name.replace(/\./g, ' ').split(/\s+/).filter(Boolean);
  return ((words[0]?.[0] ?? '') + (words.length > 1 ? words[words.length - 1][0] : '')).toUpperCase();
};

export const Avatar: React.FC<{ name: string; size?: number }> = ({ name, size = 30 }) => (
  <span className="avatar" style={{ width: size, height: size, fontSize: size * 0.38 }} aria-hidden>{initials(name)}</span>
);

/** Risk as a coloured badge: red above the model's decision threshold, amber close below it, green otherwise. */
export const riskTone = (risk: number | null | undefined, category?: string | null, threshold?: number | null) => {
  if (risk === null || risk === undefined) return 'grey';
  if (category === 'elevated') return 'red';
  if (threshold && risk >= threshold * 0.75) return 'amber';
  return 'green';
};

export const RiskBadge: React.FC<{ risk: number | null | undefined; category?: string | null; threshold?: number | null }> = ({ risk, category, threshold }) => (
  <span className={`risk-badge risk-${riskTone(risk, category, threshold)}`}>{pct(risk)}</span>
);

export const ReviewStatus: React.FC<{ feedback: Feedback | null }> = ({ feedback }) =>
  feedback
    ? <span className="review-chip done"><CheckCircle2 size={12} /> Reviewed</span>
    : <span className="review-chip pending"><Clock size={12} /> Review</span>;
