import React, { useEffect, useState } from 'react';
import { Run, Site } from '../types';
import { date, fmt, headlineMetric, METRIC_LABELS, pct } from './format';

const W = 760;
const H = 400;
const CX = W / 2;
const CY = H / 2;
const CLOUD = { y: 68, w: 240, h: 64 };
const NODE = { y: 326, w: 196, h: 74 };

type Hover = { kind: 'site'; site: Site } | { kind: 'global' } | null;

const shortName = (name: string) => name.split(' - ')[0];
const siteType = (name: string) => name.split(' - ')[1] || '';

/** The four stages of one monthly cycle; the last one feeds the first. */
const STAGES = [
  { title: 'Same model at every hospital', text: 'The cloud sends the current general model to each hospital, so every site starts from the same model.' },
  { title: 'Local training', text: 'Each hospital trains its own copy on its own patients. Patient records never leave the hospital.' },
  { title: 'Updates to the cloud', text: 'Each hospital sends only what its model learned, and how many patients it trained on, to the cloud.' },
  { title: 'New general model', text: 'The cloud combines the updates into a new general model, which works for patients who move between regions. It then goes back to the hospitals.' },
];
const STEP_MS = 2600;

/** The monthly federated cycle: general model down to the hospitals, local training, updates back up. */
export const FederationGraph: React.FC<{ sites: Site[]; run: Run | null; nextCycle?: string | null }> = ({ sites, run, nextCycle }) => {
  const [hover, setHover] = useState<Hover>(null);
  const [stage, setStage] = useState(0);
  const running = run?.status === 'running';
  const metric = headlineMetric(run?.config.task || 'progression');
  const lastRound = run?.rounds[run.rounds.length - 1];
  const participating = (id: string) => !running || run!.config.site_ids.includes(id);

  useEffect(() => {
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return undefined;
    const id = window.setTimeout(() => setStage((s) => (s + 1) % STAGES.length), STEP_MS);
    return () => window.clearTimeout(id);
  }, [stage]); // a click restarts the timer, so the chosen stage stays up for a full step

  const positions = sites.map((_, i) => ({ x: (W * (i + 0.5)) / sites.length, y: NODE.y }));
  const nodeW = Math.min(NODE.w, W / sites.length - 12); // ponytail: labels get tight beyond ~5 hospitals
  const cloudX = (x: number) => CX + (x - CX) * 0.3; // where a hospital's links meet the cloud box

  // Down: cloud -> hospital (left of the pair). Up: hospital -> cloud (right of the pair).
  const downPath = (x: number) => {
    const sx = cloudX(x) - 12, sy = CLOUD.y + CLOUD.h / 2, ex = x - 22, ey = NODE.y - NODE.h / 2 - 4;
    return `M${sx},${sy} C${sx},${sy + 90} ${ex},${ey - 90} ${ex},${ey}`;
  };
  const upPath = (x: number) => {
    const sx = x + 22, sy = NODE.y - NODE.h / 2, ex = cloudX(x) + 12, ey = CLOUD.y + CLOUD.h / 2 + 4;
    return `M${sx},${sy} C${sx},${sy - 90} ${ex},${ey + 90} ${ex},${ey}`;
  };

  const tipStyle = (x: number, y: number): React.CSSProperties => ({
    left: `${(x / W) * 100}%`,
    top: `${(y / H) * 100}%`,
    transform: y < CY ? 'translate(-50%, 34px)' : 'translate(-50%, calc(-100% - 34px))',
  });

  const siteTip = (site: Site) => {
    const roundStats = lastRound?.sites.find((s) => s.site_id === site.site_id);
    const final = run?.sites?.[site.site_id];
    const value = (final?.[metric] ?? roundStats?.[metric]) as number | null | undefined;
    return (
      <>
        <strong>{site.name}</strong>
        <div className="muted">{site.location}</div>
        <dl>
          <dt>Connection</dt><dd>{site.connection}</dd>
          <dt>MRI scanner</dt><dd>{site.scanner}</dd>
          <dt>Patient records</dt><dd>{site.records} (stay at the site)</dd>
          <dt>Values missing</dt><dd>{pct(site.missing_value_rate)}</dd>
          {running && !participating(site.site_id) && <><dt>This cycle</dt><dd>not taking part</dd></>}
          {roundStats && <>
            <dt>Training samples</dt><dd>{roundStats.num_samples}</dd>
            <dt>Train loss (round {lastRound!.round})</dt><dd>{fmt(roundStats.train_loss as number)}</dd>
          </>}
          {value !== undefined && value !== null && <><dt>Held-out {METRIC_LABELS[metric]}</dt><dd>{fmt(value)}</dd></>}
          {final && final.epsilon !== undefined && <><dt>Privacy budget ε</dt><dd>{final.epsilon === null ? 'no DP' : fmt(final.epsilon, 2)}</dd></>}
        </dl>
      </>
    );
  };

  const globalTip = () => (
    <>
      <strong>General model (cloud)</strong>
      <div className="muted">Combines the hospitals' updates into one model and sends it back to them; never sees patient records.</div>
      {run ? (
        <dl>
          <dt>Run</dt><dd className="mono">{run.run_id}</dd>
          <dt>Status</dt><dd>{run.status}{running ? ` (round ${run.current_round} of ${run.config.rounds})` : ''}</dd>
          <dt>Task</dt><dd>{run.config.task}</dd>
          {run.model_version && <><dt>Model version</dt><dd className="mono">{run.model_version} ({run.model_status})</dd></>}
          {lastRound?.consortium[metric] != null && <><dt>Consortium {METRIC_LABELS[metric]}</dt><dd>{fmt(lastRound.consortium[metric])}</dd></>}
        </dl>
      ) : <div className="muted">No training run yet.</div>}
    </>
  );

  const hoverProps = (h: Hover) => ({
    tabIndex: 0,
    onMouseEnter: () => setHover(h),
    onMouseLeave: () => setHover(null),
    onFocus: () => setHover(h),
    onBlur: () => setHover(null),
  });

  return (
    <div className="fed-graph">
      <svg viewBox={`0 0 ${W} ${H}`} role="img"
           aria-label="Monthly federated cycle: the cloud sends the general model to each hospital, each hospital trains locally, and only model updates return to the cloud">
        <defs>
          <marker id="fed-arrow-down" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" className="fed-arrow-down" />
          </marker>
          <marker id="fed-arrow-up" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" className="fed-arrow-up" />
          </marker>
        </defs>

        {sites.map((site, i) => {
          const on = participating(site.site_id);
          return (
            <g key={site.site_id} className={on ? '' : 'off'}>
              <path d={downPath(positions[i].x)} markerEnd="url(#fed-arrow-down)"
                    className={`fed-link down ${on && stage === 0 ? 'active' : ''}`} />
              <path d={upPath(positions[i].x)} markerEnd="url(#fed-arrow-up)"
                    className={`fed-link up ${on && stage === 2 ? 'active' : ''}`} />
            </g>
          );
        })}

        <g className={`fed-hub ${stage === 3 || running ? 'active' : ''}`} {...hoverProps({ kind: 'global' })}>
          <rect x={CX - CLOUD.w / 2} y={CLOUD.y - CLOUD.h / 2} width={CLOUD.w} height={CLOUD.h} rx={CLOUD.h / 2} />
          <text x={CX} y={CLOUD.y - 6} textAnchor="middle" className="fed-title">General model (cloud)</text>
          <text x={CX} y={CLOUD.y + 13} textAnchor="middle" className="fed-sub">
            {running ? `round ${run!.current_round}/${run!.config.rounds}` : run?.model_version || 'not trained yet'}
          </text>
        </g>

        {sites.map((site, i) => {
          const { x, y } = positions[i];
          const on = participating(site.site_id);
          return (
            <g key={site.site_id} className={`fed-node ${on ? 'on' : 'off'} ${on && stage === 1 ? 'training' : ''}`}
               {...hoverProps({ kind: 'site', site })}>
              <rect x={x - nodeW / 2} y={y - NODE.h / 2} width={nodeW} height={NODE.h} rx={8} />
              <text x={x} y={y - 14} textAnchor="middle" className="fed-title">
                {shortName(site.name)}{site.is_this_node ? ' (this node)' : ''}
              </text>
              <text x={x} y={y + 3} textAnchor="middle" className="fed-sub">{site.location || siteType(site.name)}</text>
              <text x={x} y={y + 21} textAnchor="middle" className="fed-sub">
                {on ? `local model · ${site.records} patients` : 'not taking part'}
              </text>
            </g>
          );
        })}
      </svg>

      {hover && (
        <div className="fed-tip" role="tooltip"
             style={hover.kind === 'global' ? tipStyle(CX, CLOUD.y) : tipStyle(positions[sites.indexOf(hover.site)].x, positions[sites.indexOf(hover.site)].y)}>
          {hover.kind === 'global' ? globalTip() : siteTip(hover.site)}
        </div>
      )}

      <div className="fed-legend small secondary">
        <span><i className="swatch down" /> general model sent to each hospital</span>
        <span><i className="swatch up" /> model updates only, no patient data</span>
      </div>

      <ol className="fed-steps">
        {STAGES.map((st, i) => (
          <li key={st.title}>
            <button type="button" className={stage === i ? 'active' : ''} onClick={() => setStage(i)} aria-pressed={stage === i}>
              <span className="fed-step-num">{i + 1}</span>{st.title}
            </button>
          </li>
        ))}
      </ol>
      <p className="small secondary" style={{ margin: 0 }} aria-live="polite">{STAGES[stage].text}</p>
      <p className="small muted" style={{ margin: 0 }}>
        The cycle repeats on the 30th of every month (the last day in February)
        {nextCycle ? <>; next cycle {date(nextCycle)}</> : null}. Hover over or tab to a hospital or the cloud for details.
      </p>
    </div>
  );
};
