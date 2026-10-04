import React, { useEffect, useState } from 'react';
import { api } from '../services/api';
import { Run, Site } from '../types';
import { Building2 } from 'lucide-react';
import { ErrorNotice, Loading, PageHeader, Pill, SyntheticDataNotice } from '../components/Common';
import { Badge, DataStaysNotice, EmptyState } from '../components/SiteAdmin';
import { date, dateTime, pct } from '../components/format';

// A site needs attention before training when it cannot contribute labelled MCI follow-up,
// or when most of its model inputs are missing.
const MAX_MISSING_FOR_TRAINING = 0.5;

type Readiness = { tone: 'green' | 'amber' | 'blue'; label: string; reason: string };

function readiness(site: Site, running: Run | undefined): Readiness {
  if (running && running.config.site_ids.includes(site.site_id)) {
    return { tone: 'blue', label: 'Training', reason: `In ${running.run_id}, round ${running.current_round} of ${running.config.rounds}` };
  }
  if (site.records === 0) return { tone: 'amber', label: 'Needs attention', reason: 'No records available' };
  if (site.mci_with_follow_up === 0) return { tone: 'amber', label: 'Needs attention', reason: 'No MCI patients with 24-month follow-up' };
  if (site.missing_value_rate > MAX_MISSING_FOR_TRAINING) {
    return { tone: 'amber', label: 'Needs attention', reason: `${pct(site.missing_value_rate)} of values missing` };
  }
  return { tone: 'green', label: 'Ready', reason: 'Labelled follow-up available' };
}

const offline = (site: Site) => /offline|unreachable|disconnected/i.test(site.connection);

const ConnectionBadge: React.FC<{ site: Site }> = ({ site }) =>
  offline(site) ? <Badge tone="red">Offline</Badge> : <Badge tone="green">Online</Badge>;

const SiteName: React.FC<{ site: Site; showRole?: boolean }> = ({ site, showRole }) => (
  <>
    {site.name} {site.is_this_node && <Pill tone="blue">this node</Pill>}
    {site.location && <span className="sub">{site.location}</span>}
    {showRole && <span className="sub">{site.is_this_node ? 'Local node' : 'Consortium member'} · <span className="mono">{site.site_id}</span></span>}
  </>
);

const AdminSites: React.FC<{ sites: Site[]; runs: Run[] }> = ({ sites, runs }) => {
  const running = runs.find((r) => r.status === 'running');
  const runById = Object.fromEntries(runs.map((r) => [r.run_id, r]));
  const states = sites.map((s) => readiness(s, running));
  const online = sites.filter((s) => !offline(s)).length;
  const lastSync = sites.map((s) => s.last_participation?.at).filter(Boolean).sort().pop();

  return (
    <>
      <div className="stat-strip">
        <div className="stat">
          <div className="stat-label">Sites online</div>
          <div className="stat-value">{online} / {sites.length}</div>
        </div>
        <div className="stat">
          <div className="stat-label">Ready for training</div>
          <div className="stat-value">{states.filter((s) => s.label === 'Ready').length} / {sites.length}</div>
          {states.some((s) => s.label === 'Needs attention') && <div className="stat-hint">Some sites need attention</div>}
        </div>
        <div className="stat">
          <div className="stat-label">Federated training</div>
          <div className="stat-value">{running ? <Badge tone="blue">Training</Badge> : <span className="secondary">Idle</span>}</div>
          {running && <div className="stat-hint mono">{running.run_id}</div>}
        </div>
        <div className="stat">
          <div className="stat-label">Last synchronisation</div>
          <div className="stat-value" style={{ fontSize: '0.95rem' }}>{lastSync ? dateTime(lastSync) : 'Never'}</div>
        </div>
      </div>

      <div className="card">
        <div className="card-title">
          <h2>Participating sites</h2>
          <span className="small muted">Site-level statistics reported by each node</span>
        </div>
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th>Site</th><th>Connection</th><th>Dataset</th><th className="num">Records</th>
                <th className="num">MCI with 24-mo follow-up</th><th className="num">Values missing</th>
                <th>MRI / preprocessing</th><th>Last training round</th><th>Last sync</th><th>Readiness</th>
              </tr>
            </thead>
            <tbody>
              {sites.map((s, i) => {
                const last = s.last_participation ? runById[s.last_participation.run_id] : undefined;
                return (
                  <tr key={s.site_id}>
                    <td style={{ minWidth: 190 }}><SiteName site={s} showRole /></td>
                    <td className="nowrap"><ConnectionBadge site={s} /><span className="sub">{s.connection}</span></td>
                    <td className="secondary nowrap">{s.dataset}</td>
                    <td className="num">{s.records.toLocaleString()}</td>
                    <td className="num">{s.mci_with_follow_up.toLocaleString()}</td>
                    <td className="num" style={s.missing_value_rate > MAX_MISSING_FOR_TRAINING ? { color: '#fbbf24' } : undefined}>
                      {pct(s.missing_value_rate, 1)}
                    </td>
                    <td className="secondary small">{s.scanner}</td>
                    <td className="nowrap">
                      {s.last_participation ? (
                        <>
                          <Badge tone="green">Completed</Badge>
                          <span className="sub mono">{s.last_participation.run_id}</span>
                          {last && <span className="sub">{last.current_round} of {last.config.rounds} rounds</span>}
                        </>
                      ) : <span className="muted">Not yet trained</span>}
                    </td>
                    <td className="small secondary nowrap">{s.last_participation ? dateTime(s.last_participation.at) : 'Never'}</td>
                    <td className="nowrap"><Badge tone={states[i].tone}>{states[i].label}</Badge><span className="sub">{states[i].reason}</span></td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="small muted" style={{ marginTop: '0.75rem' }}>
          Ready: the site holds MCI patients with 24-month follow-up and at most {pct(MAX_MISSING_FOR_TRAINING)} of model inputs missing.
          Last sync is when the site last returned a model update in a completed run. Raw records from other hospitals are never shown here.
        </p>
      </div>

      <div className="card small secondary stack">
        <h2 style={{ color: 'var(--text)' }}>Why the sites differ</h2>
        {sites.some((s) => s.dataset.startsWith('ADNI')) ? (
          <p>
            Each node holds the baseline records of whole ADNI sites, so the nodes differ the way real centres do: scanners and
            FreeSurfer releases, the mix of diagnoses, and which participants had a lumbar puncture for CSF or a plasma p-tau217
            measurement. Volumes are put on one FreeSurfer scale, adjusted for head size and harmonised per node before training,
            using only sums that each node shares.
          </p>
        ) : (
          <p>
            The synthetic cohorts are built to have the problems real hospitals have: different scanners bias brain volumes,
            different referral patterns change the mix of diagnoses, education levels differ (which hides impairment on cognitive tests),
            and biomarkers such as CSF are often not measured. Volumes are adjusted for head size and harmonised per site before training,
            using only sums that each site shares.
          </p>
        )}
      </div>
    </>
  );
};

const ClinicianSites: React.FC<{ sites: Site[] }> = ({ sites }) => (
  <div className="card">
    <div className="card-title">
      <h2>Hospitals in the consortium</h2>
      <span className="small muted">Site-level statistics, not patient records</span>
    </div>
    <div className="table-wrap">
      <table className="table">
        <thead>
          <tr>
            <th>Site</th><th>Status</th><th>Dataset</th><th className="num">Cohort size</th>
            <th className="num">MCI with 24-mo follow-up</th><th className="num">Values missing</th><th>Last training</th>
          </tr>
        </thead>
        <tbody>
          {sites.map((s) => (
            <tr key={s.site_id}>
              <td><SiteName site={s} /></td>
              <td className="nowrap">
                <ConnectionBadge site={s} />
                <span className="sub">{s.last_participation ? 'Participating in training' : 'Not yet participated'}</span>
              </td>
              <td className="secondary">{s.dataset}</td>
              <td className="num">{s.records.toLocaleString()}</td>
              <td className="num">{s.mci_with_follow_up.toLocaleString()}</td>
              <td className="num">{pct(s.missing_value_rate, 1)}</td>
              <td className="secondary nowrap">{s.last_participation ? date(s.last_participation.at) : 'Never'}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
    <p className="small muted" style={{ marginTop: '0.75rem' }}>
      Counts are what each hospital reports about its own data. Values missing is the share of model inputs not measured,
      for example CSF biomarkers when no lumbar puncture was done.
    </p>
  </div>
);

export const SitesPage: React.FC<{ isAdmin: boolean }> = ({ isAdmin }) => {
  const [sites, setSites] = useState<Site[] | null>(null);
  const [runs, setRuns] = useState<Run[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.sites().then(setSites).catch((e) => setError(e.message));
    // Run history only adds round counts and live status for administrators.
    if (isAdmin) api.runs().then(setRuns).catch(() => undefined);
  }, [isAdmin]);

  return (
    <div className="page admin-page">
      <PageHeader icon={<Building2 size={28} />} title="Sites">
          {isAdmin
            ? 'Connection, data availability and training readiness of every hospital node in the consortium.'
            : 'Hospitals that take part in training the model used on this node.'}
      </PageHeader>
      <SyntheticDataNotice />
      <DataStaysNotice />
      {error ? <ErrorNotice error={`Could not load sites: ${error}`} /> : !sites ? <div className="card"><Loading what="Loading sites" /></div> : sites.length === 0 ? (
        <div className="card"><EmptyState title="No sites registered">Sites appear here once they join the consortium.</EmptyState></div>
      ) : isAdmin ? <AdminSites sites={sites} runs={runs} /> : <ClinicianSites sites={sites} />}
    </div>
  );
};
