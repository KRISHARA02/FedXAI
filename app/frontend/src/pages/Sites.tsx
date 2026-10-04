import React, { useEffect, useState } from 'react';
import { api } from '../services/api';
import { Site } from '../types';
import { Activity, Building2, Database, Info, Server, Users } from 'lucide-react';
import { ErrorNotice, Loading, MiniStat, PageHeader, Pill, SyntheticDataNotice } from '../components/Common';
import { dateTime, pct } from '../components/format';

export const SitesPage: React.FC = () => {
  const [sites, setSites] = useState<Site[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => { api.sites().then(setSites).catch((e) => setError(e.message)); }, []);

  return (
    <div className="page admin-page">
      <PageHeader icon={<Building2 size={28} />} title="Sites">
        Hospitals in the consortium. Figures are counts each site reports about its own data; the records themselves stay at the site.
      </PageHeader>
      <SyntheticDataNotice />
      <ErrorNotice error={error} />
      {sites && (
        <div className="grid-4">
          <MiniStat tone="blue" icon={<Building2 size={20} />} label="Participating sites" value={sites.length}
                    sub={sites.map((s) => s.name.split(' - ')[0]).join(', ')} />
          <MiniStat tone="violet" icon={<Users size={20} />} label="Records held at the sites" value={sites.reduce((n, s) => n + s.records, 0).toLocaleString()}
                    sub="never leave their hospital" />
          <MiniStat tone="green" icon={<Activity size={20} />} label="MCI followed 24 months" value={sites.reduce((n, s) => n + s.mci_with_follow_up, 0).toLocaleString()}
                    sub="usable for the progression model" />
          <MiniStat tone="amber" icon={<Database size={20} />} label="Values missing (average)"
                    value={pct(sites.reduce((n, s) => n + s.missing_value_rate, 0) / Math.max(sites.length, 1))} sub="handled by missing-value flags" />
        </div>
      )}
      <div className="card">
        <div className="card-title"><h2><Server size={18} /> Consortium members</h2></div>
        {!sites ? <Loading /> : (
          <table className="table">
            <thead>
              <tr>
                <th>Site</th><th>Connection</th><th>MRI scanner</th><th className="num">Records</th>
                <th className="num">Mild impairment, followed 24 months</th><th className="num">Values missing</th><th>Dataset</th><th>Last training round</th>
              </tr>
            </thead>
            <tbody>
              {sites.map((s) => (
                <tr key={s.site_id}>
                  <td>{s.name} {s.is_this_node && <Pill tone="blue">this node</Pill>}<div className="small muted">{s.location}</div></td>
                  <td><Pill tone={s.is_this_node ? 'green' : 'blue'}>{s.connection}</Pill></td>
                  <td className="secondary">{s.scanner}</td>
                  <td className="num">{s.records}</td>
                  <td className="num">{s.mci_with_follow_up}</td>
                  <td className="num">{pct(s.missing_value_rate)}</td>
                  <td><Pill tone="amber">{s.dataset}</Pill></td>
                  <td className="secondary">
                    {s.last_participation ? <>{dateTime(s.last_participation.at)} <span className="mono small">({s.last_participation.run_id})</span></> : 'never'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
      <div className="card small secondary stack">
        <h2 className="row" style={{ color: 'var(--text)', gap: '0.5rem' }}><Info size={18} /> Why the sites differ</h2>
        {sites?.some((s) => s.dataset.startsWith('ADNI')) ? (
          <p>
            Each node holds the baseline records of whole ADNI sites, so the nodes differ the way real centres do: scanners and
            FreeSurfer releases, the mix of diagnoses, and which participants had a lumbar puncture for CSF. Plasma p-tau217 is
            not in the ADNI tables used here, so it is always missing. Volumes are put on one FreeSurfer scale, adjusted for head
            size and harmonised per node before training, using only sums that each node shares.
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
    </div>
  );
};
