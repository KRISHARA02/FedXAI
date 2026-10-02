import React, { useEffect, useState } from 'react';
import { api } from '../services/api';
import { Site } from '../types';
import { ErrorNotice, Loading, Pill, SyntheticDataNotice } from '../components/Common';
import { dateTime, pct } from '../components/format';

export const SitesPage: React.FC = () => {
  const [sites, setSites] = useState<Site[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => { api.sites().then(setSites).catch((e) => setError(e.message)); }, []);

  return (
    <div className="page">
      <div className="page-header">
        <div>
          <h1>Sites</h1>
          <p>Hospitals in the consortium. Figures are counts each site reports about its own data; the records themselves stay at the site.</p>
        </div>
      </div>
      <SyntheticDataNotice />
      <ErrorNotice error={error} />
      <div className="card">
        {!sites ? <Loading /> : (
          <table className="table">
            <thead>
              <tr>
                <th>Site</th><th>Connection</th><th>MRI scanner</th><th className="num">Records</th>
                <th className="num">MCI with 24-month follow-up</th><th className="num">Values missing</th><th>Dataset</th><th>Last training round</th>
              </tr>
            </thead>
            <tbody>
              {sites.map((s) => (
                <tr key={s.site_id}>
                  <td>{s.name} {s.is_this_node && <Pill tone="blue">this node</Pill>}</td>
                  <td className="secondary">{s.connection}</td>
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
        <h2 style={{ color: 'var(--text)' }}>Why the sites differ</h2>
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
