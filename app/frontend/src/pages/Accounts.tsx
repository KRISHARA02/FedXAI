import React, { useCallback, useEffect, useState } from 'react';
import { KeyRound, UserPlus, UserCog } from 'lucide-react';
import { api } from '../services/api';
import { Account, User } from '../types';
import { ErrorNotice, Loading, PageHeader } from '../components/Common';
import { Badge, ConfirmDialog, EmptyState, Section } from '../components/SiteAdmin';
import { dateTime } from '../components/format';

const ROLE_LABEL: Record<Account['role'], string> = { HOSPITAL_ADMIN: 'Hospital administrator', CLINICIAN: 'Doctor' };

type Pending = { account: Account; kind: 'remove' | 'restore' | 'password' };

/** Who can access the platform, hospital by hospital. The super administrator manages every hospital's
 *  administrators and doctors; a hospital administrator manages their own hospital's doctors. */
export const AccountsPage: React.FC<{ user: User }> = ({ user }) => {
  const isSuper = user.role === 'SUPER_ADMIN';
  const [hospitals, setHospitals] = useState<Record<string, string>>({});
  const [accounts, setAccounts] = useState<Account[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [form, setForm] = useState({ email: '', full_name: '', password: '', role: 'CLINICIAN' as Account['role'], hospital_id: '' });
  const [formError, setFormError] = useState<string | null>(null);
  const [added, setAdded] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [pending, setPending] = useState<Pending | null>(null);
  const [newPassword, setNewPassword] = useState('');

  const load = useCallback(() => {
    api.accounts().then((r) => { setHospitals(r.hospitals); setAccounts(r.accounts); }).catch((e) => setError(e.message));
  }, []);
  useEffect(load, [load]);

  const set = (key: keyof typeof form) => (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) =>
    setForm({ ...form, [key]: e.target.value });

  const add = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setFormError(null);
    try {
      const created = await api.createAccount({
        email: form.email, full_name: form.full_name, password: form.password,
        role: isSuper ? form.role : 'CLINICIAN', hospital_id: isSuper ? form.hospital_id : undefined,
      });
      setAdded(`${created.full_name} can now sign in with ${created.email} and the password you set.`);
      setForm({ ...form, email: '', full_name: '', password: '' });
      load();
    } catch (err) {
      setFormError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const confirm = async () => {
    if (!pending) return;
    setBusy(true);
    try {
      await api.changeAccount(pending.account.id, pending.kind === 'password' ? { password: newPassword } : { active: pending.kind === 'restore' });
      setPending(null);
      setNewPassword('');
      load();
    } catch (err) {
      setError((err as Error).message);
      setPending(null);
    } finally {
      setBusy(false);
    }
  };

  const manageable = (a: Account) => a.email !== user.username && (isSuper || a.role === 'CLINICIAN');
  const siteIds = isSuper ? Object.keys(hospitals) : [user.hospital_id!];

  return (
    <div className="stack">
      <PageHeader icon={<UserCog size={20} />} title="Platform access">
        {isSuper
          ? 'Every hospital\'s administrators and doctors who can sign in. Add or remove them hospital by hospital.'
          : 'The doctors of your hospital who can sign in. Give each one an email and a password, or remove their access.'}
      </PageHeader>
      <ErrorNotice error={error} />

      <Section title={isSuper ? 'Add an administrator or doctor' : 'Add a doctor'}>
        <form className="card stack" onSubmit={add}>
          <div className="row" style={{ gap: '0.75rem', alignItems: 'flex-end' }}>
            {isSuper && (
              <>
                <label className="field">Hospital
                  <select className="input" value={form.hospital_id} onChange={set('hospital_id')} required>
                    <option value="">Choose...</option>
                    {Object.entries(hospitals).map(([id, name]) => <option key={id} value={id}>{name}</option>)}
                  </select>
                </label>
                <label className="field">Role
                  <select className="input" value={form.role} onChange={set('role')}>
                    <option value="CLINICIAN">Doctor</option>
                    <option value="HOSPITAL_ADMIN">Hospital administrator</option>
                  </select>
                </label>
              </>
            )}
            <label className="field">Full name
              <input className="input" value={form.full_name} onChange={set('full_name')} required maxLength={100} />
            </label>
            <label className="field">Email (their user ID)
              <input className="input" type="email" value={form.email} onChange={set('email')} required maxLength={64} autoComplete="off" />
            </label>
            <label className="field">Password (at least 10 characters)
              <input className="input" type="password" value={form.password} onChange={set('password')} required minLength={10} maxLength={128} autoComplete="new-password" />
            </label>
            <button className="btn btn-primary" type="submit" disabled={busy}><UserPlus size={15} /> Give access</button>
          </div>
          <ErrorNotice error={formError} />
          {added && <div className="notice notice-info small">{added}</div>}
          <p className="small muted">
            Passwords are stored encrypted and cannot be viewed by anyone, including the super administrator. Pass the
            password to the person yourself; if it is forgotten, set a new one below.
          </p>
        </form>
      </Section>

      {!accounts ? <Loading what="Loading accounts" /> : siteIds.map((siteId) => {
        const rows = accounts.filter((a) => a.hospital_id === siteId);
        return (
          <Section key={siteId} title={hospitals[siteId] || siteId}
            hint={`${rows.filter((a) => a.active).length} with access`}>
            {rows.length === 0 ? <EmptyState title="Nobody has access yet." /> : (
              <div className="card table-wrap">
                <table className="table">
                  <thead>
                    <tr><th>Name</th><th>Email / user ID</th><th>Role</th><th>Access</th><th>Added by</th><th>Last sign-in</th><th /></tr>
                  </thead>
                  <tbody>
                    {rows.map((a) => (
                      <tr key={a.id}>
                        <td>{a.full_name}</td>
                        <td className="mono">{a.email}</td>
                        <td>{ROLE_LABEL[a.role]}</td>
                        <td>{a.active ? <Badge tone="green">Allowed</Badge> : <Badge tone="grey">Removed</Badge>}</td>
                        <td>{a.created_by || 'set up with the platform'}</td>
                        <td>{a.last_sign_in ? dateTime(a.last_sign_in) : 'Never'}</td>
                        <td>
                          {manageable(a) && (
                            <div className="row" style={{ gap: '0.4rem', flexWrap: 'nowrap' }}>
                              <button className="btn btn-small" onClick={() => setPending({ account: a, kind: 'password' })}>
                                <KeyRound size={13} /> New password
                              </button>
                              <button className="btn btn-small" onClick={() => setPending({ account: a, kind: a.active ? 'remove' : 'restore' })}>
                                {a.active ? 'Remove access' : 'Restore access'}
                              </button>
                            </div>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Section>
        );
      })}

      {pending && (
        <ConfirmDialog
          title={pending.kind === 'password' ? `New password for ${pending.account.full_name}`
            : pending.kind === 'remove' ? `Remove ${pending.account.full_name}'s access?` : `Restore ${pending.account.full_name}'s access?`}
          confirmLabel={pending.kind === 'password' ? 'Set password' : pending.kind === 'remove' ? 'Remove access' : 'Restore access'}
          busy={busy}
          confirmDisabled={pending.kind === 'password' && newPassword.length < 10}
          onConfirm={confirm}
          onCancel={() => { setPending(null); setNewPassword(''); }}
        >
          {pending.kind === 'password' ? (
            <label className="field">New password (at least 10 characters)
              <input className="input" type="password" value={newPassword} onChange={(e) => setNewPassword(e.target.value)} minLength={10} maxLength={128} autoComplete="new-password" />
            </label>
          ) : (
            <p>
              {pending.kind === 'remove'
                ? `${pending.account.email} will be signed out and can no longer sign in. Their records and history are kept.`
                : `${pending.account.email} can sign in again with their existing password.`}
            </p>
          )}
        </ConfirmDialog>
      )}
    </div>
  );
};
