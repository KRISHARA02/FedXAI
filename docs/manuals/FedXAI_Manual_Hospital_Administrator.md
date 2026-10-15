# FedXAI user manual: Hospital administrator

For the person who runs FedXAI at one hospital. You do not need to be a programmer; you do need to know your hospital's IT and data contacts.

## 1. What your role is (and is not)

Your hospital is one of several hospitals that improve a shared Alzheimer's assessment tool together. Each month the hospitals train the tool on their own patients; only the lessons learned (never patient records) are combined into a new version.

As hospital administrator you:

- keep an eye on your hospital's **Site Agent**, a small program that checks your data, takes part in training and watches for problems;
- decide whether your hospital **takes part** in each month's training;
- see how each version of the tool performed **on your hospital's own test patients**;
- read your hospital's reports and audit records.

You do **not**:

- see patients or their records (that is the doctors' work);
- switch the tool's versions on or off for the whole network (that is the super administrator's job);
- manage other hospitals.

## 2. Signing in

1. Open the FedXAI address and enter your username (or email) and password.
2. You land on **Hospital operations** for your hospital. Your name, role and hospital are shown at the top right.
3. Press **Sign out** when you finish.

## 3. Your menu

| Menu item | What it is for |
|---|---|
| **Hospital operations** | Your hospital's Site Agent, data checks, drift monitoring and training participation |
| **Doctors** | The doctors of your hospital who can sign in: add them, remove them, set a new password |
| **Model versions** | Which version is in use at your hospital and how each version did on your patients |
| **Reports** | Your hospital's training history, data checks, Site Agent activity and audit events |

## 4. Hospital operations

The top strip gives four answers at a glance:

| Box | What it tells you |
|---|---|
| **Site Agent** | Online, or "Agent has not reported recently" (it reports every few minutes) |
| **Data readiness** | Ready, Ready with warnings, or Training blocked |
| **Training participation** | Participating, Skipping next round, or Paused |
| **Model in use** | The version doctors use at your hospital, and when it was last trained |

### Site Agent card
Shows your hospital's name, whether **Automation** is enabled, the last report ("heartbeat") and how many records your hospital holds.

- **Run checks now**: the agent checks your data immediately and reports to the network. Use it after fixing a data problem or after a data import.
- **Pause automation**: the agent keeps checking and reporting, but stops joining scheduled training by itself and stops undoing a faulty version by itself. Your manual buttons still work. Use it during maintenance or when you want to approve each step.
- **Resume automation**: back to normal.

The agent never sends patient records, never makes a diagnosis and never switches a version on.

### Training participation card
- **Skip next round**: your hospital sits out the next monthly training only, then takes part again. Example: an electronic record migration this week.
- **Pause participation**: your hospital sits out every round until you resume. Example: a longer data problem.
- **Resume participation** / **Participate in next round**: take part again.

Each of these asks you to confirm and lets you write a reason. The reason is recorded in the audit log and the network is told.

Whatever you choose, doctors at your hospital keep using the version in use; participation only affects training.

### Data readiness card
Before every training the agent checks that your data is usable. Each check shows **Passed**, **Warning** or **Blocks training**:

| Check | What it means |
|---|---|
| Data schema | The data has the expected columns |
| Records readable | The data file can be read |
| Required values | Age, sex, education and MMSE are present for enough patients |
| Impossible values | No values outside possible ranges (for example an MMSE of 42) |
| Missing values | Not too many results missing |
| Labelled patients | Enough MCI patients with a known 24-month outcome to learn from |
| Record count | The number of records has not changed unexpectedly |

If a check **blocks training**, your hospital is left out of training until it is fixed. Fix the data with your data team, then press **Run checks now**.

**Confirm record count** appears when the number of records changed a lot since the last training. If the change is genuine (for example you imported last year's patients), press it to accept the new count. If you cannot explain the change, ask your data team first.

### Drift monitoring card
"Drift" means your patients' data now looks different from when the tool was last trained: for example a new MRI scanner measuring brains slightly differently, or many more missing results.

- **No drift**: nothing to do.
- **Drift alert**: the table shows which result changed and by how much. Talk to the clinical team and your IT or radiology team. Drift never changes the tool by itself; people decide whether to retrain or roll back.
- **No baseline yet**: drift is measured from your hospital's first training onwards.

## 5. Doctors

This page lists the doctors of your hospital who can sign in: name, email (their user ID), whether access is allowed, who added them and when they last signed in.

1. To give a doctor access, type their full name, their email and a password of at least 10 characters, then press **Give access**.
2. Give the doctor their email and password yourself. They sign in with them on the normal sign-in page.
3. **Remove access** signs the doctor out at once and stops them signing in. Their patients and history are kept; **Restore access** lets them back in.
4. **New password** sets a new password when a doctor forgot theirs.

Passwords are stored encrypted: nobody can see one after it is set, not you and not the super administrator. You see and manage only your own hospital's doctors. The super administrator sees every hospital's list and can also add or remove doctors and hospital administrators.

## 6. Model versions

**Deployed at your hospital** shows the version doctors use now and when it was switched on.

The table **Versions and your hospital's evaluation** lists every version with:

| Column | Meaning |
|---|---|
| Version | The version name (for example unified-v1.3) |
| Created | When it was trained |
| Took part | Whether your hospital trained it, or it was trained by the other hospitals |
| Your result | How well it did on your hospital's test patients |
| Your epsilon | How much privacy protection your hospital's data used for it; lower means stronger protection. The network refuses versions above its limit |
| Your validation | Whether it passed the check on your hospital's patients |
| Release gate | Whether it passed the network's quality checks |
| Signature | Whether the file is the genuine, untampered version |
| Status | Active, Released, Rejected, Withdrawn or Revoked |

Versions are switched on, rolled back or revoked by the super administrator. If a version performs poorly at your hospital, tell the super administrator and quote the version name.

## 7. Reports

- **Local training**: every training run your hospital was asked to join, your hospital's result, the result your hospital would have had training alone, and the combined result.
- **Data readiness and drift**: the latest checks.
- **Local model deployment**: which version of the tool is in use at your hospital.
- **Site Agent activity**: what the agent did and when.
- **Local audit events**: actions by your staff, by your Site Agent, and actions about your hospital. Every pause, skip, confirmation and version change is recorded here.

## 8. The monthly training cycle

On the 30th of each month (28th or 29th in February) the network trains a new version:

1. Each Site Agent checks its hospital's data.
2. Hospitals that are participating and ready train on their own patients and send only what was learned.
3. The new version is checked at every hospital, including yours. It is only released if no hospital gets worse and privacy limits are kept.
4. Depending on the network's policy it is switched on automatically, or the super administrator switches it on.

Versions are named by the network in order (for example unified-v1.3, then unified-v1.4).

If a new version fails to work at your hospital, the Site Agent switches back to the previous version by itself (unless automation is paused) and records why.

## 9. Common problems and what to do

| What you see | What to do |
|---|---|
| Site Agent: "Agent has not reported recently" | Check the FedXAI server at your hospital is running and connected; then press **Run checks now**. Contact your IT team if it stays offline. |
| Data readiness: Training blocked | Read the failing check, fix the data with your data team, then **Run checks now**. |
| Record count warning | If the change is genuine press **Confirm record count**; otherwise investigate first. |
| Drift alert | Review with the clinical and imaging teams; report to the super administrator if a scanner or protocol changed. |
| Doctors say "Assessments are unavailable" | No version is switched on yet. Contact the super administrator. |
| Doctors report odd results | Collect the version name and patient details from the doctor, check drift and readiness, and report to the super administrator. |

## 10. Glossary

| Term | Meaning |
|---|---|
| Site Agent | The program at your hospital that checks data, trains locally and reports status |
| Heartbeat | The agent's regular status report |
| Federated training | Hospitals improving one shared tool without sharing patient records |
| Round / cycle | One training session / the monthly training |
| Data readiness | Whether your data is fit for training |
| Drift | Your data changing compared with the last training |
| Release gate | The quality check every new version must pass at every hospital |
| Epsilon | The measure of privacy protection used; lower is more private |
| Signature | Proof that a version file is genuine and unchanged |
| Rollback | Switching back to the previous version |
| Revoked | A version that must never be used again anywhere |
| Audit log | The tamper-evident record of every action |
