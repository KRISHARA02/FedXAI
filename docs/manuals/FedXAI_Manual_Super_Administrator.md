# FedXAI user manual: Super administrator

For the person who governs the whole FedXAI network of hospitals. You do not need to be a programmer, but you are responsible for which version of the tool every hospital uses.

## 1. What your role is

FedXAI is shared by several hospitals. Each hospital keeps its patients' records; once a month the hospitals train the Alzheimer's assessment tool on their own data and only what was learned is combined into a new version (this is called **federated training**).

As super administrator you:

- add, disable and re-enable hospitals in the network;
- set the network's rules (privacy limit, quality limit, automatic switching on);
- review each new version and **switch it on** (activate), **roll it back** or **revoke** it;
- read network-wide reports and the audit log.

You **never** see patient records; no screen shows them to you. Each hospital's own administrator runs that hospital's Site Agent and decides whether it takes part in training.

## 2. Signing in

Open the FedXAI address, enter your username (or email) and password and press **Sign in**. You land on **Overview**. Press **Sign out** when you finish.

## 3. Your menu

| Menu item | What it is for |
|---|---|
| **Overview** | The whole network at a glance and shortcuts |
| **Federated training** | The hospitals in the monthly training, how a round works, adding or removing a hospital |
| **General model training** | The history of every training cycle, downloadable |
| **Sites** | Every hospital's status, the network's rules, disabling and enabling hospitals |
| **Platform access** | Who can sign in at each hospital: add or remove hospital administrators and doctors |
| **Model versions** | Every version of the tool: checks, activation, rollback, revocation |
| **Reports** | Network reports, training run reports and the audit log |

## 4. Overview

- **Shortcuts** at the top open the main pages (Start federated training, General model training, Manage sites, Review model versions, Run reports and audit log).
- **Site health**: each hospital's connection, training participation, last training and its latest result.
- **Model release pipeline** and **Model registry**: the latest versions, whether they passed the checks, and which is active. **Review candidate** opens a version waiting for you.
- **Per-site validation results**: how the latest version did at each hospital.
- **Safety status**: privacy protection, the data-leaving check ("egress guard"), version signing, rollback readiness and the audit log ("entries verified" means the log has not been tampered with).
- **Recent audit activity** and **User activity**: the latest actions and sign-ins.

## 5. Federated training

- **Hospitals**: every hospital in the monthly cycle. Click one to see its recent results and training activity.
- **+ Add hospital**: enter its name and location. (In this prototype a new hospital gets synthetic patients.)
- **Remove**: take a hospital out of the monthly cycle. Its data stays at the hospital and nothing is deleted. **Add back** returns it.
- **How one round works**: an illustrated explanation of what is sent to the network and what stays at the hospital. Useful when explaining FedXAI to hospital management.
- **Monthly training cycle**: when the last cycle ran and when the next is due.

Training runs on its own every month (see section 11). The **Start federated training** shortcut opens this page; an extra, unscheduled run is started by the platform team.

## 6. General model training

A table of every training cycle: when it started, who or what started it, the hospitals that took part, the number of rounds, the result and the version it produced. **Download activity (CSV)** saves the table for a spreadsheet.

## 7. Sites

The top strip counts Site Agents online, hospitals ready for training, hospitals participating next round, and drift alerts.

**Hospitals table**: for each hospital its status, Site Agent, data readiness, drift, participation, the version in use and last successful training. Click a row for details (latest agent report, data readiness, drift, record counts).

- **Disable** (in Actions): leaves the hospital out of every training round until enabled again. Data stays at the hospital; the change goes in the audit log. Disabled hospitals are listed below with **Enable**.
- **Add hospital**: as in section 5.

**Federation policy** applies to every training run. **Change policy** lets you set:

| Setting | Plain meaning |
|---|---|
| Privacy budget (largest epsilon per hospital) | How much privacy protection every hospital must keep. Lower is more private and usually slightly less accurate. You can only tighten it below the platform limit. |
| Release-gate tolerance | The largest drop in quality allowed at any hospital before a new version is refused. Smaller is stricter. |
| Activate a scheduled run's model automatically | On: a monthly version that passes every check is switched on by itself. Off: it waits for you. |

Press **Save policy** or **Cancel**. The Site Agent rules and drift alert limits are shown for reference.

## 8. Platform access

This page lists, hospital by hospital, everyone who can sign in: each person's name, email (their user ID), role, whether access is allowed, who added them and when they last signed in.

- **Add someone**: choose the hospital and the role (**Doctor** or **Hospital administrator**), type the full name, the email and a password of at least 10 characters, then press **Give access**. Give the person their email and password yourself.
- **Remove access**: the person is signed out at once and can no longer sign in. Their records and history are kept, and **Restore access** lets them back in with the same password.
- **New password**: sets a new password when someone forgot theirs.
- To add a new hospital, use **Sites** first; it then appears here.

Passwords are stored encrypted. Nobody, the super administrator included, can see a password after it is set; set a new one instead. Each hospital's administrator manages that hospital's doctors too, but sees only their own hospital.

## 9. Model versions

There is one card per kind of tool: **Single network** (stage and 12/24-month risk, the one doctors use) and the older progression and staging models.

Each card shows the **Active** version and a table of versions with **Created**, **Training**, **Max epsilon** (privacy used), **Release gate**, **Signature** and **Status**.

| Status | Meaning |
|---|---|
| Active | The version hospitals use now |
| Released | Passed every check; can be switched on |
| Rejected | Failed the release gate; can never be switched on |
| Withdrawn | Switched off by a rollback; can be restored deliberately |
| Revoked | Never to be used again anywhere |

Buttons:

- **Details**: the full checks for that version: release gate per hospital, privacy used per hospital, hospital validation, settings and its signature.
- **Request activation**: switch this version on. FedXAI first runs its checks (release gate, privacy, not revoked, signature, health check). If any check fails, activation is refused and the failing check is shown. For an earlier version the button says **Restore**.
- **Roll back** *version*: switch off the active version and restore the one it replaced (after checking it still works). You give a reason, which goes in the audit log.
- **Revoke**: stop trusting this version everywhere, permanently (for example a version trained on bad data). If it is active, roll back first. You give a reason.
- **Compare**: tick two versions and press Compare to see them side by side.

Doctors see results only when a version is active. If no version is active their screen says assessments are unavailable.

## 10. Reports

Two tabs:

- **Federation overview**: hospitals and Site Agent health, recent training runs, revocations, aggregate performance, privacy and release gate for the latest run of each tool, and the audit chain status.
- **Training runs and audit**: pick a run to see its report in five parts: 1 Training summary, 2 Performance by site, 3 Privacy and security, 4 Release gate, 5 Audit events. **Download JSON** saves the full run report. The **Audit log** lists every action; **Verify chain** checks that no entry was changed or removed.

## 11. Monthly cycle and version names

- Training runs on the **30th of each month** (the last day in February).
- Only hospitals that are participating and whose data passed the readiness checks take part.
- The new version is checked at **every** member hospital, including ones that sat the round out. It is released only if no hospital gets worse beyond the tolerance and every hospital stays within the privacy budget.
- Versions are numbered in order: the first is 1.0, each month adds one (1.1, 1.2 ...), and the December cycle starts the next major number (2.0).
- If the policy allows, a released monthly version is switched on automatically; otherwise it waits for your **Request activation**.
- If a version fails at a hospital, that hospital's Site Agent switches back to the previous version by itself (unless the hospital paused automation) and records why.

## 12. Privacy and safety controls in plain words

| Control | What it does |
|---|---|
| Privacy protection (differential privacy) | Adds carefully measured noise during training so no single patient can be recognised from what a hospital sends. "Epsilon" measures how much protection was used: lower is more private. |
| Egress guard | A gatekeeper at every hospital: only items on an approved list (model updates, counts, scores) may leave; everything else is blocked. |
| Version signing | Each version is signed; hospitals refuse a file that does not carry a valid signature or was changed. |
| Release gate | A new version must not get worse at any hospital. |
| Audit log | A tamper-evident record of every action by every person and agent. |

## 13. Common problems and what to do

| What you see | What to do |
|---|---|
| A hospital's agent has not reported recently | Ask that hospital's administrator to check their server. |
| A hospital is "Training blocked" | Its data failed a readiness check; its administrator fixes it. |
| Drift alert at a hospital | Ask its administrator what changed (scanner, data import). Consider waiting before activating a new version there. |
| A new version is Rejected | Open **Details** to see which hospital got worse or which privacy limit was exceeded. Nothing needs switching off. |
| Request activation is refused | Read the failing check. Do not work around it. |
| Doctors report wrong results after an update | **Roll back** the active version with a reason, then investigate. **Revoke** it if it must never return. |
| Audit chain not intact | Treat as a security incident: contact the platform team. |

## 14. Glossary

| Term | Meaning |
|---|---|
| Federation, network | The hospitals that train FedXAI together |
| Federated training | Training on each hospital's data without moving patient records |
| Round, cycle | One exchange of updates / the monthly training |
| Site Agent | The program at each hospital that checks data, trains and reports |
| Version | One trained copy of the tool |
| Activate, roll back, revoke | Switch on / return to the previous version / ban a version permanently |
| Release gate | The quality check every version must pass at every hospital |
| Epsilon | The privacy-protection measure; lower is more private |
| Drift | A hospital's data changing compared with its last training |
| Data readiness | Whether a hospital's data is fit for training |
| Audit chain | The linked record of every action, checked for tampering |
