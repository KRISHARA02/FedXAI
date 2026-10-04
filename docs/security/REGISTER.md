# FedXAI Security Register

Security issues found in FedXAI, what an attacker could do with each, how to fix it and how to
check the fix. Update the Status and Fixed columns when an issue is closed, then run
`python -m scripts.security_check` (it re-checks every issue it can detect in the code) and
`python scripts/generate_pdf.py docs/security/REGISTER.md docs/security/SECURITY_REGISTER.pdf`.

**Do not deploy outside a developer laptop while any Critical or High issue is Open.** Remaining High issues (SEC-08 HTTPS, SEC-10 encryption at rest) are deployment work: a TLS reverse proxy, disk and database encryption.

Last reviewed: 2026-10-03 (code review of the whole repository).

## Summary

| ID | Issue | Severity | Status | Found | Fixed |
| --- | --- | --- | --- | --- | --- |
| SEC-01 | Legacy API open without a token by default | Critical | Fixed | 2026-10-03 | 2026-10-03 |
| SEC-02 | Remote code execution through an uploaded `.pt` file | Critical | Fixed | 2026-10-03 | 2026-10-03 |
| SEC-03 | Any token starting `token_hosp_` is accepted | Critical | Fixed | 2026-10-03 | 2026-10-03 |
| SEC-04 | API keys and hospital tokens hard-coded in the source | Critical | Fixed | 2026-10-03 | 2026-10-03 |
| SEC-05 | Email-OTP login returns the code and grants admin by email name | High | Fixed | 2026-10-03 | 2026-10-03 |
| SEC-06 | Default model-signing key in the source | High | Fixed | 2026-10-03 | 2026-10-03 |
| SEC-07 | Demo accounts with a known default password | High | Fixed | 2026-10-03 | 2026-10-03 |
| SEC-08 | No HTTPS | High | Open | 2026-10-03 | |
| SEC-09 | Session token readable by any script; no Content-Security-Policy | High | Fixed | 2026-10-03 | 2026-10-03 |
| SEC-10 | Patient data and scans stored unencrypted | High | Open | 2026-10-03 | |
| SEC-11 | No multi-factor login or account lockout | Medium | Open | 2026-10-03 | |
| SEC-12 | Rate limiting is per process and per IP address | Medium | Open | 2026-10-03 | |
| SEC-13 | Untrusted DICOM files parsed by native code on the server | Medium | Open | 2026-10-03 | |
| SEC-14 | Audit log can be rewritten by anyone with database access; no session id | Medium | Open | 2026-10-03 | |
| SEC-15 | Federation boundary enforced in code, not by a network; no secure aggregation | Medium | Open | 2026-10-03 | |
| SEC-16 | Legacy checkpoints loaded with pickle from the `experiments/` folder | Medium | Fixed | 2026-10-03 | 2026-10-03 |
| SEC-17 | FastSurfer command run through a shell | Low | Accepted | 2026-10-03 | 2026-10-03 |
| SEC-18 | Development CORS origins and settings are the defaults | Low | Fixed | 2026-10-03 | 2026-10-03 |
| SEC-00 | SQL injection | n/a | Not present | 2026-10-03 | |

Severity: **Critical** = someone on the network can take over the server or read patient data
without an account. **High** = data or accounts at risk with modest effort. **Medium** = risk
needs another weakness or insider access. **Low** = hardening.

## SQL injection (SEC-00): checked, not present

Every SQL statement in the backend passes values as parameters (`?`), never by building the
SQL text from input. The one statement built with an f-string
(`app/backend/core/database.py`, `ALTER TABLE sessions ADD COLUMN {column}`) only inserts column
names from a fixed list in the code. `tests/test_security_register.py` fails if a new query is
built from strings, so this stays true, including after a move to PostgreSQL (keep using
parameters with the PostgreSQL driver; never `f"... WHERE x = '{value}'"`).

## Critical

### SEC-01 Legacy API open without a token by default
- **Where:** `app/backend/core/security.py` (`verify_api_authorization`, `require_permission`); `REQUIRE_AUTH` defaults to `false` in `app/backend/core/config.py`.
- **What an attacker can do:** call every legacy endpoint (`/api/training`, `/api/federated`, `/api/explainability`, `/api/models`, `/api/datasets`) with no token: start training jobs, read results, upload files (see SEC-02).
- **Fix:** delete the legacy routes the product does not use, or put them behind the clinical-node session (`current_user` / `require_admin`) like the rest of the API; make authentication required by default.
- **Check:** a request without a token to any `/api/...` route except `/api/auth/login` and `/api/health` returns 401.
- **Fixed 2026-10-03:** The legacy research routes (training, federated, explainability, models, datasets, status) and their services were deleted. Every remaining data route needs a signed-in session; `REQUIRE_AUTH` no longer exists. Test: `test_every_data_route_needs_a_session`, `test_legacy_research_endpoints_are_gone`.

### SEC-02 Remote code execution through an uploaded `.pt` file
- **Where:** `app/backend/services/explainability_service.py`, `torch.load(..., weights_only=False)` on the bytes of an uploaded file; route `POST /api/explainability/diagnose-file`.
- **What an attacker can do:** a `.pt` file is a pickle; with `weights_only=False` loading it runs any code inside it. Combined with SEC-01 this needs no account: full control of the server and all patient data.
- **Fix:** remove `.pt` upload support (accept NIfTI only), or load with `torch.load(..., weights_only=True)`; remove the legacy route.
- **Check:** `python -m scripts.security_check` no longer reports SEC-02.
- **Fixed 2026-10-03:** The route and `explainability_service.py` were deleted; nothing loads uploaded pickles. MRI uploads accept DICOM only and are converted with dcm2niix. Test: `test_legacy_research_endpoints_are_gone`.

### SEC-03 Any token starting `token_hosp_` is accepted
- **Where:** `app/backend/core/security.py`, `token.startswith("token_hosp_")`.
- **What an attacker can do:** send `Authorization: Bearer token_hosp_anything` and be treated as a hospital client.
- **Fix:** accept only exact, secret tokens (compare with `hmac.compare_digest`), or remove the legacy token scheme.
- **Check:** `security_check` no longer reports SEC-03; a made-up `token_hosp_x` gets 401.
- **Fixed 2026-10-03:** `app/backend/core/security.py` now accepts a hospital only when its token equals the token registered for that client, compared in constant time; no prefixes, and no token means no access. The `fedxai_` prefix that granted a role is gone too. Test: `tests/test_privacy_auth.py`.

### SEC-04 API keys and hospital tokens hard-coded in the source
- **Where:** `app/backend/core/config.py`, defaults of `API_SECRET_KEYS` (`fedxai_demo_key_2026`, ...) and `CLIENT_TOKENS` (`token_hosp_a_89f1`, ...).
- **What an attacker can do:** anyone who has seen the code (it is in the repository) knows working keys.
- **Fix:** no secret defaults in code; read them from environment or a secrets store, and refuse to start in production when they are missing.
- **Check:** `security_check` no longer reports SEC-04.
- **Fixed 2026-10-03:** No keys or tokens are in the code. `CLIENT_TOKENS` comes only from `CLIENT_TOKENS_JSON` (default empty); `API_SECRET_KEYS` was removed. The gRPC client and script read the token from the environment; the in-process simulator makes a fresh random token per run. Test: `test_no_tokens_are_built_in`.

## High

### SEC-05 Email-OTP login returns the code and grants admin by email name
- **Where:** `app/backend/api/routes/auth.py`, `/api/auth/send-otp` and `/api/auth/verify-otp`.
- **What an attacker can do:** when email sending is not configured (the default) the response contains the code (`demo_code`), so anyone can log in as any address; an address containing "admin" becomes an administrator; codes and tokens use Python's non-cryptographic `random` and the token is guessable from the time.
- **Fix:** remove the legacy OTP flow (the clinical node uses password sign-in), or: never return the code, use `secrets`, look roles up from the user table, issue tokens with `secrets.token_urlsafe`.
- **Check:** `security_check` no longer reports SEC-05.
- **Fixed 2026-10-03:** The email-OTP routes were deleted; sign-in is username and password only. Test: `test_legacy_research_endpoints_are_gone`.

### SEC-06 Default model-signing key in the source
- **Where:** `app/ml/model_registry.py`, `DEV_SIGNING_KEY` used when `FEDXAI_SIGNING_KEY` is not set.
- **What an attacker can do:** sign a modified model file that the registry then accepts and activates: wrong risks for every patient.
- **Fix:** require `FEDXAI_SIGNING_KEY` outside development; better, sign with a private key held by the aggregator and verify with its public key.
- **Check:** the node refuses to start in production without the key.
- **Fixed 2026-10-03:** The model registry refuses to start without `FEDXAI_SIGNING_KEY` outside development, and a production node refuses to start without it. Test: `test_registry_needs_a_real_signing_key_outside_development`.

### SEC-07 Demo accounts with a known default password
- **Where:** `app/backend/core/seed.py` creates `admin` and `dr.rao` with `FEDXAI_DEMO_PASSWORD` (default `fedxai-demo`).
- **What an attacker can do:** sign in as administrator with a password printed in the README.
- **Fix:** seed demo accounts only when `ENVIRONMENT=development`; in production create the first admin with a one-time random password that must be changed.
- **Check:** with `ENVIRONMENT=production` no demo account exists.
- **Fixed 2026-10-03:** Demo accounts and synthetic patients are created only when `ENVIRONMENT=development`. Test: `test_no_demo_accounts_outside_development`.

### SEC-08 No HTTPS
- **Where:** Uvicorn serves plain HTTP; HSTS is only sent on HTTPS requests (`app/backend/main.py`).
- **What an attacker can do:** anyone on the hospital network can read session tokens, patient values and scans in transit.
- **Fix:** put a reverse proxy with TLS (nginx, Caddy) in front of the API and the app; redirect HTTP to HTTPS.
- **Check:** `http://` requests are redirected; a TLS scanner reports no weak protocols.

### SEC-09 Session token readable by any script; no Content-Security-Policy
- **Where:** `app/frontend/src/services/api.ts` keeps the token in `localStorage`; `app/backend/main.py` sets no `Content-Security-Policy`.
- **What an attacker can do:** a single cross-site-scripting bug lets injected script copy the token and act as the doctor.
- **Fix:** move the session to an `HttpOnly`, `Secure`, `SameSite=Strict` cookie; add a strict Content-Security-Policy header.
- **Check:** `security_check` no longer reports SEC-09.
- **Fixed 2026-10-03:** The session is an `HttpOnly`, `SameSite=Strict` cookie (`Secure` in production); the browser keeps only the user's name and role, and any token stored by an earlier version is removed. The API sends a strict Content-Security-Policy; production builds of the app carry one too. Test: `test_session_cookie_is_httponly_and_strict`, `test_security_response_headers`.

### SEC-10 Patient data and scans stored unencrypted
- **Where:** `data/fedxai_node.db` (SQLite), `data/scans/` (MRI), `data/sites/` (records).
- **What an attacker can do:** anyone with access to the disk or a backup reads every record and scan.
- **Fix:** full-disk encryption on the node; PostgreSQL with encryption at rest; encrypted backups; restrict file permissions to the service account.
- **Check:** documented in the deployment checklist; a copied disk image is unreadable.

## Medium

### SEC-11 No multi-factor login or account lockout
- **Where:** `app/backend/core/sessions.py`, `app/backend/api/routes/auth.py`.
- **Risk:** a guessed or reused password is enough; guessing is only slowed by the general rate limit.
- **Fix:** Keycloak (OIDC) with MFA, or the hospital's identity system; lock an account after repeated failures.
- **Partly fixed 2026-10-03:** an account is locked for 15 minutes after 5 failed sign-ins (`app/backend/api/routes/auth.py`; test `test_repeated_failed_sign_ins_lock_the_account`). Multi-factor login is still open.

### SEC-12 Rate limiting is per process and per IP address
- **Where:** `app/backend/main.py`, in-memory `_rate_limit_store`.
- **Risk:** behind a proxy every user shares one IP (one user can block all); the limit resets on restart and is not shared between processes.
- **Fix:** rate-limit at the reverse proxy or with a shared store (Redis), per account for login.

### SEC-13 Untrusted DICOM files parsed by native code on the server
- **Where:** `app/backend/services/scan_service.py` runs `dcm2niix` on uploaded files. Zip size, file count and path checks are in place.
- **Risk:** a crafted file could exploit a bug in the converter.
- **Fix:** run conversion in a separate container or user with no network and no access to the database; keep `dcm2niix` updated.

### SEC-14 Audit log can be rewritten; no session id
- **Where:** `app/backend/core/audit.py`, hash chain stored in the same database.
- **Risk:** someone with database access can rewrite the whole chain consistently; actions cannot be tied to a sign-in session.
- **Fix:** copy each entry's hash to an append-only store outside the node (or sign it); record the session id with every action.

### SEC-15 Federation boundary enforced in code, not by a network; no secure aggregation
- **Where:** `app/ml/federated/` (all hospitals in one process).
- **Risk:** the egress guard is only as strong as the code around it; the aggregator sees each hospital's individual update (differential privacy limits what that reveals).
- **Fix:** one process per hospital with Flower over gRPC and mutual TLS; secure aggregation so the server sees only the sum.

### SEC-16 Legacy checkpoints loaded with pickle from `experiments/`
- **Where:** `app/ml/explainability/multimodal_explainer.py`, `torch.load(path, weights_only=False)`.
- **Risk:** anyone who can write a file into `experiments/` can run code when it is loaded.
- **Fix:** `weights_only=True`, or remove the legacy explainer.
- **Fixed 2026-10-03:** Checkpoints are loaded with `torch.load(..., weights_only=True)`, which does not run pickled code.

## Low

### SEC-17 FastSurfer command run through a shell
- **Where:** `app/ml/imaging/volumes.py`, `subprocess.run(..., shell=True)` with the command from `FEDXAI_FASTSURFER_CMD`. Paths are quoted; no user input reaches the command.
- **Risk:** only if an attacker can set the node's environment variables.
- **Fix:** keep the variable admin-only; prefer an argument list without a shell once FastSurfer runs in a container.
- **Accepted 2026-10-03:** the command comes only from an administrator-set environment variable, and no user input reaches it (file paths are generated and quoted). Revisit when FastSurfer runs in a container.

### SEC-18 Development CORS origins and settings are the defaults
- **Where:** `app/backend/core/config.py` (`CORS_ORIGINS` = localhost, `ENVIRONMENT=development`).
- **Risk:** a production deployment that forgets to set them runs with development behaviour (see SEC-01, SEC-07).
- **Fix:** a production settings check at start-up that refuses to run with development defaults.
- **Fixed 2026-10-03:** `settings.production_problems()` lists unsafe defaults (no signing key, localhost or non-HTTPS origins) and the API refuses to start in production while any remain. Test: `test_production_refuses_development_defaults`.

## Change log

| Date | Change |
| --- | --- |
| 2026-10-03 | Fixed SEC-01 to SEC-07, SEC-09, SEC-16, SEC-18: legacy research routes, services and email-OTP login removed; exact-match hospital tokens from the environment only; HttpOnly session cookie and Content-Security-Policy; demo accounts and the development signing key limited to development; production start-up check. SEC-11 partly fixed (account lockout). SEC-17 accepted. |
| 2026-10-03 | Register created after a full code review; 18 issues opened, SQL injection checked and not present. |
