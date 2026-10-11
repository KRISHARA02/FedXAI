# FedXAI-Adaptive

**FedXAI-Adaptive = SCAFFOLD + FedProx + an adaptive, per-hospital proximal strength μ_k,t**

This is the working document for the algorithm. Keep it in step with the code: when you change the
controller, a default or an experiment, update the matching section and add a line to the changelog.

| | |
|---|---|
| Status | Stages 1–9 implemented. Run 1 (initial μ range): no difference between algorithms. Tuned run 2 (μ 0.01–5, 5 local epochs) in progress. α, β, γ, λ still at initial values. |
| Code | `app/ml/federated/adaptive.py` (signals + controller), `app/ml/federated/federation.py` (local update, rounds, logging) |
| Experiments | `scripts/fedxai_adaptive_experiments.py` → `experiments/fedxai_adaptive/{main,ablation,dp,signals}.{json,md}` |
| Tests | `tests/test_fedxai_adaptive.py` |
| Task / model | MCI→AD progression in 24 months; the existing `TabularMLP` (one hidden layer of 32) |

---

## 1. The algorithm

### 1.1 One round t

```
server: send W_t, c (SCAFFOLD server control variate) and μ_k,t to hospital k
  │
hospital k: local SGD for E epochs on
  │           g_k = ∇F_k(w) − c_k + c + μ_k,t (w − W_t)
  │         send ΔW_k (= w − W_t), Δc_k, n_k, train loss, number of converters
  │         every payload passes the egress guard
  ▼
server: D_k, H_k, C_k  →  Q_k  →  Q̄_k (EMA)  →  μ_k,t+1 = clip(...)
        W_t+1 = W_t + Σ (n_k / N) ΔW_k                (FedAvg weights)
        c    ← c + (1/K) Σ Δc_k                       (SCAFFOLD)
        each hospital evaluates W_t+1 on its validation and test patients
  ▼
after the last round: calibration → release gate → signed registry entry (released or rejected) → rollback if needed
```

DP-SGD (per-patient clipping + Gaussian noise) sits inside the local SGD step when it is enabled.

### 1.2 Local update

FedProx alone, SCAFFOLD alone and the combination are the same code path
(`SiteNode.train_round`), switched by the algorithm name:

| algorithm | SCAFFOLD correction `− c_k + c` | proximal term `μ (w − W_t)` | μ |
|---|---|---|---|
| `fedavg` | – | – | – |
| `fedprox` | – | ✓ | fixed `fedprox_mu` (0.01) |
| `scaffold` | ✓ | – | – |
| `fedprox_scaffold` | ✓ | ✓ | fixed `fedprox_mu` |
| `adaptive` (**FedXAI-Adaptive**) | ✓ | ✓ | μ_k,t from the controller |
| `adaptive_prox` (ablation) | – | ✓ | μ_k,t from the controller |

SCAFFOLD uses option II for the client control variate: `c_k ← c_k − c + (W_t − w) / (K·η)`, where K is
the number of local steps.

### 1.3 Signals (computed on the server, every round)

With ΔW = Σ (n_k/N) ΔW_k the aggregate update of the round:

| signal | definition | range | normalised to [0, 1] |
|---|---|---|---|
| Drift D_k,t | ‖ΔW_k − ΔW‖₂ / (‖ΔW‖₂ + ε) | [0, ∞) | tanh(D) |
| Heterogeneity H_k | JS(P_k ‖ P), base 2 | [0, 1] | √H (the JS *distance*) |
| Direction C_k,t | 1 − cos(ΔW_k, ΔW) | [0, 2] | C / 2 |

**How H_k is measured without moving data.** P_k is two things the server already receives:

* the **feature distribution**: each harmonised feature's mean and variance at the site, from the
  harmonisation moment sums (`n, Σx, Σx²`) every site sends before training. Each feature becomes a
  Gaussian on the pooled z-scale; H uses the mean JS over features against the pooled Gaussian;
* the **label distribution**: the converter count each site sends with its first update (already an
  allowed aggregate metric).

H_k = ½ (mean feature JS) + ½ (label JS). The site data does not change during a run, so H_k is computed
once (after round 1) and reused. Nothing new crosses the egress guard.

Moments are taken *after* harmonisation (ICV adjustment + ComBat-style site location/scale for the brain
volumes), so H measures the shift the model actually sees, not the scanner bias that harmonisation
already removed.

### 1.4 Controller

```
Q_k,t   = (α·tanh D + β·√H + γ·C/2) / (α + β + γ)
Q̄_k,t  = λ·Q_k,t + (1 − λ)·Q̄_k,t−1          (Q̄_k,1 = Q_k,1)
μ_k,t+1 = clip(μ_min + (μ_max − μ_min)·Q̄_k,t, μ_min, μ_max)
μ_k,1   = μ_min                               (no history yet: most local freedom)
```

Dividing by α+β+γ keeps Q in [0, 1] when an ablation sets one weight to 0.

| parameter | config field | initial value | status |
|---|---|---|---|
| α (drift) | `adaptive_alpha` | 0.4 | initial, to tune |
| β (heterogeneity) | `adaptive_beta` | 0.4 | initial, to tune |
| γ (direction) | `adaptive_gamma` | 0.2 | initial, to tune |
| λ (EMA) | `adaptive_lambda` | 0.3 | initial, to tune |
| μ_min | `mu_min` | 0.001 | initial, to tune |
| μ_max | `mu_max` | 0.1 | initial, to tune |

`FederationConfig.validate` rejects μ_min > μ_max and λ outside (0, 1]; the clip guarantees
μ_min ≤ μ ≤ μ_max even if a signal is NaN-free but absurd.

**Performance feedback (phase 10)** is *monitored, not used*: every round logs each hospital's
validation loss, AUROC and AUPRC, so ΔP_k,t can be studied before it is allowed into the controller.

### 1.5 Design decisions

| decision | why |
|---|---|
| μ is the only thing the controller changes | learning rate, epochs, weights, client selection and noise stay fixed, so any gain is attributable to μ |
| Signals on the server | ΔW_k already reaches the server; computing D and C there adds no new disclosure |
| tanh / √ / ÷2 normalisation, fixed | min–max across sites would always give one site μ_max, even in IID data |
| EMA with λ = 0.3 | one noisy round cannot swing μ (see `test_smoothing_damps_a_noisy_round`) |
| No DP while developing | DP noise would hide whether the controller helps; DP is added as a separate sweep |
| Signals logged for every algorithm | client drift becomes a comparable metric for the baselines too |

---

## 2. What is logged every round (phase 1)

`run_federation(...).report["rounds"][t]`:

* `global_train_loss` (sample-weighted), `global_val_loss`
* per hospital: `num_samples`, `train_loss`, test `roc_auc` (AUROC), `pr_auc` (AUPRC), `sensitivity`,
  `specificity` (at p ≥ 0.5), `brier`, `loss`, `recall_at_spec70`; validation `val_loss`, `val_roc_auc`,
  `val_pr_auc`; and `signals` = {drift, heterogeneity, direction, q, q_bar, mu_used, mu_next}
* `consortium`: the same metrics weighted by test patients
* `communication_bytes`: upload (JSON payloads sites sent this round) and download (W_t, plus c for
  SCAFFOLD variants, as float32)
* `train_seconds`

Runs are reproducible: same seed → identical weights (`test_adaptive_is_reproducible_and_mu_stays_clamped`).

## 3. Controlled heterogeneity (phase 2)

Synthetic hospitals A/B/C from `ml/data/cohort.py`. `SiteProfile` gained `age_mean` and
`conversion_shift` (defaults reproduce the original cohort exactly).

| setting | sizes A/B/C | what differs |
|---|---|---|
| `iid` | 600 / 600 / 600 | nothing: same diagnosis mix, education, age, no scanner bias, same missingness |
| `moderate` | 600 / 600 / 600 | age 71/73/75, education 15/13.5/12, diagnosis mix ±5 points, conversion logit ±0.3, volume bias ±4–6 % |
| `strong` | 600 / 600 / 600 | age 66/74/81, education 17/13/8, CN share 55/20/10 %, conversion logit −0.8/0/+0.8, volume bias up to ±20 %, missingness 2–97 % |
| `quantity` | 1000 / 500 / 200 | sizes only (IID otherwise) |
| `severe` | 1000 / 500 / 200 | `strong` + `quantity` |

The progression task uses MCI patients only, so a 200-subject hospital trains on about 65 patients.

### Do the signals track heterogeneity? (1 seed, 5 rounds)

Mean over rounds; Q̄ and μ at the last round.

| setting | site | D | H | C | Q̄ | μ |
|---|---|---|---|---|---|---|
| iid | A / B / C | 0.34 / 0.33 / 0.38 | 0.0002 / 0.0003 / 0.0005 | 0.06 / 0.06 / 0.05 | 0.15 / 0.14 / 0.16 | 0.016 / 0.015 / 0.017 |
| moderate | A / B / C | 0.32 / 0.31 / 0.28 | 0.004 / 0.001 / 0.008 | 0.04 / 0.05 / 0.04 | 0.16 / 0.14 / 0.15 | 0.016 / 0.015 / 0.016 |
| strong | A / B / C | 0.58 / 0.40 / 0.50 | 0.059 / 0.008 / 0.054 | 0.17 / 0.08 / 0.06 | 0.32 / 0.19 / 0.28 | 0.033 / 0.020 / 0.029 |
| quantity | A / B / C | 0.39 / 0.63 / 0.78 | 0.0001 / 0.0005 / 0.003 | 0.02 / 0.21 / 0.34 | 0.16 / 0.26 / 0.32 | 0.017 / 0.027 / 0.033 |
| severe | A / B / C | 0.44 / 0.42 / 0.87 | 0.022 / 0.017 / 0.111 | 0.02 / 0.09 / 0.50 | 0.23 / 0.23 / 0.46 | 0.024 / 0.023 / 0.047 |

* H orders the settings correctly (iid ≈ 0 < moderate < strong < severe) and picks out the outlying
  hospitals (A and C in `strong`, C in `severe`). B, the "middle" hospital, stays low as it should.
* Drift and direction catch **quantity** skew, which H (by design) does not: the small hospital's update
  is noisier and points elsewhere.
* Drift is ~0.33 even in IID data: that is SGD noise on ~200 patients per site. It sets a floor
  under Q̄, so μ never goes below ~0.015 here. Candidate fix if tuning shows it matters: subtract the
  IID-level drift, or lower α.
* Moderate is barely distinguishable from IID by the controller (μ 0.015–0.016 in both).

## 4. Results

> Filled in from `experiments/fedxai_adaptive/*.md`. Synthetic data, so these are statements about the
> algorithm's behaviour, not clinical findings.

### 4.1 Run 1: initial parameters (μ 0.001–0.1, 1 local epoch) — no DP, 10 seeds, 20 rounds

Full tables: `experiments/fedxai_adaptive/main.md`, `ablation.md`.

Consortium AUPRC on test patients (mean over 10 seeds; std 0.04–0.08):

| | IID | Moderate | Strong | Quantity | Severe |
|---|---|---|---|---|---|
| FedAvg | 0.758 | 0.746 | 0.711 | 0.730 | 0.667 |
| FedProx (μ 0.01) | 0.758 | 0.746 | 0.711 | 0.730 | 0.667 |
| SCAFFOLD | 0.759 | 0.747 | 0.710 | 0.721 | 0.666 |
| FedProx + SCAFFOLD | 0.759 | 0.747 | 0.710 | 0.721 | 0.667 |
| FedXAI-Adaptive | 0.759 | 0.747 | 0.710 | 0.721 | 0.667 |

| | IID | Moderate | Strong | Quantity | Severe |
|---|---|---|---|---|---|
| Client drift, FedAvg / FedProx | 1.09 | 1.10 | 1.12 | 1.01 | 1.01 |
| Client drift, SCAFFOLD variants | 0.77 | 0.75 | 0.75 | 0.73 | 0.78 |
| Communication, MB per run (FedAvg / SCAFFOLD variants) | 2.7 / 5.4 | | | | |

**Result: no algorithm differs.** All paired differences against FedAvg are ≤ 0.001 AUPRC, except quantity
skew, where the SCAFFOLD variants are 0.009 lower (p = 0.13, not significant). SCAFFOLD does cut client
drift by about 30 %, but that does not improve the model, and it doubles communication.

**The ablation explains why.** All ten variants (A–E, each signal removed, no smoothing, fixed μ = μ_max)
land within 0.002 AUPRC of each other. The controller does vary μ as designed (mean μ 0.023 in IID up to
0.033 in severe; 0.005–0.018 without the drift signal), but μ ≤ 0.1 does not change training here:
FedProx with μ = 0.01 gives exactly FedAvg's numbers. With learning rate 0.05 and one local epoch (≈4–25
steps), the proximal pull per step is ≈ η·μ ≈ 0.005 % of the distance to W_t, and w barely leaves W_t
anyway. **The μ range was too small to matter, so these runs cannot show anything about adaptivity.**

### 4.2 Probe: does μ matter at all? (validation patients, 5 seeds, 20 rounds)

Scored on *validation* patients so the test patients stay untouched for the final comparison.

| validation AUPRC | quantity, E=1 | severe, E=1 | quantity, E=5 | severe, E=5 |
|---|---|---|---|---|
| FedAvg | 0.753 | 0.586 | 0.719 | 0.578 |
| FedProx μ 0.1 | 0.755 | 0.586 | 0.728 | 0.567 |
| FedProx μ 1 | 0.763 | 0.580 | **0.754** | 0.579 |
| FedProx μ 5 | 0.732 | 0.570 | 0.738 | 0.570 |
| SCAFFOLD | 0.761 | 0.573 | 0.728 | 0.555 |
| Adaptive μ 0.001–0.1 | 0.761 | 0.574 | 0.729 | 0.549 |
| Adaptive μ 0.01–1 | 0.762 | 0.576 | 0.733 | 0.557 |
| Adaptive μ 0.01–5 | 0.763 | 0.581 | 0.751 | **0.588** |

* With **5 local epochs**, sites drift further and FedAvg loses 0.03 AUPRC on quantity skew; the proximal
  term then helps (FedProx μ = 1: +0.035).
* **Adaptive μ 0.01–5** is the best variant on severe (+0.010 over FedAvg, +0.033 over SCAFFOLD) and
  within 0.003 of the best fixed μ on quantity, without having to pick μ per setting. A fixed μ = 5 is
  too strong everywhere (it pins sites to W_t); the controller only goes that high for outlying sites.
* Differences are smaller than the seed std (0.03–0.06), so this is a direction to confirm, not a result.

**Tuning decision (on validation):** local epochs 5, μ range 0.01–5, fixed-μ baselines at μ = 1 (the best
fixed value). Confirmation on test patients with 10 seeds: run 2 below.

### 4.3 Run 2: tuned (μ 0.01–5, 5 local epochs, fixed μ 1) — no DP, 10 seeds, 20 rounds

_running: `main --tag _e5`, `ablation --tag _e5`_

### 4.4 Privacy–utility (phase 13) — run-1 parameters, 5 seeds, 20 rounds

| noise multiplier | ε strong | AUPRC strong | worst site, strong | ε severe | AUPRC severe | worst site, severe |
|---|---|---|---|---|---|---|
| no DP | ∞ | 0.704 | 0.445 | ∞ | 0.649 | 0.544 |
| 0.8 (weak) | 19.2 | 0.715 | 0.482 | 28.3 | 0.642 | 0.537 |
| 1.2 | 9.2 | 0.709 | 0.478 | 14.4 | 0.627 | 0.521 |
| 1.8 (default) | **4.9** | 0.701 | 0.487 | 7.8 | 0.590 | 0.468 |
| 3.0 (strong) | 2.6 | 0.661 | 0.454 | 4.1 | 0.546 | 0.413 |

* In `strong` (600 patients per site) DP is almost free down to ε ≈ 5 (−0.003 AUPRC), and mild noise even
  regularises.
* In `severe`, the 200-patient hospital trains on ~65 patients, so it pays far more per unit of privacy:
  −0.06 AUPRC at noise 1.8, and its ε (7.8) **fails the release gate's ε ≤ 5**. Meeting the gate there needs
  noise ≈ 3 (−0.10 AUPRC). Small hospitals are the binding privacy constraint.
* To redo with the tuned parameters once run 2 is in (5 local epochs spend 5× the privacy budget per round).

## 5. Roadmap

| stage | what | status |
|---|---|---|
| 1 | FedAvg reproducible, per-round metrics | done |
| 2 | FedProx validated | existed; re-run in the main table |
| 3 | SCAFFOLD validated | existed; re-run in the main table |
| 4 | FedProx + SCAFFOLD (fixed μ) | done; reduces exactly to each part (tests) |
| 5 | Drift measurement | done |
| 6 | Heterogeneity measurement | done; validated in §3 |
| 7 | Adaptive μ controller (FedXAI-Adaptive) | done |
| 8 | Ablations; tune α, β, γ, λ, μ range | run 1 ablation done (μ too small to matter); μ range + local epochs tuned on validation; run 2 confirming; α, β, γ, λ next |
| 9 | DP | sweep done with run-1 parameters; redo with tuned ones |
| 10 | Egress guard, release gate, signing, rollback, audit | works unchanged (`test_adaptive_run_passes_egress_and_gate`); `adaptive` selectable in the consortium API/UI |
| 11 | Clinical-site evaluation, SHAP | open: needs the real multi-site ADNI split (`--data sites`) |
| – | Performance feedback ΔP in the controller | monitored only; test after tuning |

## 6. How to run

```bash
python -m scripts.fedxai_adaptive_experiments signals --seeds 1 --rounds 5
python -m scripts.fedxai_adaptive_experiments main --seeds 10
python -m scripts.fedxai_adaptive_experiments ablation --seeds 10
python -m scripts.fedxai_adaptive_experiments dp --seeds 5 --settings strong,severe
python -m pytest tests/test_fedxai_adaptive.py
```

## 7. Changelog

* 2026-10-07: first version. FedProx+SCAFFOLD path, server-side controller (D, H, C, EMA, clamp),
  per-round logging, heterogeneity settings, experiment runner, tests. Untuned initial parameters.
* 2026-10-07: run 1 + ablation + DP sweep. μ ≤ 0.1 has no effect (all algorithms equal). Probe on
  validation: 5 local epochs + μ 0.01–5 makes μ matter. Runner gained `--local-epochs --mu-min --mu-max
  --fedprox-mu --tag`; the ablation's fixed-μ row now follows `--mu-max`.
