"""Federated training for the structured-feature model (FR-01, FR-02, FR-17, FR-18, FR-24, FR-25).

One training run:

    1. Harmonisation   each site sends sums -> server fits the frozen preprocessing
    2. Rounds          server sends global model (+ SCAFFOLD control variate c)
                       each site trains locally, sends delta_w (+ delta_c), n, metrics
                       server aggregates -> next global model
                       each site evaluates the new model on its held-out split
    3. Calibration     Platt / temperature scaling and the operating threshold, fitted
                       from sums over each site's validation patients
                       (app/ml/evaluation/calibration.py); test patients are not used
    4. Release gate    no site's held-out score may drop beyond a tolerance compared
                       with the active version, and every site's epsilon must be <= 5
    5. Registry        the model is stored as a signed artefact (released or rejected)

Each site splits its patients into training (65 %), validation (15 %) and test (20 %),
stratified by label. Reported scores are on the test patients only.

Everything a site sends goes through SiteNode.send(), which applies the egress
guard and keeps a JSON copy of the payload in `outbox` so tests can inspect
exactly what crossed the boundary.

All sites run in this one process: this is a simulation of separate hospitals,
not a network deployment. Sites never read each other's records, and the server
code only ever sees the payloads.
"""

import copy
import json
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.func import functional_call, grad_and_value, vmap
from sklearn.model_selection import train_test_split

from ml.data.cohort import DIAGNOSES, FEATURE_BY_NAME, SITES
from ml.data.preprocessing import (
    FeaturePreprocessor,
    moment_sums,
    pooled_missing_rates,
    pooled_moments,
    regression_sums,
    residual_sums,
    site_location_scale,
    solve_regression,
)
from ml.evaluation import calibration as calib
from ml.evaluation.clinical_metrics import EDUCATION_BANDS, group_recall_counts, progression_metrics, staging_metrics
from ml.federated.adaptive import AdaptiveController, ControllerConfig, heterogeneity
from ml.federated.egress import EgressViolation, check_payload
from ml.federated.privacy import dp_sgd_epsilon
from ml.models.tabular_mlp import TabularMLP
from ml.models.unified_net import UnifiedNet, unified_loss

# fedprox_scaffold: both corrections, fixed mu. adaptive (FedXAI-Adaptive): both, mu per site and round from
# ml/federated/adaptive.py. adaptive_prox: FedProx with the adaptive mu but no SCAFFOLD (ablation).
ALGORITHMS = ("fedavg", "fedprox", "scaffold", "fedprox_scaffold", "adaptive", "adaptive_prox")
USES_SCAFFOLD = {"scaffold", "fedprox_scaffold", "adaptive"}
USES_PROX = {"fedprox", "fedprox_scaffold", "adaptive", "adaptive_prox"}
ADAPTIVE = {"adaptive", "adaptive_prox"}
HEADLINE_METRIC = {"progression": "pr_auc", "staging": "balanced_accuracy", "unified": "balanced_accuracy"}
# Metrics the release gate holds every hospital to; the unified network must not get worse at either question.
GATE_METRICS = {"progression": ["pr_auc"], "staging": ["balanced_accuracy"], "unified": ["balanced_accuracy", "risk24_pr_auc"]}


HIDEABLE_GROUPS = ("Cognitive", "Genetics & fluid", "MRI volumetry", "MRI cortical thickness")


def make_model(task: str, num_inputs: int, hidden=None) -> torch.nn.Module:
    if task == "unified":
        return UnifiedNet(num_inputs, hidden=hidden or (256, 128))
    return TabularMLP(num_inputs, 2 if task == "progression" else 3)


# Unified network with DP-SGD: width 64/32, noise 2.0, 30 rounds of 1 local epoch kept epsilon <= 4 at every ADNI
# hospital and scored best on the hospitals' validation patients (docs/reports/Unified_Federated_vs_Centralised.md).
TASK_DEFAULTS = {"unified": {"rounds": 30, "noise_multiplier": 2.0}}


@dataclass
class FederationConfig:
    task: str = "progression"
    # Defaults chosen with scripts/tune_dp.py on ADNI validation patients and confirmed on
    # fresh test splits (README section 7): FedAvg ties SCAFFOLD and is simpler; clip 2.0 with
    # learning rate 0.05 beat clip 1.0 / 0.1 by 0.013 PR-AUC at the same noise and epsilon.
    algorithm: str = "fedavg"
    rounds: int = 10
    local_epochs: int = 1
    batch_size: int = 16
    learning_rate: float = 0.05
    fedprox_mu: float = 0.01
    # FedXAI-Adaptive controller (docs/algorithms/FedXAI_Adaptive.md); initial values, not tuned
    adaptive_alpha: float = 0.4
    adaptive_beta: float = 0.4
    adaptive_gamma: float = 0.2
    adaptive_lambda: float = 0.3
    mu_min: float = 0.001
    mu_max: float = 0.1
    dp_enabled: bool = True
    noise_multiplier: float = 1.8
    clip_norm: float = 2.0
    delta: float = 1e-5
    site_ids: List[str] = field(default_factory=lambda: [s.site_id for s in SITES])
    seed: int = 42
    gate_tolerance: float = 0.02
    max_epsilon: float = 5.0
    # unified network only: hidden layer widths, and the share of training patients whose tests are randomly
    # hidden in each batch (so the model answers from whatever tests a patient has)
    hidden: List[int] = field(default_factory=lambda: [64, 32])
    hide_tests: float = 0.5

    @classmethod
    def for_task(cls, task: str, **overrides) -> "FederationConfig":
        """A task's default settings; explicit overrides win."""
        return cls(**{**TASK_DEFAULTS.get(task, {}), "task": task, **overrides})

    def validate(self) -> None:
        if self.task not in HEADLINE_METRIC:
            raise ValueError(f"Unknown task '{self.task}'")
        if self.algorithm not in ALGORITHMS:
            raise ValueError(f"Unknown algorithm '{self.algorithm}'. Choose one of {', '.join(ALGORITHMS)}")
        if len(set(self.site_ids)) < 2:
            raise ValueError("Federated training needs at least two sites")
        if not 1 <= self.rounds <= 100 or not 1 <= self.local_epochs <= 10:
            raise ValueError("Rounds must be 1-100 and local epochs 1-10")
        if not 0 < self.learning_rate <= 1 or self.batch_size < 2:
            raise ValueError("Learning rate must be in (0, 1] and batch size at least 2")
        if not 0 <= self.mu_min <= self.mu_max or not 0 < self.adaptive_lambda <= 1:
            raise ValueError("Need 0 <= mu_min <= mu_max and 0 < lambda <= 1")
        if self.dp_enabled and self.noise_multiplier <= 0:
            raise ValueError("DP-SGD needs a positive noise multiplier")


@dataclass
class FederationOutcome:
    report: dict  # JSON-serialisable run report
    model: TabularMLP
    nodes: List["SiteNode"]


def _task_rows(records: pd.DataFrame, task: str) -> pd.DataFrame:
    if task == "progression":
        rows = records[(records["diagnosis"] == "MCI") & records["converted_24m"].notna()].copy()
        rows["label"] = rows["converted_24m"].astype(int)
    elif task == "unified":
        # every patient trains the stage head; patients with a known 12 / 24-month outcome also train the risk
        # head (-1 = unknown). Records from before the 12-month label have no converted_12m column.
        rows = records.copy()
        rows["label"] = rows["diagnosis"].map(DIAGNOSES.index)
        for horizon in (12, 24):
            column = f"converted_{horizon}m"
            known = rows[column] if column in rows else pd.Series(np.nan, index=rows.index)
            rows[f"risk{horizon}"] = known.fillna(-1).astype(float)
    else:
        rows = records.copy()
        rows["label"] = rows["diagnosis"].map(DIAGNOSES.index)
    return rows.reset_index(drop=True)


def per_sample_gradients(model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor, weights: torch.Tensor,
                         loss_fn: Optional[Callable] = None):
    """Each patient's own gradient of their weighted loss (row i = patient i), and the losses.

    Vectorised with torch.func; the same values as one autograd call per patient. `loss_fn(logits, y)` replaces
    the weighted cross-entropy (the unified network's two-part loss); `weights` is then unused.
    """
    params = {k: p.detach() for k, p in model.named_parameters()}

    def loss_of_one(p, xi, yi, wi):
        logits = functional_call(model, p, (xi.unsqueeze(0),))
        if loss_fn is not None:
            return loss_fn(logits, yi.unsqueeze(0))
        return F.cross_entropy(logits, yi.unsqueeze(0)) * wi

    return vmap(grad_and_value(loss_of_one), in_dims=(None, 0, 0, 0), randomness="different")(params, x, y, weights)


def _weights_as_arrays(model: torch.nn.Module) -> Dict[str, np.ndarray]:
    return {k: v.detach().cpu().numpy().copy() for k, v in model.named_parameters()}


class SiteNode:
    """One hospital. Its records stay in this object; only checked payloads leave it."""

    def __init__(self, site_id: str, records: pd.DataFrame, task: str, seed: int = 42,
                 test_fraction: float = 0.2, val_fraction: float = 0.15) -> None:
        self.site_id = site_id
        self.records = records
        self.task = task
        rows = _task_rows(records, task)
        if "subject_id" in rows and rows["subject_id"].duplicated().any():
            # several visits per patient (follow-up rows): split patients, so no patient is in two splits
            first = rows.drop_duplicates("subject_id")
            rest_ids, test_ids = train_test_split(first["subject_id"], test_size=test_fraction,
                                                  stratify=first["label"], random_state=seed)
            rest_first = first[first["subject_id"].isin(set(rest_ids))]
            train_ids, val_ids = train_test_split(rest_first["subject_id"], test_size=val_fraction / (1 - test_fraction),
                                                  stratify=rest_first["label"], random_state=seed)
            pick = lambda ids: rows[rows["subject_id"].isin(set(ids))]
            self.train_df, self.val_df, self.test_df = pick(train_ids), pick(val_ids), pick(test_ids)
        else:
            rest, self.test_df = train_test_split(rows, test_size=test_fraction, stratify=rows["label"], random_state=seed)
            self.train_df, self.val_df = train_test_split(
                rest, test_size=val_fraction / (1 - test_fraction), stratify=rest["label"], random_state=seed
            )
        self.control: Optional[Dict[str, torch.Tensor]] = None  # SCAFFOLD c_i, never sent
        self.outbox: List[str] = []
        self.blocked = 0
        self.local_steps = 0

    # --- boundary ------------------------------------------------------------------------
    def send(self, payload: dict, weight_shapes=None) -> dict:
        try:
            check_payload(payload, weight_shapes)
        except EgressViolation:
            self.blocked += 1
            raise
        self.outbox.append(json.dumps(payload, default=lambda a: np.asarray(a).tolist()))
        return payload

    def harmonisation_sums(self, stage: str, beta=None, preprocessor=None) -> dict:
        if stage == "regression":
            sums = regression_sums(self.records)
        elif stage == "residual":
            sums = residual_sums(self.records, beta)
        else:
            sums = moment_sums(self.records, preprocessor, self.site_id)
        return self.send({"kind": "harmonisation_sums", "site_id": self.site_id, "stage": stage, "sums": sums})

    # --- local work ----------------------------------------------------------------------
    def prepare(self, preprocessor: FeaturePreprocessor) -> None:
        self.preprocessor = preprocessor
        x_train, _ = preprocessor.transform(self.train_df, self.site_id)
        self.x_train = torch.from_numpy(x_train)
        self.y_train = torch.tensor(self.train_df["label"].to_numpy(), dtype=torch.long)
        num_classes = 2 if self.task == "progression" else 3
        counts = torch.bincount(self.y_train, minlength=num_classes).float().clamp(min=1)
        # Class-weighted loss so the minority class (pMCI) is not ignored (risk R-03).
        self.class_weights = counts.sum() / (num_classes * counts)
        self.loss_fn = None
        if self.task == "unified":
            risk = torch.tensor(self.train_df[["risk12", "risk24"]].to_numpy(), dtype=torch.float32)
            positives = (risk == 1).sum(0).float()
            pos_weight = ((risk == 0).sum(0).float() / positives.clamp(min=1)).clamp(max=20.0)
            # labels: [stage, risk 12 m, risk 24 m]; local only, never sent
            self.y_train = torch.cat([self.y_train.float().unsqueeze(1), risk], dim=1)
            stage_weights = self.class_weights
            self.loss_fn = lambda logits, y: unified_loss(logits, y, stage_weights, pos_weight)

    def _logits(self, model: TabularMLP, preprocessor: FeaturePreprocessor, rows: pd.DataFrame) -> np.ndarray:
        x, _ = preprocessor.transform(rows, self.site_id)
        model.eval()
        with torch.no_grad():
            return model(torch.from_numpy(x)).numpy()

    def _test_scores(self, model: TabularMLP, preprocessor: FeaturePreprocessor, calibration=None) -> np.ndarray:
        return calib.apply(self._logits(model, preprocessor, self.test_df), calibration)

    def calibration_sums(self, stage: str, model: TabularMLP, calibration: dict, part: Optional[str] = None) -> dict:
        """Sums over this site's validation patients (never its training or test patients).

        Unified network: `part` (stage / risk12 / risk24) picks the head and `calibration` is that part's own;
        risk parts use only the validation patients with a known outcome."""
        logits = self._logits(model, self.preprocessor, self.val_df)
        y = self.val_df["label"].to_numpy()
        if part is not None:
            if part != "stage":
                known = self.val_df[part].to_numpy() >= 0
                logits, y = logits[known], self.val_df[part].to_numpy()[known].astype(int)
            logits = calib.unified_part(logits, part)
        if stage == "newton":
            sums = calib.newton_sums(logits, y, calibration)
        else:
            sums = calib.threshold_counts(calib.apply(logits, calibration)[:, 1], y)
        return self.send({"kind": "calibration_sums", "site_id": self.site_id, "stage": stage, "sums": sums})

    def evaluate(self, model: TabularMLP, round_num: int, preprocessor=None, threshold: Optional[float] = None,
                 calibration: Optional[dict] = None, split: str = "test") -> dict:
        """Metrics on the test patients, or on the validation patients (used to compare settings)."""
        rows = self.test_df if split == "test" else self.val_df
        probs = calib.apply(self._logits(model, preprocessor or self.preprocessor, rows), calibration)
        y = rows["label"].to_numpy()
        payload = {"kind": "evaluation", "site_id": self.site_id, "round": round_num}
        loss = float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1))))
        if self.task == "progression":
            payload["metrics"] = progression_metrics(y, probs[:, 1])
            payload["metrics"]["brier"] = calib.brier_score(y, probs[:, 1])
            if 0 < y.sum() < len(y):  # at p >= 0.5; the clinical threshold is chosen after training
                payload["metrics"]["sensitivity"] = float((probs[y == 1, 1] >= 0.5).mean())
                payload["metrics"]["specificity"] = float((probs[y == 0, 1] < 0.5).mean())
            if calibration is not None:
                payload["metrics"]["brier"] = calib.brier_score(y, probs[:, 1])
                payload["metrics"]["ece"] = calib.expected_calibration_error(y, probs[:, 1])
            if threshold is not None:
                predicted = (probs[:, 1] >= threshold).astype(int)
                if 0 < y.sum() < len(y):
                    payload["metrics"]["recall_at_threshold"] = float(predicted[y == 1].mean())
                    payload["metrics"]["specificity_at_threshold"] = float(1 - predicted[y == 0].mean())
                payload["group_counts"] = group_recall_counts(
                    y, predicted, rows["education_years"].to_numpy(float), rows["sex"].to_numpy(float),
                )
        else:
            payload["metrics"] = staging_metrics(y, probs)
        if self.task == "unified":
            risk = calib.apply_risk(self._logits(model, preprocessor or self.preprocessor, rows), calibration)
            for k, horizon in enumerate((12, 24)):
                ry = rows[f"risk{horizon}"].to_numpy()
                known = ry >= 0
                if not (known.sum() and 0 < ry[known].sum() < known.sum()):
                    continue
                yk, pk = ry[known].astype(int), risk[known, k]
                payload["metrics"].update({f"risk{horizon}_{name}": v for name, v in progression_metrics(yk, pk).items()})
                if horizon == 24:
                    payload["metrics"]["risk24_brier"] = calib.brier_score(yk, pk)
                    if threshold is not None:
                        predicted = (pk >= threshold).astype(int)
                        payload["metrics"]["risk24_recall_at_threshold"] = float(predicted[yk == 1].mean())
                        payload["metrics"]["risk24_specificity_at_threshold"] = float(1 - predicted[yk == 0].mean())
                        payload["group_counts"] = group_recall_counts(
                            yk, predicted, rows["education_years"].to_numpy(float)[known],
                            rows["sex"].to_numpy(float)[known])
        payload["metrics"]["loss"] = loss
        return self.send(payload)

    def train_round(self, global_model: TabularMLP, server_control, cfg: FederationConfig, round_num: int, seed: int,
                    mu: Optional[float] = None) -> dict:
        """One local round. `mu` is this site's proximal strength (adaptive algorithms); else cfg.fedprox_mu."""
        mu = cfg.fedprox_mu if mu is None else mu
        scaffold, prox = cfg.algorithm in USES_SCAFFOLD, cfg.algorithm in USES_PROX
        model = copy.deepcopy(global_model)
        model.train()
        params = dict(model.named_parameters())
        start = {k: p.detach().clone() for k, p in params.items()}
        if scaffold and self.control is None:
            self.control = {k: torch.zeros_like(p) for k, p in start.items()}

        generator = torch.Generator().manual_seed(seed)
        n = len(self.x_train)
        steps, loss_total = 0, 0.0
        for _ in range(cfg.local_epochs):
            order = torch.randperm(n, generator=generator)
            for i in range(0, n, cfg.batch_size):
                batch = order[i:i + cfg.batch_size]
                if len(batch) < 2:
                    continue
                grads, loss = self._gradients(model, batch, cfg, generator)
                with torch.no_grad():
                    for name, p in params.items():
                        g = grads[name]
                        if scaffold:  # g = grad F_k - c_k + c
                            g = g - self.control[name] + server_control[name]
                        if prox:  # + mu (w - W_t)
                            g = g + mu * (p - start[name])
                        p -= cfg.learning_rate * g
                steps += 1
                loss_total += loss
        self.local_steps += steps

        delta_w = {k: (params[k].detach() - start[k]).numpy() for k in params}
        delta_c = None
        if scaffold and steps:
            # SCAFFOLD option II: c_i+ = c_i - c + (x - y_i) / (K * lr)
            new_control = {
                k: self.control[k] - server_control[k] + (start[k] - params[k].detach()) / (steps * cfg.learning_rate)
                for k in params
            }
            delta_c = {k: (new_control[k] - self.control[k]).numpy() for k in params}
            self.control = new_control

        payload = {
            "kind": "model_update",
            "site_id": self.site_id,
            "round": round_num,
            "num_samples": n,
            "delta_weights": delta_w,
            "delta_control": delta_c,
            "metrics": {"train_loss": loss_total / max(steps, 1), "local_steps": float(steps)},
        }
        if self.task == "progression":  # converters among the training patients: label distribution for H_k
            payload["metrics"]["positives"] = float(self.y_train.sum())
        shapes = {k: tuple(p.shape) for k, p in params.items()}
        return self.send(payload, weight_shapes=shapes)

    def _hide_tests(self, x: torch.Tensor, share: float, generator: torch.Generator) -> torch.Tensor:
        """For `share` of the patients, mark each group of tests as not measured with probability 1/2."""
        x = x.clone()
        chosen = torch.rand(len(x), generator=generator) < share
        for group in HIDEABLE_GROUPS:
            columns = [c for f in self.preprocessor.features if FEATURE_BY_NAME[f].group == group
                       for c in self.preprocessor.input_columns(f)]
            if not columns:
                continue
            hidden = chosen & (torch.rand(len(x), generator=generator) < 0.5)
            values, flags = columns[0::2], columns[1::2]
            x[hidden.nonzero(as_tuple=True)[0].unsqueeze(1), torch.tensor(values)] = 0.0
            x[hidden.nonzero(as_tuple=True)[0].unsqueeze(1), torch.tensor(flags)] = 1.0
        return x

    def _gradients(self, model: TabularMLP, batch: torch.Tensor, cfg: FederationConfig, generator: torch.Generator):
        x, y = self.x_train[batch], self.y_train[batch]
        if self.task == "unified" and cfg.hide_tests > 0:
            x = self._hide_tests(x, cfg.hide_tests, generator)
        weights = self.class_weights[y[:, 0].long() if self.loss_fn else y]
        if not cfg.dp_enabled:
            names, params = zip(*model.named_parameters())
            loss = (self.loss_fn(model(x), y) if self.loss_fn
                    else (F.cross_entropy(model(x), y, reduction="none") * weights).mean())
            return dict(zip(names, torch.autograd.grad(loss, params))), loss.item()

        # DP-SGD: clip each patient's gradient to clip_norm, sum, add Gaussian noise.
        sample_grads, losses = per_sample_gradients(model, x, y, weights, self.loss_fn)
        flat = torch.cat([g.reshape(len(batch), -1) for g in sample_grads.values()], dim=1)
        scale = torch.clamp(cfg.clip_norm / (flat.norm(dim=1) + 1e-12), max=1.0)
        noisy = {
            name: ((g * scale.view(-1, *[1] * (g.dim() - 1))).sum(dim=0)
                   + torch.randn(g.shape[1:], generator=generator) * cfg.noise_multiplier * cfg.clip_norm) / len(batch)
            for name, g in sample_grads.items()
        }
        return noisy, losses.mean().item()

    def epsilon(self, cfg: FederationConfig) -> float:
        if not cfg.dp_enabled:
            return float("inf")
        return dp_sgd_epsilon(cfg.batch_size / len(self.x_train), cfg.noise_multiplier, self.local_steps, cfg.delta)


# --- server side --------------------------------------------------------------------------

def fit_preprocessor(nodes: List[SiteNode]) -> FeaturePreprocessor:
    """Three rounds of sums: covariate regression, site location/scale, feature moments."""
    reg = {n.site_id: n.harmonisation_sums("regression")["sums"] for n in nodes}
    beta = solve_regression(reg)
    res = {n.site_id: n.harmonisation_sums("residual", beta=beta)["sums"] for n in nodes}
    site_params, pooled_std = site_location_scale(res)
    preprocessor = FeaturePreprocessor(beta, site_params, pooled_std)
    moments = {n.site_id: n.harmonisation_sums("moments", preprocessor=preprocessor)["sums"] for n in nodes}
    preprocessor.means, preprocessor.stds = pooled_moments(moments)
    preprocessor.missing_rates = pooled_missing_rates(moments)
    return preprocessor


def fit_calibration(nodes: List[SiteNode], model: TabularMLP, task: str, max_steps: int = 25) -> dict:
    """Newton's method on the pooled validation log-likelihood, from per-site sums.

    Unified network: each head (stage, 12-month risk, 24-month risk) is calibrated on its own."""
    if task == "unified":
        calibration = calib.identity(task)
        for part in calib.UNIFIED_PARTS:
            for _ in range(max_steps):
                sums = [n.calibration_sums("newton", model, calibration[part], part=part)["sums"] for n in nodes]
                calibration[part], step = calib.newton_step(calibration[part], sums)
                if step < 1e-6:
                    break
        return calibration
    calibration = calib.identity(task)
    for _ in range(max_steps):
        sums = [n.calibration_sums("newton", model, calibration)["sums"] for n in nodes]
        calibration, step = calib.newton_step(calibration, sums)
        if step < 1e-6:
            break
    return calibration


def aggregate(global_model: TabularMLP, updates: List[dict], server_control, algorithm: str, num_sites: int) -> None:
    """w <- w + sum_k (n_k/n) delta_w_k ; for SCAFFOLD also c <- c + (1/K) sum_k delta_c_k."""
    total = sum(u["num_samples"] for u in updates)
    with torch.no_grad():
        for name, p in global_model.named_parameters():
            p += sum(torch.from_numpy(np.asarray(u["delta_weights"][name])) * (u["num_samples"] / total) for u in updates)
            if algorithm in USES_SCAFFOLD:
                server_control[name] += sum(torch.from_numpy(np.asarray(u["delta_control"][name])) for u in updates) / num_sites


def _pooled_rates(evals: List[dict]) -> Dict[str, Optional[float]]:
    """Consortium recall and specificity at the threshold: weighted by each site's converters / non-converters."""
    rates = {}
    for metric, count in (("recall_at_threshold", lambda m: m["positives"]), ("specificity_at_threshold", lambda m: m["n"] - m["positives"])):
        pairs = [(e["metrics"][metric], count(e["metrics"])) for e in evals if metric in e["metrics"]]
        total = sum(c for _, c in pairs)
        rates[metric] = float(sum(v * c for v, c in pairs) / total) if total else None
    return rates


def _weighted(evals: List[dict], metric: str, count: str = "n") -> Optional[float]:
    pairs = [(e["metrics"][metric], e["metrics"][count]) for e in evals if metric in e["metrics"]]
    total = sum(n for _, n in pairs)
    return float(sum(v * n for v, n in pairs) / total) if total else None


def _train_rounds(nodes, cfg, preprocessor, on_round=None, should_stop=None, record=True):
    torch.manual_seed(cfg.seed)
    model = make_model(cfg.task, preprocessor.num_inputs, cfg.hidden)
    server_control = {k: torch.zeros_like(p) for k, p in model.named_parameters()}
    history = []
    for node in nodes:
        node.control, node.local_steps = None, 0
    # The controller's signals are tracked for every algorithm (client drift is a reported metric); only the
    # adaptive algorithms use its mu. H_k comes from the harmonisation moment sums (re-sent, through the egress
    # guard) and, for progression, the converter counts each site reports with its first update.
    adaptive_mu = cfg.algorithm in ADAPTIVE
    moments = ({n.site_id: n.harmonisation_sums("moments", preprocessor=preprocessor)["sums"] for n in nodes}
               if adaptive_mu else None)
    controller = AdaptiveController(
        ControllerConfig(cfg.adaptive_alpha, cfg.adaptive_beta, cfg.adaptive_gamma, cfg.adaptive_lambda,
                         cfg.mu_min, cfg.mu_max), [n.site_id for n in nodes], heterogeneity(moments) if moments else None)
    weight_bytes = sum(p.numel() for p in model.parameters()) * 4
    for r in range(1, cfg.rounds + 1):
        if should_stop and should_stop():
            break
        t0, sent = time.perf_counter(), [len(n.outbox) for n in nodes]
        updates = [node.train_round(model, server_control, cfg, r, seed=cfg.seed * 1000 + r * 10 + i,
                                    mu=controller.mu[node.site_id] if adaptive_mu else None)
                   for i, node in enumerate(nodes)]
        if len(nodes) > 1:
            if adaptive_mu and r == 1 and cfg.task == "progression":
                labels = {u["site_id"]: np.array([u["num_samples"] - u["metrics"]["positives"], u["metrics"]["positives"]])
                          for u in updates}
                controller.h = heterogeneity(moments, labels)
            signals = controller.update(updates)
        aggregate(model, updates, server_control, cfg.algorithm, len(nodes))
        train_seconds = time.perf_counter() - t0
        if not record:
            continue
        upload = sum(len(m) for n, k in zip(nodes, sent) for m in n.outbox[k:])  # JSON bytes, site -> server
        download = weight_bytes * len(nodes) * (2 if cfg.algorithm in USES_SCAFFOLD else 1)  # W_t (+ c) to each site
        evals = [node.evaluate(model, r) for node in nodes]
        vals = [node.evaluate(model, r, split="val") for node in nodes]
        total = sum(u["num_samples"] for u in updates)
        info = {
            "round": r,
            "sites": [
                {
                    "site_id": u["site_id"],
                    "num_samples": u["num_samples"],
                    "train_loss": round(u["metrics"]["train_loss"], 4),
                    **{k: round(v, 4) for k, v in e["metrics"].items()},
                    **{f"val_{k}": round(v, 4) for k, v in ve["metrics"].items()
                       if k in ("loss", "roc_auc", "pr_auc", "balanced_accuracy")},
                    **({"signals": signals[u["site_id"]]} if len(nodes) > 1 else {}),
                }
                for u, e, ve in zip(updates, evals, vals)
            ],
            "consortium": {HEADLINE_METRIC[cfg.task]: _weighted(evals, HEADLINE_METRIC[cfg.task])},
            "global_train_loss": round(sum(u["metrics"]["train_loss"] * u["num_samples"] for u in updates) / total, 4),
            "global_val_loss": round(_weighted(vals, "loss"), 4),
            "communication_bytes": {"upload": upload, "download": download},
            "train_seconds": round(train_seconds, 3),
        }
        if cfg.task == "progression":
            for m in ("recall_at_spec70", "roc_auc", "brier", "sensitivity", "specificity"):
                info["consortium"][m] = _weighted(evals, m)
        if cfg.task == "unified":
            for m in ("risk12_roc_auc", "risk24_roc_auc", "risk24_pr_auc"):
                info["consortium"][m] = _weighted(evals, m, count=m[:6] + "_n")
        history.append(info)
        if on_round:
            on_round(info)
    return model, history


def _consortium(evals: List[dict], task: str) -> dict:
    if task == "unified":
        summary = {m: _weighted(evals, m) for m in ("balanced_accuracy", "macro_f1", "roc_auc", "pr_auc")}
        for horizon in (12, 24):
            for m in ("pr_auc", "roc_auc", "recall_at_spec70"):
                summary[f"risk{horizon}_{m}"] = _weighted(evals, f"risk{horizon}_{m}", count=f"risk{horizon}_n")
        summary["risk24_brier"] = _weighted(evals, "risk24_brier", count="risk24_n")
        rates = _pooled_rates([{"metrics": {k.removeprefix("risk24_"): v for k, v in e["metrics"].items()
                                            if k.startswith("risk24_")}} for e in evals])
        summary.update({f"risk24_{k}": v for k, v in rates.items()})
        return summary
    if task != "progression":
        return {m: _weighted(evals, m) for m in ("balanced_accuracy", "macro_f1", "roc_auc", "pr_auc")}
    summary = {m: _weighted(evals, m) for m in ("pr_auc", "roc_auc", "recall_at_spec70", "brier", "ece")}
    summary.update(_pooled_rates(evals))
    return summary


def _fairness(evals: List[dict]) -> dict:
    totals: Dict[str, Dict[str, float]] = {}
    for e in evals:
        for group, counts in e.get("group_counts", {}).items():
            t = totals.setdefault(group, {"tp": 0.0, "positives": 0.0})
            t["tp"] += counts["tp"]
            t["positives"] += counts["positives"]
    recall = {g: (c["tp"] / c["positives"] if c["positives"] else None) for g, c in totals.items()}
    education = [recall[f"education {label}"] for label, _, _ in EDUCATION_BANDS
                 if recall.get(f"education {label}") is not None and totals[f"education {label}"]["positives"] >= 5]
    return {
        "recall_by_group": recall,
        "positives_by_group": {g: c["positives"] for g, c in totals.items()},
        "education_recall_gap": (max(education) - min(education)) if len(education) >= 2 else None,
    }


def run_federation(
    cfg: FederationConfig,
    site_records: Dict[str, pd.DataFrame],
    registry=None,
    on_round: Optional[Callable[[dict], None]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
    compare_local_only: bool = True,
    major_release: bool = False,
    evaluation_records: Optional[Dict[str, pd.DataFrame]] = None,
    not_evaluated: Optional[Dict[str, str]] = None,
) -> "FederationOutcome":
    """Run one federated training and, if a registry is given, register the result
    (as the next major version when `major_release`, otherwise the next minor one).

    `evaluation_records` are member hospitals that sat this round out (paused, skipping or blocked).
    They do not train, but the release gate still scores the new and the active version on their
    held-out patients (inference only), so a version cannot pass while getting worse at a hospital
    that did not take part. `not_evaluated` names members whose records could not be read, with the
    reason; the gate fails for them, because it cannot show the version is no worse there."""
    cfg.validate()
    nodes = [SiteNode(site_id, site_records[site_id], cfg.task, seed=cfg.seed) for site_id in cfg.site_ids]
    left_out = [SiteNode(site_id, records, cfg.task, seed=cfg.seed)
                for site_id, records in (evaluation_records or {}).items() if site_id not in cfg.site_ids]
    preprocessor = fit_preprocessor(nodes)
    for node in nodes:
        node.prepare(preprocessor)

    model, history = _train_rounds(nodes, cfg, preprocessor, on_round, should_stop)
    if should_stop and should_stop():
        return FederationOutcome(report={"status": "cancelled", "rounds": history}, model=model, nodes=nodes)
    metric = HEADLINE_METRIC[cfg.task]

    calibration = fit_calibration(nodes, model, cfg.task)
    threshold = 0.5
    has_risk = cfg.task in ("progression", "unified")
    if cfg.task == "progression":
        threshold = calib.choose_threshold([n.calibration_sums("threshold", model, calibration)["sums"] for n in nodes])
    elif cfg.task == "unified":  # operating threshold of the 24-month risk
        threshold = calib.choose_threshold([n.calibration_sums("threshold", model, calibration["risk24"], part="risk24")["sums"]
                                            for n in nodes])
    final_evals = [node.evaluate(model, cfg.rounds, threshold=threshold if has_risk else None,
                                 calibration=calibration) for node in nodes]
    fairness = _fairness(final_evals) if has_risk else None
    val_evals = [node.evaluate(model, cfg.rounds, calibration=calibration, split="val") for node in nodes]

    epsilons = {node.site_id: node.epsilon(cfg) for node in nodes}
    worst_epsilon = max(epsilons.values())
    sites = {
        node.site_id: {"num_train": len(node.train_df), "num_val": len(node.val_df), "num_test": len(node.test_df), **e["metrics"],
                        "epsilon": round(epsilons[node.site_id], 3) if cfg.dp_enabled else None}
        for node, e in zip(nodes, final_evals)
    }

    if compare_local_only:
        # PRD demonstration 1: does each site do better federated than training alone?
        for node in nodes:
            solo_cfg = copy.copy(cfg)
            solo_cfg.algorithm = "fedavg"
            solo_model, _ = _train_rounds([node], solo_cfg, preprocessor, record=False)
            probs = node._test_scores(solo_model, preprocessor)
            y = node.test_df["label"].to_numpy()
            solo = progression_metrics(y, probs[:, 1]) if cfg.task == "progression" else staging_metrics(y, probs)
            sites[node.site_id][f"local_only_{metric}"] = solo.get(metric)

    gate = release_gate(cfg, nodes, sites, registry, worst_epsilon, left_out=left_out, model=model,
                        preprocessor=preprocessor, calibration=calibration, not_evaluated=not_evaluated)
    result = {
        "status": "completed",
        "config": asdict(cfg),
        "rounds": history,
        "sites": sites,
        "consortium": _consortium(final_evals, cfg.task),
        "validation": {k: v for k, v in _consortium(val_evals, cfg.task).items()
                       if k in ("pr_auc", "roc_auc", "balanced_accuracy", "macro_f1", "risk24_pr_auc", "risk24_roc_auc")},
        "decision_threshold": threshold,
        "calibration": calibration,
        "fairness": fairness,
        "gate": gate,
        "egress": {n.site_id: {"payloads_sent": len(n.outbox), "blocked": n.blocked} for n in nodes},
    }
    if registry is not None:
        entry = registry.register(
            task=cfg.task,
            model=model,
            preprocessor=preprocessor,
            decision_threshold=threshold,
            calibration=calibration,
            metrics={"consortium": result["consortium"], "sites": sites, "fairness": fairness},
            training={k: v for k, v in asdict(cfg).items() if k not in ("gate_tolerance", "max_epsilon")},
            gate=gate,
            major_release=major_release,
        )
        result["model_version"] = entry["version_id"]
        result["model_status"] = entry["status"]
    return FederationOutcome(report=result, model=model, nodes=nodes)


def release_gate(cfg: FederationConfig, nodes: List[SiteNode], sites: dict, registry, worst_epsilon: float,
                 left_out: Optional[List[SiteNode]] = None, model: Optional[TabularMLP] = None,
                 preprocessor: Optional[FeaturePreprocessor] = None, calibration: Optional[dict] = None,
                 not_evaluated: Optional[Dict[str, str]] = None) -> dict:
    """FR-25: release only if no member hospital gets worse than the active version and epsilon <= limit.

    Hospitals that trained are compared on their test patients; member hospitals that sat the round out
    (`left_out`) are compared the same way, scoring the new model on their test patients (inference only).
    """
    metrics = GATE_METRICS[cfg.task]
    checks = []
    left_out = left_out or []
    active = registry.load_active(cfg.task) if registry is not None else None

    def compare(site_id: str, metric: str, new, old, suffix: str = "") -> None:
        ok = old is None or (new is not None and new >= old - cfg.gate_tolerance)
        checks.append({
            "check": f"{site_id} {metric} vs {active.version_id}{suffix}",
            "passed": bool(ok),
            "detail": f"{new:.3f} vs {old:.3f} (tolerance {cfg.gate_tolerance})" if new is not None and old is not None else "not measurable",
        })

    if active is None:
        checks.append({"check": "no site worse than active version", "passed": True, "detail": "no active version to compare against"})
    else:
        for node in nodes:
            old = node.evaluate(active.model, 0, preprocessor=active.preprocessor)["metrics"]
            for metric in metrics:
                compare(node.site_id, metric, sites[node.site_id].get(metric), old.get(metric))
        for node in left_out:
            old = node.evaluate(active.model, 0, preprocessor=active.preprocessor)["metrics"]
            new = node.evaluate(model, cfg.rounds, preprocessor=preprocessor, calibration=calibration)["metrics"]
            for metric in metrics:
                compare(node.site_id, metric, new.get(metric), old.get(metric), " (did not train)")
        for site_id, reason in (not_evaluated or {}).items():
            checks.append({"check": f"{site_id} {', '.join(metrics)} vs {active.version_id} (did not train)", "passed": False,
                           "detail": f"could not be evaluated: {reason}"})
    checks.append({
        "check": f"privacy budget epsilon <= {cfg.max_epsilon}",
        "passed": bool(worst_epsilon <= cfg.max_epsilon),
        "detail": "DP-SGD disabled (epsilon unbounded)" if not cfg.dp_enabled else f"largest site epsilon {worst_epsilon:.2f} at delta {cfg.delta}",
    })
    return {"passed": all(c["passed"] for c in checks), "checks": checks, "compared_with": active.version_id if active else None,
            "evaluated_sites": [n.site_id for n in nodes] + [n.site_id for n in left_out],
            "not_evaluated": sorted(not_evaluated or {})}
