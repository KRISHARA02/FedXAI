"""Check the progression model's explanations: what drives it, how stable that is, and
whether each measurement pushes the estimate in the clinically expected direction.

Usage:
    python -m scripts.explain_global --data sites --seeds 5

For every seed, trains the model with the default settings, then computes SHAP values
(the same estimator the clinical screens use) for every test patient at every site.
Prints, per measurement:
  * importance   mean |SHAP| in points of conversion probability, and its rank
  * stability    spread of the rank across seeds
  * direction    Spearman correlation between the measured value and its SHAP value
                 among patients where it was measured, against the direction expected
                 from the Alzheimer's literature (+ : higher value, higher risk)
"""

import argparse
import itertools

import numpy as np
from scipy.stats import spearmanr

from ml.data.cohort import FEATURE_BY_NAME, MODEL_FEATURES, SITES, generate_site_cohort, load_site_records
from ml.evaluation import calibration as calib
from ml.explainability.shapley import shapley_values
from ml.federated.federation import FederationConfig, run_federation

EXPECTED_DIRECTION = {
    "age": +1, "mmse": -1, "moca": -1, "adas_cog13": +1, "cdr_sb": +1, "faq": +1,
    "ravlt_immediate": -1, "ravlt_forgetting": +1, "apoe4": +1, "csf_abeta42": -1, "csf_ptau181": +1,
    "csf_ttau": +1, "plasma_ptau217": +1, "hippocampus": -1, "entorhinal": -1, "ventricles": +1, "whole_brain": -1,
    "amygdala": -1, "entorhinal_thickness": -1, "parahippocampal_thickness": -1, "fusiform_thickness": -1,
    "inferior_temporal_thickness": -1, "middle_temporal_thickness": -1, "precuneus_thickness": -1,
    "inferior_parietal_thickness": -1,
    # No fixed expectation: education acts through cognitive reserve, sex effects are inconsistent.
    "education_years": 0, "sex": 0,
}


def explain_seed(records, seed, orderings, dp=True):
    outcome = run_federation(FederationConfig(seed=seed, dp_enabled=dp), records, compare_local_only=False)
    model, cal = outcome.model.eval(), outcome.report["calibration"]
    preprocessor = outcome.nodes[0].preprocessor
    groups = [preprocessor.input_columns(f) for f in preprocessor.features]
    reference = preprocessor.reference_input()

    import torch

    def predict(rows):
        with torch.no_grad():
            logits = model(torch.from_numpy(np.asarray(rows, dtype=np.float32))).numpy()
        return calib.apply(logits, cal)[:, 1]

    values, raw = [], []
    for node in outcome.nodes:
        x, _ = preprocessor.transform(node.test_df, node.site_id)
        values += [shapley_values(predict, row, reference, groups, num_orderings=orderings) for row in x]
        raw.append(node.test_df[MODEL_FEATURES].to_numpy(float))
    return np.array(values), np.vstack(raw), outcome.report["consortium"]["pr_auc"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", choices=["synthetic", "sites"], default="synthetic")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--orderings", type=int, default=64)
    parser.add_argument("--no-dp", action="store_true", help="explain models trained without DP-SGD")
    args = parser.parse_args()

    if args.data == "sites":
        records = {s.site_id: load_site_records(s.site_id) for s in SITES}
    else:
        records = {s.site_id: generate_site_cohort(s) for s in SITES}

    importance, ranks, shap_all, raw_all = [], [], [], []
    for seed in range(args.seeds):
        shap, raw, pr_auc = explain_seed(records, seed, args.orderings, dp=not args.no_dp)
        mean_abs = np.abs(shap).mean(axis=0)
        importance.append(mean_abs)
        ranks.append((-mean_abs).argsort().argsort() + 1)
        shap_all.append(shap)
        raw_all.append(raw)
        print(f"seed {seed}: {len(shap)} test patients explained, PR-AUC {pr_auc:.3f}")

    importance, ranks = np.array(importance), np.array(ranks)
    shap_all, raw_all = np.vstack(shap_all), np.vstack(raw_all)
    order = importance.mean(axis=0).argsort()[::-1]

    print(f"\n{'measurement':<24} {'mean |SHAP|':>11} {'rank':>5} {'rank range':>10} {'measured':>9} "
          f"{'direction':>10} {'expected':>9}")
    agree = disagree = 0
    for j in order:
        name = MODEL_FEATURES[j]
        measured = ~np.isnan(raw_all[:, j])
        rho = np.nan
        if measured.sum() > 20 and np.nanstd(raw_all[measured, j]) > 0:
            rho = spearmanr(raw_all[measured, j], shap_all[measured, j]).correlation
        expected = EXPECTED_DIRECTION[name]
        verdict = ""
        if expected and not np.isnan(rho) and abs(rho) >= 0.2:
            ok = np.sign(rho) == expected
            agree, disagree = agree + ok, disagree + (not ok)
            verdict = "as expected" if ok else "OPPOSITE"
        print(f"{FEATURE_BY_NAME[name].label:<24} {importance[:, j].mean() * 100:>9.2f}pt {ranks[:, j].mean():>5.1f} "
              f"{ranks[:, j].min():>4}-{ranks[:, j].max():<5} {measured.mean():>8.0%} {rho:>+10.2f} "
              f"{'+' if expected > 0 else '-' if expected < 0 else 'none':>9} {verdict}")

    pairs = [spearmanr(a, b).correlation for a, b in itertools.combinations(importance, 2)]
    top5 = [set(np.argsort(-imp)[:5]) for imp in importance]
    print(f"\nDirection: {agree} measurements as expected, {disagree} opposite (|rho| >= 0.2 only).")
    if pairs:
        print(f"Ranking stability across seeds: mean Spearman correlation of importances {np.mean(pairs):.2f} "
              f"(min {np.min(pairs):.2f}); top-5 sets shared by all seeds: "
              f"{', '.join(FEATURE_BY_NAME[MODEL_FEATURES[j]].label for j in set.intersection(*top5)) or 'none'}")


if __name__ == "__main__":
    main()
