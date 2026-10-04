"""Train the FedXAI general model on this site's own data and write an update file for the hub.

Usage (from the repository root, with the requirements installed):
    python -m scripts.site_train --package fedxai-cycle-...-model.json --data my_patients.csv --site-id team_ravi
    python -m scripts.site_train --check-only --data my_patients.csv      # only check the CSV
    python -m scripts.site_train --template my_patients.csv               # write an empty CSV with the right columns

The CSV needs one row per patient with the columns in REQUIRED_COLUMNS: the 20 clinical values (blank when
not measured; brain volumes in mm³), `diagnosis` (CN, MCI or AD) and `converted_24m` (1 if an MCI patient
progressed to Alzheimer's dementia within 24 months, 0 if not). MRI scans have to be turned into brain
volumes first (FastSurfer, as the platform does) and entered in the volume columns.

Nothing but the update file is written, and it holds only model weight changes, the number of training
patients and scores, checked against the same allow-list the platform uses. Send that file to the hub.
"""

import argparse
import json
import sys

import pandas as pd

from ml.federated.remote import REQUIRED_COLUMNS, check_site_records, to_json, train_at_site


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the FedXAI model on this site's data")
    parser.add_argument("--package", help="model package file from the hub")
    parser.add_argument("--data", help="this site's CSV")
    parser.add_argument("--site-id", help="short lowercase name for this site, e.g. team_ravi")
    parser.add_argument("--out", help="update file to write (default: <site-id>-update.json)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check-only", action="store_true", help="only check the CSV")
    parser.add_argument("--template", metavar="CSV", help="write an empty CSV with the required columns and stop")
    args = parser.parse_args()

    if args.template:
        pd.DataFrame(columns=REQUIRED_COLUMNS).to_csv(args.template, index=False)
        print(f"Wrote {args.template} with columns: {', '.join(REQUIRED_COLUMNS)}")
        return 0
    if not args.data:
        parser.error("--data is required")

    records = pd.read_csv(args.data)
    problems, warnings = check_site_records(records)
    for w in warnings:
        print(f"warning: {w}")
    if problems:
        print("The CSV cannot be used yet:")
        for p in problems:
            print(f"  - {p}")
        return 1
    labelled = records[(records["diagnosis"] == "MCI") & records["converted_24m"].notna()]
    print(f"CSV OK: {len(records)} rows, {len(labelled)} MCI patients with a 24-month outcome "
          f"({int(labelled['converted_24m'].sum())} converted).")
    if args.check_only:
        return 0
    if not args.package or not args.site_id:
        parser.error("--package and --site-id are required to train")

    with open(args.package, encoding="utf-8") as f:
        package = json.load(f)
    try:
        update = train_at_site(package, records, args.site_id, seed=args.seed)
    except ValueError as exc:
        print(f"Stopped: {exc}")
        return 1

    out = args.out or f"{args.site_id}-update.json"
    with open(out, "w", encoding="utf-8") as f:
        f.write(to_json(update))
    before, after, sent = (update["payloads"][k] for k in ("before", "after", "update"))
    metric = "pr_auc" if package["training"]["task"] == "progression" else "balanced_accuracy"
    print(f"Trained {package['base_version']} on {sent['num_samples']} patients "
          f"(held-out {metric}: {before['metrics'].get(metric, float('nan')):.3f} before, "
          f"{after['metrics'].get(metric, float('nan')):.3f} after this site's training).")
    if "epsilon" in sent["metrics"]:
        print(f"Privacy budget used: epsilon {sent['metrics']['epsilon']:.2f}.")
    print(f"Wrote {out}. Send this file to the hub administrator.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
