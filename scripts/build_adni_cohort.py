"""Build the three node datasets from the real ADNI tables (replaces the synthetic cohort).

Usage:
    python -m scripts.build_adni_cohort --adni-dir data/adni [--with-later-visits]

--with-later-visits adds each participant's later visits (m12, m24, ...) as extra rows with that visit's diagnosis,
measurements and 12/24-month outcome (app/ml/data/longitudinal.py build_followup_cohort), for the unified network.
Hospitals then split train/validation/test by patient, so no patient's visits are in two splits.

Reads the CSV tables exported by scripts/extract_adnimerge.py, builds one baseline row
per participant (app/ml/data/adni.py) and writes data/sites/<node>/records.csv, which the
federation, the API and the interface read. Prints aggregate counts only and saves them
to data/sites/adni_summary.json. To go back to the synthetic cohort, delete data/sites/.
The written files hold ADNI participant data: they are git-ignored and must stay so.
"""

import argparse
import json
import os

import pandas as pd

from ml.data.adni import build_baseline_cohort, summary, to_site_records
from ml.data.cohort import site_data_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--adni-dir", default="data/adni")
    parser.add_argument("--data-dir", default=os.environ.get("FEDXAI_DATA_DIR", "data"))
    parser.add_argument("--with-later-visits", action="store_true")
    args = parser.parse_args()

    cohort = build_baseline_cohort(args.adni_dir)
    sites = to_site_records(cohort)
    if args.with_later_visits:
        from ml.data.longitudinal import build_followup_cohort
        later = build_followup_cohort(args.adni_dir, cohort)
        later = to_site_records(later[later["diagnosis"].isin(["CN", "MCI", "AD"])].reset_index(drop=True))
        sites = {node: pd.concat([rows, later.get(node)], ignore_index=True) for node, rows in sites.items()}
    report = summary(cohort)
    report["freesurfer_factors"] = cohort.attrs["freesurfer_factors"]
    report["nodes"] = {}
    for node, records in sites.items():
        path = site_data_path(node, args.data_dir)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        records.to_csv(path, index=False)
        report["nodes"][node] = {
            "participants": int(records["subject_id"].nunique()),
            "rows": int(len(records)),
            "adni_sites": int(records["adni_site"].nunique()),
            "diagnosis": {k: int(v) for k, v in records["diagnosis"].value_counts().items()},
            "mci_converters": int((records["converted_24m"] == 1).sum()),
            "mci_stable": int((records["converted_24m"] == 0).sum()),
        }
    with open(os.path.join(args.data_dir, "sites", "adni_summary.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
