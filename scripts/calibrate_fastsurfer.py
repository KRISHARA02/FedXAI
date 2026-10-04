"""Calibrate FastSurfer brain volumes to the model's FreeSurfer v6 scale (imaging step A3).

    python -m scripts.calibrate_fastsurfer --mri-dir data/adni_mri --adni-dir data/adni

--mri-dir  an ADNI image download: <PTID>/<series>/<date_time>/<I-number>/*.dcm (MPRAGE scans)
--adni-dir the ADNI tables used to build the cohort (DXSUM, REGISTRY, UCSFFSX*, ...)

Each T1 scan is converted and measured with FastSurfer once; results are cached in
data/calibration/work/, so an interrupted run resumes. The fitted lines are written to
data/calibration/fastsurfer.json, which the node applies to every new measurement.
"""

import argparse
import json
import os
import time

import pandas as pd

from backend.core.config import settings
from ml.data.adni import build_baseline_cohort, freesurfer_rows
from ml.imaging import calibration
from ml.imaging.scans import convert_dicom
from ml.imaging.volumes import run_fastsurfer


def measure_all(scans, work_dir: str, limit: int) -> pd.DataFrame:
    rows = []
    for i, scan in enumerate(scans[:limit] if limit else scans, 1):
        folder = os.path.join(work_dir, f"{scan['ptid']}_{scan['date']}")
        cached = os.path.join(folder, "volumes.json")
        if not os.path.exists(cached):
            t = time.time()
            try:
                manifest = convert_dicom(scan["path"], folder)
                t1 = next(m for m in manifest if m["kind"] == "t1")
                if t1["warnings"]:
                    raise ValueError(t1["warnings"][0])
                volumes = run_fastsurfer(os.path.join(folder, t1["file"]), os.path.join(folder, "fastsurfer"),
                                         settings.FASTSURFER_CMD, os.path.join(folder, "fastsurfer.log"))
            except Exception as exc:
                print(f"[{i}/{len(scans)}] {scan['ptid']} {scan['date']}: skipped ({exc})")
                continue
            with open(cached, "w", encoding="utf-8") as f:
                json.dump(volumes, f)
            print(f"[{i}/{len(scans)}] {scan['ptid']} {scan['date']}: measured in {time.time() - t:.0f} s")
        with open(cached, encoding="utf-8") as f:
            rows.append({"ptid": scan["ptid"], "date": scan["date"], **json.load(f)})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mri-dir", default="data/adni_mri")
    parser.add_argument("--adni-dir", default="data/adni")
    parser.add_argument("--out-dir", default=os.path.join("data", "calibration"))
    parser.add_argument("--limit", type=int, default=0, help="measure at most this many scans (0 = all)")
    args = parser.parse_args()

    for path, what in ((args.mri_dir, "ADNI MPRAGE download"), (args.adni_dir, "ADNI tables")):
        if not os.path.isdir(path):
            raise SystemExit(f"{what} not found at {path}")
    scans = calibration.find_t1_scans(args.mri_dir)
    print(f"{len(scans)} T1 scans from {len({s['ptid'] for s in scans})} participants")

    print("Building the ADNI cohort for the FreeSurfer release factors ...")
    factors = build_baseline_cohort(args.adni_dir).attrs["freesurfer_factors"]
    reference = calibration.reference_volumes(freesurfer_rows(args.adni_dir), factors)

    measured = measure_all(scans, os.path.join(args.out_dir, "work"), args.limit)
    if measured.empty:
        raise SystemExit("No scan could be measured.")
    pairs = calibration.match(measured, reference)
    print(f"{len(pairs)} scans matched to an ADNI FreeSurfer measurement within {calibration.MATCH_WINDOW_DAYS} days")
    result = calibration.fit(pairs)
    result["participants"] = int(pairs["ptid"].nunique())

    print(f"\n{'region':<12} {'n':>4} {'r':>6} {'slope':>7} {'error before':>13} {'error after':>12}")
    for name in calibration.REGIONS:
        line = result["regions"].get(name)
        if line is None:
            print(f"{name:<12} fewer than {calibration.MIN_PAIRS} pairs: not calibrated")
            continue
        print(f"{name:<12} {line['n']:>4} {line['r']:>6.3f} {line['slope']:>7.3f} "
              f"{line['error_before_pct']:>12.1f}% {line['error_after_pct']:>11.1f}%")
    if not result["regions"]:
        raise SystemExit("Too few matched scans to calibrate; nothing written.")
    os.makedirs(args.out_dir, exist_ok=True)
    pairs.to_csv(os.path.join(args.out_dir, "pairs.csv"), index=False)
    with open(os.path.join(args.out_dir, "fastsurfer.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"\nWritten {os.path.join(args.out_dir, 'fastsurfer.json')}; new measurements on this node are now calibrated.")


if __name__ == "__main__":
    main()
