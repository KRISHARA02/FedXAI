"""Pull the ADNIMERGE patient table out of the ADNIMERGE R package.

Usage (no R needed):
    pip install pyreadr pandas
    python scripts/extract_adnimerge.py ADNIMERGE_0.0.1.tar.gz

Writes adnimerge.csv.zip next to the package. Upload that file; it is much
smaller than the package. The table holds ADNI participant data, so keep it
under your ADNI data use agreement and do not commit it to the repository.
"""

import re
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

import pyreadr

TABLE = re.compile(r"(^|/)data/adnimerge\.(rda|rdata)$", re.IGNORECASE)


def main(package: str) -> None:
    package_path = Path(package)
    with tarfile.open(package_path) as tar:
        members = [m for m in tar.getmembers() if TABLE.search(m.name)]
        if not members:
            names = [m.name for m in tar.getmembers() if "/data/" in m.name][:20]
            sys.exit("No data/adnimerge.rda(ta) found in the package. Data files seen:\n  " + "\n  ".join(names)
                     + "\nIf you see Rdata.rdb / Rdata.rdx, use the R command in the README instead.")
        with tempfile.TemporaryDirectory() as tmp:
            tar.extract(members[0], tmp)
            frames = pyreadr.read_r(str(Path(tmp) / members[0].name))

    name, table = next(iter(frames.items()))
    out = package_path.with_name("adnimerge.csv.zip")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("adnimerge.csv", table.to_csv(index=False))
    print(f"Table '{name}': {len(table)} rows x {table.shape[1]} columns")
    print(f"Saved {out} ({out.stat().st_size / 1e6:.1f} MB). Upload this file.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
